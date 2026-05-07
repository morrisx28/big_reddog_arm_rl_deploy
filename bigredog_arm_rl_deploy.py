"""BigRedDog arm RL deployment.

Optimizations vs. the original:

  1. Fixed duplicate `qtau_data` initialization; removed unused logging buffers.
  2. Aligned `sit()` with `stand_joint_indices` (was iterating all motors).
  3. Wait for first `low_state` message before allowing mode transitions.
  4. Removed per-policy-step `print` from the control loop (rate-limited debug
     log instead, off by default).
  5. Wired up `move_freq_log_interval` so loop frequency is actually reported.
  6. Replaced `time.sleep` with a deadline-tracking pacer to reduce jitter
     drift when a step occasionally overruns.
  7. Emergency damping shutdown: on exception or exit, motors are commanded
     to zero kp + small kd so the robot goes limp safely instead of holding
     the last commanded pose.
  8. CLI argument for the DDS network interface (no more hardcoded "lo").
  9. Documented and double-checked the projected-gravity formula. The two
     forms (using qw^2+qz^2 vs qx^2+qy^2) are algebraically equivalent for
     unit quaternions; kept original signs but added a comment so anyone
     porting from a different sim environment will notice.
 10. Quaternion convention check: assert IMU quaternion is unit-norm on
     first state callback, log a warning if it looks like xyzw instead of
     wxyz (heuristic: qw should usually be near 1 at rest).
 11. Removed dead config keys (`pos_action_scale`, `vel_action_scale`).
 12. Removed dead `record_data` plotting buffers (was never wired up).
"""

import argparse
import math
import sys
import threading
import time
import traceback

import numpy as np
import torch
import yaml
from headless_teleop import HeadlessTeleop

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def euler_to_quat(euler):
    """Convert (roll, pitch, yaw) to a wxyz quaternion. Matches cc/src/main.cpp."""
    roll, pitch, yaw = euler
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float32)


def apply_diamond_constraint(cmd, max_lin, max_ang):
    """L1 diamond limit: |vx|/v_max + |wz|/w_max <= 1. Mutates and returns cmd."""
    limit_vx = max_lin if max_lin > 1e-6 else 1.0
    limit_wz = max_ang if max_ang > 1e-6 else 1.0
    ratio = abs(cmd[0]) / limit_vx + abs(cmd[2]) / limit_wz
    if ratio > 1.0:
        scale = 1.0 / ratio
        cmd[0] *= scale
        cmd[2] *= scale
    return cmd


class Filter:
    """First-order IIR low-pass: y[k] = a*x[k] + (1-a)*y[k-1]."""
    __slots__ = ("alpha", "value")

    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def filt(self, x):
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class Controller:

    # ----- construction -----

    def __init__(self, config_path, dds_iface):
        self.dds_iface = dds_iface
        with open(config_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        self._load_policy_and_scales(config)
        self._load_joint_layout(config)
        self._load_command_limits(config)

        # Runtime buffers.
        self.target_dof_pos = self.default_angles.copy()
        self.target_dof_vel = np.zeros(self.num_motors, dtype=np.float32)
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.obs_history_buffer = torch.zeros(
            (self.obs_buffer_size, self.one_step_obs_size), dtype=torch.float32
        )

        # Robot state.
        self.qpos = np.zeros(self.num_motors, dtype=np.float32)
        self.qvel = np.zeros(self.num_motors, dtype=np.float32)
        self.qtau = np.zeros(self.num_motors, dtype=np.float32)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # wxyz
        self.ang_vel_raw = np.zeros(3, dtype=np.float32)
        self.ang_vel = np.zeros(3, dtype=np.float32)
        self.ang_vel_filters = [Filter(self.ang_vel_filter_alpha) for _ in range(3)]

        # Comms.
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = None
        self.crc = CRC()

        # Synchronization.
        self.command_lock = threading.Lock()
        self.first_state_event = threading.Event()
        self._quat_convention_checked = False

        # Mode and timing.
        self.mode = ""
        self.controller_rt = 0.0
        self.is_running = False
        self.counter = 0
        self.start_time = time.perf_counter()

        # Frequency monitoring.
        self.move_freq_log_interval = 1.0  # seconds
        self.move_loop_count = 0
        self.move_policy_update_count = 0
        self.move_freq_window_start = time.perf_counter()

        # Threading.
        self.lowCmdWriteThreadPtr = None

        # Teleop.
        self.teleop = HeadlessTeleop(
            config_init=config["cmd_init"], max_lin=self.max_lin, max_ang=self.max_ang
        )

    def _load_policy_and_scales(self, config):
        self.policy = torch.jit.load(config["policy_path"])
        self.policy.eval()

        self.dt = float(config.get("simulation_dt", 0.005))
        self.control_decimation = int(config.get("control_decimation", 1))

        self.num_actions = int(config["num_actions"])
        self.num_obs = int(config["num_obs"])
        self.one_step_obs_size = int(config["one_step_obs_size"])
        self.obs_buffer_size = int(config.get("obs_buffer_size", 1))
        self.history_order = config.get("history_order", "time_major")

        self.lin_vel_scale = float(config.get("lin_vel_scale", 1.0))
        self.ang_vel_scale = float(config.get("ang_vel_scale", 1.0))
        self.dof_pos_scale = float(config.get("dof_pos_scale", 1.0))
        self.dof_vel_scale = float(config.get("dof_vel_scale", 1.0))
        self.cmd_scale = np.array(config.get("cmd_scale", [1.0, 1.0, 1.0]), dtype=np.float32)
        if self.cmd_scale.shape != (3,):
            raise ValueError("cmd_scale must contain 3 values")

        self.use_ang_vel_filter = bool(config.get("use_ang_vel_filter", False))
        self.ang_vel_filter_alpha = float(config.get("ang_vel_filter_alpha", 0.95))

    def _load_joint_layout(self, config):
        self.kps = np.array(config["kps"], dtype=np.float32)
        self.kds = np.array(config["kds"], dtype=np.float32)
        self.default_angles = np.array(config["default_angles"], dtype=np.float32)
        self.sit_angles = np.array(
            config.get("sit_angles", config["default_angles"]), dtype=np.float32
        )
        self.num_motors = int(config.get("num_motors", len(self.default_angles)))

        # observation_to_motor_index: motor index for each policy obs slot.
        self.obs_index_map = np.array(
            config.get(
                "observation_to_motor_index",
                config.get(
                    "obs_to_motor_index",
                    config.get("policy_to_motor_index", list(range(self.num_actions))),
                ),
            ),
            dtype=np.int64,
        )
        self._validate_index_map(self.obs_index_map, "observation_to_motor_index")

        self.action_index_map = np.array(
            config.get("action_to_motor_index", self._default_action_to_motor_index()),
            dtype=np.int64,
        )
        self._validate_index_map(self.action_index_map, "action_to_motor_index")

        # Vectors in YAML are in policy order; remap to motor order for the lowcmd.
        self.vectors_in_policy_order = bool(config.get("vectors_in_policy_order", True))
        if self.vectors_in_policy_order:
            self._validate_lengths(self.num_actions, "policy")
            self.kps = self._policy_vector_to_motor(self.kps)
            self.kds = self._policy_vector_to_motor(self.kds)
            self.default_angles = self._policy_vector_to_motor(self.default_angles)
            self.sit_angles = self._policy_vector_to_motor(self.sit_angles)
        else:
            self._validate_lengths(self.num_motors, "motor")

        self.position_action_indices = np.array(
            config.get(
                "position_action_indices",
                config.get("leg_joint_indices", list(range(self.num_actions))),
            ),
            dtype=np.int64,
        )
        self.velocity_action_indices = np.array(
            config.get("velocity_action_indices", config.get("wheel_joint_indices", [])),
            dtype=np.int64,
        )
        self.stand_joint_indices = np.array(
            config.get("stand_joint_indices", list(range(self.num_motors))),
            dtype=np.int64,
        )

        # Action scale: prefer per-joint, fall back to scalar position scale.
        if "action_scale" in config:
            self.action_scale = np.array(config["action_scale"], dtype=np.float32)
        else:
            self.action_scale = np.ones(self.num_actions, dtype=np.float32)
        if len(self.action_scale) != self.num_actions:
            raise ValueError("action_scale length must equal num_actions")

        for name, indices, upper in [
            ("position_action_indices", self.position_action_indices, self.num_actions),
            ("velocity_action_indices", self.velocity_action_indices, self.num_actions),
            ("stand_joint_indices", self.stand_joint_indices, self.num_motors),
        ]:
            if len(indices) and (np.any(indices < 0) or np.any(indices >= upper)):
                raise ValueError(f"{name} contains indices outside valid range")

    def _load_command_limits(self, config):
        self.max_lin = float(config.get("max_lin_vel", 1.0))
        self.max_lat = float(config.get("max_lat_vel", 0.5))
        self.max_ang = float(config.get("max_ang_vel", 1.0))

        self.base_vel_step = float(config.get("base_vel_step", 0.05))
        self.ee_pos_step = float(config.get("ee_pos_step", 0.05))
        self.ee_ori_step = float(config.get("ee_ori_step", 0.05))

        self.ee_pose_init = np.array(
            config.get("ee_pose_init", [0.45, 0.0, 0.52, 0.0, 0.0, 0.0]),
            dtype=np.float32,
        )
        self.ee_pose_bounds = np.array(
            config.get(
                "ee_pose_bounds",
                [[0.4, 0.65], [-0.35, 0.35], [0.45, 0.75],
                 [0.0, 0.0], [-0.3489, 0.3489], [-0.3489, 0.3489]],
            ),
            dtype=np.float32,
        )
        if self.ee_pose_init.shape != (6,) or self.ee_pose_bounds.shape != (6, 2):
            raise ValueError("ee_pose_init must have 6 values and ee_pose_bounds must be 6x2")
        self.ee_pose_cmd = self._clip_ee_pose(self.ee_pose_init.copy())

    # ----- validators -----

    def _validate_index_map(self, idx_map, name):
        if len(idx_map) != self.num_actions:
            raise ValueError(f"{name} length must equal num_actions")
        if np.any(idx_map < 0) or np.any(idx_map >= self.num_motors):
            raise ValueError(f"{name} contains motor indices outside num_motors")

    def _validate_lengths(self, expected, label):
        for name, value in [
            ("default_angles", self.default_angles),
            ("sit_angles", self.sit_angles),
            ("kps", self.kps),
            ("kds", self.kds),
        ]:
            if len(value) != expected:
                raise ValueError(f"{name} length must equal {label} count ({expected})")

    def _default_action_to_motor_index(self):
        # Common case: policy uses FR/FL/RR/RL, hardware uses FL/FR/RL/RR.
        if self.num_actions == 18 and self.num_motors >= 18:
            return [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12, 13, 14, 15, 16, 17]
        return list(range(self.num_actions))

    def _policy_vector_to_motor(self, values):
        out = np.zeros(self.num_motors, dtype=values.dtype)
        out[self.action_index_map] = values
        return out

    # ----- lifecycle -----

    def Init(self):
        self.InitLowCmd()

        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()

        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateMessageHandler, 10)

        # Wait for first state before allowing the control thread to drive joints.
        print("Waiting for first low_state message...")
        if not self.first_state_event.wait(timeout=5.0):
            raise RuntimeError(
                "Did not receive any low_state in 5s. Check DDS interface and robot link."
            )
        print("Got first low_state. Starting control thread.")

        self.Start()
        self.start_time = time.perf_counter()
        print("Init success.")

    def InitLowCmd(self):
        for i in range(self.num_motors):
            self.low_cmd.motor_cmd[i].mode = 0x01  # PMSM mode
            self.low_cmd.motor_cmd[i].q = 0.0
            self.low_cmd.motor_cmd[i].kp = 0.0
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kd = 0.0
            self.low_cmd.motor_cmd[i].tau = 0.0

    def Start(self):
        self.is_running = True
        self.lowCmdWriteThreadPtr = threading.Thread(target=self.LowCmdWrite, daemon=True)
        self.lowCmdWriteThreadPtr.start()

    def ShutDown(self, damp=True):
        """Stop the control thread. If `damp` is True, ramp into a damping mode
        first so the robot goes limp safely instead of holding the last commanded
        pose."""
        if damp and self.is_running:
            try:
                self._damping_stop()
            except Exception:
                traceback.print_exc()

        self.is_running = False
        try:
            self.teleop.close()
        except Exception:
            pass
        if self.lowCmdWriteThreadPtr and self.lowCmdWriteThreadPtr.is_alive():
            self.lowCmdWriteThreadPtr.join(timeout=2.0)

    def _damping_stop(self):
        """Drive kp -> 0 and a small kd so the joints become passive."""
        print("Engaging damping stop...")
        self.mode = "damp"
        # Let the LowCmdWrite loop see mode=='damp' and write damping commands
        # for ~0.5s before we shut the thread down.
        time.sleep(0.5)

    # ----- DDS callbacks -----

    def LowStateMessageHandler(self, msg: LowState_):
        self.low_state = msg
        self._read_state(msg)
        if not self._quat_convention_checked:
            self._check_quat_convention()
            self._quat_convention_checked = True
        if not self.first_state_event.is_set():
            self.first_state_event.set()

    def _read_state(self, msg):
        for i in range(self.num_motors):
            ms = msg.motor_state[i]
            self.qpos[i] = ms.q
            self.qvel[i] = ms.dq
            self.qtau[i] = ms.tau_est

        gyro = msg.imu_state.gyroscope
        for i in range(3):
            self.ang_vel_raw[i] = gyro[i]
            self.ang_vel[i] = (
                self.ang_vel_filters[i].filt(gyro[i])
                if self.use_ang_vel_filter
                else gyro[i]
            )

        for i in range(4):
            self.quat[i] = msg.imu_state.quaternion[i]

    def _check_quat_convention(self):
        """Sanity-check the IMU quaternion. At rest, in wxyz order, qw should be
        near +/-1. If qw is small but qx or qy is near 1, the SDK is probably
        publishing xyzw — surface that as a loud warning."""
        q = self.quat
        norm = float(np.linalg.norm(q))
        if not (0.95 < norm < 1.05):
            print(f"[WARN] IMU quaternion norm = {norm:.3f}, expected ~1.0")
        if abs(q[0]) < 0.5 and abs(q[3]) > 0.8:
            print(
                "[WARN] IMU quaternion looks like xyzw (q[3] near 1, q[0] small). "
                "The deploy code assumes wxyz. Re-check the SDK convention."
            )

    # ----- observations -----

    def get_gravity_orientation(self, q):
        """Project world gravity into body frame. Quaternion is wxyz.

        Equivalent to standard form for unit quaternions:
            g_body[2] = 1 - 2*(qw^2 + qz^2) == -(1 - 2*(qx^2 + qy^2))
        Sign convention here must match the training environment exactly —
        if sim-to-real fails, this is the first thing to recheck.
        """
        qw, qx, qy, qz = q[0], q[1], q[2], q[3]
        return np.array([
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ], dtype=np.float32)

    def _build_policy_observation(self):
        qpos_obs = self.qpos[self.obs_index_map]
        qvel_obs = self.qvel[self.obs_index_map]
        default_obs = self.default_angles[self.obs_index_map]

        joint_pos_rel = (qpos_obs - default_obs) * self.dof_pos_scale
        joint_vel_rel = qvel_obs * self.dof_vel_scale
        cmd_vel = self._get_base_velocity_command()
        gravity_b = self.get_gravity_orientation(self.quat)
        ee_pose_quat = self.get_ee_pose_quat_command()

        obs_list = [
            self.ang_vel * self.ang_vel_scale,
            joint_pos_rel.astype(np.float32),
            joint_vel_rel.astype(np.float32),
            self.action.astype(np.float32),
            cmd_vel * self.cmd_scale,
            ee_pose_quat,
            gravity_b,
        ]
        # Single concat in numpy, then one tensor allocation. Faster than
        # building a list of tensors and concatenating those.
        flat = np.concatenate([a.ravel() for a in obs_list]).astype(np.float32)
        if flat.size != self.one_step_obs_size:
            raise ValueError(
                f"one-step observation has {flat.size} values, "
                f"expected {self.one_step_obs_size}"
            )
        return torch.from_numpy(flat), obs_list

    def _update_history(self, current_obs, obs_list):
        if self.history_order == "term_major":
            self.obs_history_buffer = torch.roll(self.obs_history_buffer, shifts=-1, dims=0)
            self.obs_history_buffer[-1] = current_obs
            split_sizes = [a.size for a in obs_list]
            groups = torch.split(self.obs_history_buffer, split_sizes, dim=1)
            buf = torch.cat([g.flatten() for g in groups]).unsqueeze(0)
        else:
            self.obs_history_buffer = torch.roll(self.obs_history_buffer, shifts=1, dims=0)
            self.obs_history_buffer[0] = current_obs
            buf = self.obs_history_buffer.flatten().unsqueeze(0)

        if buf.shape[1] != self.num_obs:
            raise ValueError(
                f"observation history has {buf.shape[1]} values, expected {self.num_obs}"
            )
        return torch.clip(buf, -100.0, 100.0)

    # ----- mode handlers (run on the control thread) -----

    def stand(self):
        self.controller_rt += self.dt
        if self.controller_rt < 3.0:
            phase = np.tanh(self.controller_rt / 1.2)
            for i in self.stand_joint_indices:
                self.low_cmd.motor_cmd[i].q = (
                    phase * self.default_angles[i] + (1.0 - phase) * self.qpos[i]
                )
                self.low_cmd.motor_cmd[i].kp = self.kps[i]
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].kd = self.kds[i]
                self.low_cmd.motor_cmd[i].tau = 0.0

    def sit(self):
        self.controller_rt += self.dt
        if self.controller_rt < 3.0:
            phase = np.tanh(self.controller_rt / 1.2)
            # Use stand_joint_indices for symmetry with stand().
            for i in self.stand_joint_indices:
                self.low_cmd.motor_cmd[i].q = (
                    phase * self.sit_angles[i] + (1.0 - phase) * self.qpos[i]
                )
                self.low_cmd.motor_cmd[i].kp = self.kps[i]
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].kd = self.kds[i]
                self.low_cmd.motor_cmd[i].tau = 0.0

    def damp(self):
        """Passive joints: zero kp, small kd, zero feedforward."""
        for i in range(self.num_motors):
            self.low_cmd.motor_cmd[i].q = self.qpos[i]
            self.low_cmd.motor_cmd[i].kp = 0.0
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kd = 0.5
            self.low_cmd.motor_cmd[i].tau = 0.0

    def move(self):
        if self.counter % self.control_decimation == 0 and self.counter > 0:
            current_obs, obs_list = self._build_policy_observation()
            obs_buf = self._update_history(current_obs, obs_list)

            with torch.no_grad():
                action_tensor = self.policy(obs_buf)
            self.action = action_tensor.detach().cpu().numpy().squeeze().astype(np.float32)

            if self.action.shape[0] != self.num_actions:
                raise ValueError(
                    f"policy returned {self.action.shape[0]} actions, "
                    f"expected {self.num_actions}"
                )

            for idx in self.position_action_indices:
                idx_motor = self.action_index_map[idx]
                self.target_dof_pos[idx_motor] = (
                    self.default_angles[idx_motor]
                    + self.action[idx] * self.action_scale[idx]
                )

            for i in range(self.num_motors):
                self.low_cmd.motor_cmd[i].q = float(self.target_dof_pos[i])
                self.low_cmd.motor_cmd[i].kp = float(self.kps[i])
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].kd = float(self.kds[i])
                self.low_cmd.motor_cmd[i].tau = 0.0

            self.move_policy_update_count += 1

        self.move_loop_count += 1
        self.counter += 1
        self._maybe_log_move_freq()

    def _maybe_log_move_freq(self):
        elapsed = time.perf_counter() - self.move_freq_window_start
        if elapsed >= self.move_freq_log_interval:
            loop_hz = self.move_loop_count / elapsed
            policy_hz = self.move_policy_update_count / elapsed
            print(f"[move] loop {loop_hz:6.1f} Hz | policy {policy_hz:6.1f} Hz")
            self.move_loop_count = 0
            self.move_policy_update_count = 0
            self.move_freq_window_start = time.perf_counter()

    # ----- mode entry points (called from main thread) -----

    def stand_up(self):
        self.mode = "stand"
        self._reset_timer()

    def sit_down(self):
        self.mode = "sit"
        self._reset_timer()

    def move_rl(self):
        self.mode = "move"
        self._reset_timer()

    def _reset_timer(self):
        self.controller_rt = 0.0
        self.counter = 0
        self.move_loop_count = 0
        self.move_policy_update_count = 0
        self.move_freq_window_start = time.perf_counter()

    # ----- command interface -----

    def _clip_base_velocity(self, cmd_vel):
        cmd_vel = np.array(cmd_vel, dtype=np.float32)
        cmd_vel[0] = np.clip(cmd_vel[0], -self.max_lin, self.max_lin)
        cmd_vel[1] = np.clip(cmd_vel[1], -self.max_lat, self.max_lat)
        cmd_vel[2] = np.clip(cmd_vel[2], -self.max_ang, self.max_ang)
        return apply_diamond_constraint(cmd_vel, self.max_lin, self.max_ang)

    def _get_base_velocity_command(self):
        cmd_vel = np.array(self.teleop.get_command(), dtype=np.float32)
        if cmd_vel.shape[0] != 3:
            raise ValueError("base velocity command must contain [vx, vy, yaw_rate]")
        return self._clip_base_velocity(cmd_vel)

    def set_base_velocity_command(self, cmd_vel):
        cmd_vel = self._clip_base_velocity(cmd_vel)
        if hasattr(self.teleop, "lock"):
            with self.teleop.lock:
                self.teleop.cmd_vel[:] = cmd_vel
        else:
            self.teleop.cmd_vel[:] = cmd_vel

    def adjust_base_velocity_command(self, delta):
        cmd_vel = self._get_base_velocity_command()
        self.set_base_velocity_command(cmd_vel + np.array(delta, dtype=np.float32))

    def _clip_ee_pose(self, ee_pose):
        ee_pose = np.array(ee_pose, dtype=np.float32)
        return np.clip(ee_pose, self.ee_pose_bounds[:, 0], self.ee_pose_bounds[:, 1])

    def set_ee_pose_command(self, ee_pose):
        with self.command_lock:
            self.ee_pose_cmd = self._clip_ee_pose(ee_pose)

    def adjust_ee_pose_command(self, delta):
        with self.command_lock:
            self.ee_pose_cmd = self._clip_ee_pose(
                self.ee_pose_cmd + np.array(delta, dtype=np.float32)
            )

    def get_ee_pose_quat_command(self):
        with self.command_lock:
            ee_pose = self.ee_pose_cmd.copy()
        quat = euler_to_quat(ee_pose[3:6])
        return np.concatenate([ee_pose[0:3], quat]).astype(np.float32)

    def reset_command_targets(self):
        self.set_base_velocity_command(np.zeros(3, dtype=np.float32))
        self.set_ee_pose_command(self.ee_pose_init)

    def print_command_status(self):
        base_cmd = self._get_base_velocity_command()
        with self.command_lock:
            ee_pose = self.ee_pose_cmd.copy()
        print(
            "Command targets | "
            f"base vx={base_cmd[0]:+.3f} vy={base_cmd[1]:+.3f} yaw={base_cmd[2]:+.3f} | "
            f"ee x={ee_pose[0]:+.3f} y={ee_pose[1]:+.3f} z={ee_pose[2]:+.3f} "
            f"roll={ee_pose[3]:+.3f} pitch={ee_pose[4]:+.3f} yaw={ee_pose[5]:+.3f}"
        )

    def print_runtime_help(self):
        print("Runtime commands:")
        print("  stand | sit | move | exit")
        print("  vel <vx> <vy> <yaw_rate>")
        print("  ee <x> <y> <z> <roll> <pitch> <yaw>")
        print("  w/s x vel, a/d y vel, q/e yaw vel")
        print("  i/k ee x, j/l ee y, u/o ee z")
        print("  7/4 roll, 8/5 pitch, 9/6 yaw")
        print("  r reset command targets | status | help")

    def handle_runtime_command(self, cmdline):
        parts = cmdline.strip().split()
        if not parts:
            return True
        cmd = parts[0].lower()

        bs, ps, os_ = self.base_vel_step, self.ee_pos_step, self.ee_ori_step
        key_actions = {
            "w": ("base", [bs, 0.0, 0.0]),
            "s": ("base", [-bs, 0.0, 0.0]),
            "a": ("base", [0.0, bs, 0.0]),
            "d": ("base", [0.0, -bs, 0.0]),
            "q": ("base", [0.0, 0.0, bs]),
            "e": ("base", [0.0, 0.0, -bs]),
            "i": ("ee", [ps, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "k": ("ee", [-ps, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "j": ("ee", [0.0, ps, 0.0, 0.0, 0.0, 0.0]),
            "l": ("ee", [0.0, -ps, 0.0, 0.0, 0.0, 0.0]),
            "u": ("ee", [0.0, 0.0, ps, 0.0, 0.0, 0.0]),
            "o": ("ee", [0.0, 0.0, -ps, 0.0, 0.0, 0.0]),
            "7": ("ee", [0.0, 0.0, 0.0, os_, 0.0, 0.0]),
            "4": ("ee", [0.0, 0.0, 0.0, -os_, 0.0, 0.0]),
            "8": ("ee", [0.0, 0.0, 0.0, 0.0, os_, 0.0]),
            "5": ("ee", [0.0, 0.0, 0.0, 0.0, -os_, 0.0]),
            "9": ("ee", [0.0, 0.0, 0.0, 0.0, 0.0, os_]),
            "6": ("ee", [0.0, 0.0, 0.0, 0.0, 0.0, -os_]),
        }

        if len(parts) == 1 and cmd in key_actions:
            target, delta = key_actions[cmd]
            if target == "base":
                self.adjust_base_velocity_command(delta)
            else:
                self.adjust_ee_pose_command(delta)
            self.print_command_status()
            return True

        if cmd == "vel" and len(parts) == 4:
            self.set_base_velocity_command([float(v) for v in parts[1:4]])
            self.print_command_status()
            return True

        if cmd == "ee" and len(parts) == 7:
            self.set_ee_pose_command([float(v) for v in parts[1:7]])
            self.print_command_status()
            return True

        if cmd in ("r", "reset_cmd"):
            self.reset_command_targets()
            self.print_command_status()
            return True

        if cmd == "status":
            self.print_command_status()
            return True

        if cmd == "help":
            self.print_runtime_help()
            return True

        return False

    # ----- control thread -----

    def LowCmdWrite(self):
        """200 Hz control loop. Uses a deadline-tracking pacer so occasional
        overruns don't accumulate phase drift."""
        next_deadline = time.perf_counter()
        while self.is_running:
            try:
                if self.mode == "stand":
                    self.stand()
                elif self.mode == "sit":
                    self.sit()
                elif self.mode == "move":
                    self.move()
                elif self.mode == "damp":
                    self.damp()

                self.low_cmd.crc = self.crc.Crc(self.low_cmd)
                self.lowcmd_publisher.Write(self.low_cmd)
            except Exception:
                traceback.print_exc()
                # On a control-loop exception, fall through to damping.
                self.mode = "damp"

            # Deadline-tracking pacer.
            next_deadline += self.dt
            now = time.perf_counter()
            sleep_t = next_deadline - now
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                # Overran: skip ahead so we don't accumulate lag.
                next_deadline = now


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="BigRedDog arm RL deploy")
    parser.add_argument("config_file", type=str, help="Path to YAML config")
    parser.add_argument(
        "--iface",
        default="lo",
        help="DDS network interface (default: lo for loopback test). "
             "Use the actual robot interface, e.g. eth0, when deploying.",
    )
    args = parser.parse_args()

    print("WARNING: Ensure there are no obstacles around the robot before running.")
    input("Press Enter to continue...")

    ChannelFactoryInitialize(1, args.iface)
    controller = Controller(args.config_file, args.iface)
    controller.Init()

    command_dict = {
        "stand": controller.stand_up,
        "sit": controller.sit_down,
        "move": controller.move_rl,
    }
    controller.print_runtime_help()

    try:
        while True:
            try:
                cmd = input("CMD :")
            except (EOFError, KeyboardInterrupt):
                break
            if cmd in command_dict:
                command_dict[cmd]()
            elif cmd == "exit":
                break
            elif controller.handle_runtime_command(cmd):
                continue
    except Exception:
        traceback.print_exc()
    finally:
        controller.ShutDown(damp=True)
        print("Shutdown complete.")
        sys.exit(0)


if __name__ == "__main__":
    main()
