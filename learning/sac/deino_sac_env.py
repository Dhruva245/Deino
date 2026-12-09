#!/usr/bin/env python3
"""Gymnasium environment for SAC locomotion of the original Deino wheel-legged robot.

The original deino.xml, scene.xml and CAD meshes are loaded as-is.  The environment
only sets an initial CAD keyframe, adds a tiny root-height correction so both wheel
collision cylinders start touching the floor, and commands the existing 8 actuators.

Axes from the source MJCF: +X forward, +Y left, +Z up.  The robot is wheel-driven;
"walk" here means balanced wheeled locomotion, not footstep gait generation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np


LEG_NAMES = (
    "R_hip_roll", "R_hip_pitch", "R_knee",
    "L_hip_roll", "L_hip_pitch", "L_knee",
)
WHEEL_NAMES = ("R_wheel", "L_wheel")
ACTION_ORDER = LEG_NAMES + WHEEL_NAMES
LEG_DELTA_RAD = np.asarray([0.12, 0.24, 0.28, 0.12, 0.24, 0.28], dtype=np.float64)
WHEEL_TORQUE_LIMIT_NM = 3.0  # Existing MJCF wheel-motor ctrlrange is [-3, +3] Nm.
CONTROL_HZ = 50.0


def _name_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    result = int(mujoco.mj_name2id(model, kind, name))
    if result < 0:
        raise ValueError(f"MuJoCo model is missing required object '{name}'")
    return result


def _wrap_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return MuJoCo [w, x, y, z] quaternion for XYZ Euler angles."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.asarray([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def _euler_from_quat(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = (float(v) for v in q)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


class DeinoSACEnv(gym.Env):
    """SAC task: first learn balance, then track a low forward speed in a straight line."""

    metadata = {"render_modes": ["human"], "render_fps": int(CONTROL_HZ)}

    def __init__(
        self,
        model_path: str | Path = "scene.xml",
        *,
        target_speed: float = 0.0,
        pitch_reset_deg: float = 0.5,
        roll_reset_deg: float = 0.35,
        yaw_reset_deg: float = 1.0,
        episode_seconds: float = 8.0,
        control_hz: float = CONTROL_HZ,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Cannot find scene XML: {self.model_path}")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        self.base_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.root_jid = _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        self.root_qpos = int(self.model.jnt_qposadr[self.root_jid])
        self.root_dof = int(self.model.jnt_dofadr[self.root_jid])
        self.floor_gid = _name_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.wheel_body_ids = {
            _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in WHEEL_NAMES
        }
        self.wheel_geom_ids = [
            gid for gid in range(self.model.ngeom)
            if int(self.model.geom_bodyid[gid]) in self.wheel_body_ids
            and int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
            and float(self.model.geom_size[gid][0]) > 0.04
        ]
        if len(self.wheel_geom_ids) != 2:
            raise RuntimeError(
                f"Expected two wheel collision cylinders; found {len(self.wheel_geom_ids)}. "
                "Check the original CAD MJCF and assets."
            )

        self.joint_ids = {
            name: _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ACTION_ORDER
        }
        self.actuator_ids = {
            name: _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in ACTION_ORDER
        }
        self.qpos_addrs = {
            name: int(self.model.jnt_qposadr[jid]) for name, jid in self.joint_ids.items()
        }
        self.dof_addrs = {
            name: int(self.model.jnt_dofadr[jid]) for name, jid in self.joint_ids.items()
        }
        self.cad_key_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_KEY, "cad_pose")
        self.cad_qpos = np.asarray(self.model.key_qpos[self.cad_key_id], dtype=np.float64).copy()
        self.cad_ctrl = np.asarray(self.model.key_ctrl[self.cad_key_id], dtype=np.float64).copy()
        self.leg_rest = np.asarray([self.cad_qpos[self.qpos_addrs[n]] for n in LEG_NAMES])
        self.root_nominal_z = float(self.cad_qpos[self.root_qpos + 2])

        # Control every 20 ms while preserving the MJCF physics timestep (normally 2 ms).
        self.control_hz = float(control_hz)
        if self.control_hz <= 0:
            raise ValueError("control_hz must be positive")
        self.frame_skip = max(1, int(round(1.0 / (self.control_hz * self.model.opt.timestep))))
        self.control_dt = self.frame_skip * float(self.model.opt.timestep)
        self.max_episode_steps = max(1, int(round(float(episode_seconds) / self.control_dt)))

        self.target_speed = float(target_speed)
        self.pitch_reset_deg = float(pitch_reset_deg)
        self.roll_reset_deg = float(roll_reset_deg)
        self.yaw_reset_deg = float(yaw_reset_deg)
        self.render_mode = render_mode
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)
        # 36 normalized features; all scales are fixed so SAC can train without VecNormalize.
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(36,), dtype=np.float32
        )
        self._viewer = None
        self._step_count = 0
        self._start_xy = np.zeros(2, dtype=np.float64)
        self._start_yaw = 0.0
        self._previous_action = np.zeros(8, dtype=np.float32)
        self._pitch_sq_sum = 0.0
        self._roll_sq_sum = 0.0
        self._heading_sq_sum = 0.0
        self._forward_distance = 0.0
        self._episode_reward = 0.0
        self._last_info: dict[str, Any] = {}
        self._initial_wheel_contacts = 0
        self._wheel_floor_gap = 0.0
        if seed is not None:
            self.reset(seed=seed)

    def set_task(
        self,
        target_speed: float,
        pitch_reset_deg: float | None = None,
        roll_reset_deg: float | None = None,
        yaw_reset_deg: float | None = None,
    ) -> None:
        """Allow the trainer to switch from stand curriculum to forward walking."""
        self.target_speed = float(target_speed)
        if pitch_reset_deg is not None:
            self.pitch_reset_deg = float(pitch_reset_deg)
        if roll_reset_deg is not None:
            self.roll_reset_deg = float(roll_reset_deg)
        if yaw_reset_deg is not None:
            self.yaw_reset_deg = float(yaw_reset_deg)

    def _wheel_bottom_heights(self) -> list[float]:
        heights: list[float] = []
        for gid in self.wheel_geom_ids:
            rot = np.asarray(self.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            axis = rot[:, 2]
            radius = float(self.model.geom_size[gid][0])
            half_length = float(self.model.geom_size[gid][1])
            vertical_support = math.sqrt(
                radius * radius * max(0.0, 1.0 - axis[2] * axis[2])
                + half_length * half_length * axis[2] * axis[2]
            )
            heights.append(float(self.data.geom_xpos[gid][2] - vertical_support))
        return heights

    def _place_wheels_on_floor(self) -> None:
        """Use the original wheel cylinders to set initial contact without editing XML."""
        mujoco.mj_forward(self.model, self.data)
        bottoms = self._wheel_bottom_heights()
        # Small, symmetric solver preload avoids starting with a sub-mm air gap.
        target_highest_bottom = -0.00008
        dz = target_highest_bottom - max(bottoms)
        self.data.qpos[self.root_qpos + 2] += dz
        mujoco.mj_forward(self.model, self.data)
        self._wheel_floor_gap = float(max(self._wheel_bottom_heights()))
        self._initial_wheel_contacts = self._wheel_contact_count()

    def _wheel_contact_count(self) -> int:
        contacted: set[int] = set()
        for index in range(int(self.data.ncon)):
            contact = self.data.contact[index]
            if int(contact.geom1) == self.floor_gid:
                other_gid = int(contact.geom2)
            elif int(contact.geom2) == self.floor_gid:
                other_gid = int(contact.geom1)
            else:
                continue
            other_body = int(self.model.geom_bodyid[other_gid])
            if other_body in self.wheel_body_ids:
                contacted.add(other_body)
        return len(contacted)

    def _state_values(self) -> dict[str, Any]:
        quat = np.asarray(self.data.xquat[self.base_id], dtype=np.float64)
        roll, pitch, yaw = _euler_from_quat(quat)
        rotation = np.asarray(self.data.xmat[self.base_id], dtype=np.float64).reshape(3, 3)
        gravity_body = rotation.T @ np.asarray([0.0, 0.0, -1.0])
        world_linear_velocity = np.asarray(
            self.data.qvel[self.root_dof:self.root_dof + 3], dtype=np.float64
        )
        local_linear_velocity = rotation.T @ world_linear_velocity
        gyro = np.zeros(3, dtype=np.float64)
        sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        if sensor_id >= 0:
            adr = int(self.model.sensor_adr[sensor_id])
            gyro[:] = self.data.sensordata[adr:adr + 3]
        yaw_error = _wrap_angle(yaw - self._start_yaw)
        position_delta = np.asarray(self.data.xpos[self.base_id][:2]) - self._start_xy
        lateral = -math.sin(self._start_yaw) * position_delta[0] + math.cos(self._start_yaw) * position_delta[1]
        leg_q = np.asarray([self.data.qpos[self.qpos_addrs[n]] for n in LEG_NAMES])
        leg_dq = np.asarray([self.data.qvel[self.dof_addrs[n]] for n in LEG_NAMES])
        wheel_dq = np.asarray([self.data.qvel[self.dof_addrs[n]] for n in WHEEL_NAMES])
        base_z = float(self.data.xpos[self.base_id][2])
        return {
            "roll": roll, "pitch": pitch, "yaw": yaw, "yaw_error": yaw_error,
            "gravity_body": gravity_body, "gyro": gyro,
            "linear_local": local_linear_velocity,
            "leg_q": leg_q, "leg_dq": leg_dq, "wheel_dq": wheel_dq,
            "base_z": base_z, "lateral": float(lateral),
            "forward_velocity": float(local_linear_velocity[0]),
            "lateral_velocity": float(local_linear_velocity[1]),
            "wheel_contacts": self._wheel_contact_count(),
        }

    def _observation(self, state: dict[str, Any] | None = None) -> np.ndarray:
        s = state or self._state_values()
        pieces = [
            np.asarray(s["gravity_body"], dtype=np.float64),                 # 3
            np.asarray(s["gyro"], dtype=np.float64) / 5.0,                   # 3
            np.asarray(s["linear_local"], dtype=np.float64) / 2.0,            # 3
            np.asarray(s["leg_q"] - self.leg_rest) / LEG_DELTA_RAD,           # 6
            np.asarray(s["leg_dq"], dtype=np.float64) / 8.0,                  # 6
            np.asarray(s["wheel_dq"], dtype=np.float64) / 40.0,               # 2
            np.asarray([math.sin(s["yaw_error"]), math.cos(s["yaw_error"])], dtype=np.float64), # 2
            np.asarray([s["lateral"] / 1.0, self.target_speed / 0.5,
                        (s["base_z"] - self.root_nominal_z) / 0.15], dtype=np.float64),          # 3
            self._previous_action.astype(np.float64),                         # 8
        ]
        obs = np.concatenate(pieces).astype(np.float32)
        if obs.shape != self.observation_space.shape:
            raise RuntimeError(f"Internal observation length {obs.size}; expected 36")
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _apply_action(self, action: np.ndarray) -> None:
        # Leg actions are residual target offsets around the original CAD pose.
        for i, name in enumerate(LEG_NAMES):
            aid = self.actuator_ids[name]
            target = float(self.leg_rest[i] + action[i] * LEG_DELTA_RAD[i])
            if bool(self.model.actuator_ctrllimited[aid]):
                low, high = self.model.actuator_ctrlrange[aid]
                target = float(np.clip(target, low, high))
            self.data.ctrl[aid] = target
        # Independent left/right wheel torque keeps the SAC policy capable of
        # learning both straight-line drive and yaw correction.
        for j, name in enumerate(WHEEL_NAMES):
            aid = self.actuator_ids[name]
            torque = float(action[6 + j] * WHEEL_TORQUE_LIMIT_NM)
            if bool(self.model.actuator_ctrllimited[aid]):
                low, high = self.model.actuator_ctrlrange[aid]
                torque = float(np.clip(torque, low, high))
            self.data.ctrl[aid] = torque

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        np.copyto(self.data.qpos, self.cad_qpos)
        np.copyto(self.data.ctrl, self.cad_ctrl)
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0

        # Start in the CAD reference pose; randomize only a small disturbance.
        roll = math.radians(self.np_random.uniform(-self.roll_reset_deg, self.roll_reset_deg))
        pitch = math.radians(self.np_random.uniform(-self.pitch_reset_deg, self.pitch_reset_deg))
        yaw = math.radians(self.np_random.uniform(-self.yaw_reset_deg, self.yaw_reset_deg))
        self.data.qpos[self.root_qpos + 3:self.root_qpos + 7] = _quat_from_euler_xyz(roll, pitch, yaw)
        for name in LEG_NAMES:
            self.data.qpos[self.qpos_addrs[name]] += self.np_random.uniform(-0.008, 0.008)
        self._place_wheels_on_floor()

        base_pos = np.asarray(self.data.xpos[self.base_id], dtype=np.float64)
        self._start_xy = base_pos[:2].copy()
        _, _, self._start_yaw = _euler_from_quat(np.asarray(self.data.xquat[self.base_id]))
        self._step_count = 0
        self._previous_action[:] = 0.0
        self._pitch_sq_sum = 0.0
        self._roll_sq_sum = 0.0
        self._heading_sq_sum = 0.0
        self._forward_distance = 0.0
        self._episode_reward = 0.0
        state = self._state_values()
        obs = self._observation(state)
        info = {
            "initial_wheel_contacts": self._initial_wheel_contacts,
            "initial_wheel_max_bottom_m": self._wheel_floor_gap,
            "initial_base_z_m": state["base_z"],
            "target_speed_m_s": self.target_speed,
            "start_pitch_deg": math.degrees(state["pitch"]),
            "start_roll_deg": math.degrees(state["roll"]),
        }
        return obs, info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(8)
        action = np.clip(action, -1.0, 1.0)
        self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        state = self._state_values()
        pitch, roll = float(state["pitch"]), float(state["roll"])
        vx = float(state["forward_velocity"])
        vy = float(state["lateral_velocity"])
        yaw_error = float(state["yaw_error"])
        gyro = np.asarray(state["gyro"], dtype=np.float64)
        base_z = float(state["base_z"])

        # Dense reward: balance first, then target forward velocity and straight heading.
        upright = math.exp(-((pitch / 0.20) ** 2) - ((roll / 0.20) ** 2))
        speed_tracking = math.exp(-(((vx - self.target_speed) / 0.18) ** 2))
        heading_tracking = math.exp(-((yaw_error / 0.30) ** 2))
        height_tracking = math.exp(-(((base_z - self.root_nominal_z) / 0.055) ** 2))
        contact_score = float(state["wheel_contacts"]) / 2.0
        leg_deviation = np.asarray(state["leg_q"] - self.leg_rest) / LEG_DELTA_RAD
        action_smooth = float(np.sum((action - self._previous_action) ** 2))
        reward = (
            2.2 * upright
            + 1.6 * speed_tracking
            + 0.65 * heading_tracking
            + 0.70 * height_tracking
            + 0.20 * contact_score
            - 0.045 * float(gyro[0] ** 2 + gyro[1] ** 2)
            - 0.035 * float(gyro[2] ** 2)
            - 0.50 * float(vy ** 2)
            - 0.25 * float((yaw_error / 0.5) ** 2)
            - 0.025 * float(np.sum(leg_deviation ** 2))
            - 0.012 * float(np.sum(action[6:] ** 2))
            - 0.008 * action_smooth
            + 0.20
        )

        self._pitch_sq_sum += pitch * pitch
        self._roll_sq_sum += roll * roll
        self._heading_sq_sum += yaw_error * yaw_error
        self._forward_distance += max(0.0, vx) * self.control_dt
        self._episode_reward += reward
        self._previous_action[:] = action

        terminated = bool(
            abs(pitch) > math.radians(38.0)
            or abs(roll) > math.radians(32.0)
            or base_z < 0.17
            or base_z > 0.48
            or abs(float(state["lateral"])) > 2.0
            or abs(float(self.data.xpos[self.base_id][0] - self._start_xy[0])) > 8.0
        )
        truncated = self._step_count >= self.max_episode_steps
        if terminated or truncated:
            steps = max(1, self._step_count)
            info: dict[str, Any] = {
                "episode_pitch_rms_deg": math.degrees(math.sqrt(self._pitch_sq_sum / steps)),
                "episode_roll_rms_deg": math.degrees(math.sqrt(self._roll_sq_sum / steps)),
                "episode_heading_rms_deg": math.degrees(math.sqrt(self._heading_sq_sum / steps)),
                "episode_forward_distance_m": self._forward_distance,
                "episode_duration_s": self._step_count * self.control_dt,
                "episode_reward_sum": self._episode_reward,
                "final_forward_speed_m_s": vx,
                "final_base_height_m": base_z,
                "final_wheel_contacts": int(state["wheel_contacts"]),
                "fell": terminated,
            }
        else:
            info = {}
        info.update({
            "pitch_rad": pitch, "roll_rad": roll, "yaw_error_rad": yaw_error,
            "forward_speed_m_s": vx, "lateral_speed_m_s": vy,
            "base_height_m": base_z, "wheel_contacts": int(state["wheel_contacts"]),
        })
        self._last_info = info
        return self._observation(state), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return None
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            finally:
                self._viewer = None

