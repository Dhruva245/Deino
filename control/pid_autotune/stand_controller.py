#!/usr/bin/env python3
"""Deino wheel-balance controller, preserving the original CAD assembly pose.

Only controller/runtime files are changed by this update. Do NOT edit deino.xml
or scene.xml. The CAD keyframe is used because its qpos values match the MJCF
joint `ref` values. The zero-valued `home` keyframe is a different leg pose.

The first commissioning pass uses PD (Ki=0) until the robot is stable. Once
PD is stable, a small integral term can be enabled to remove persistent bias.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math

import numpy as np
import mujoco

# These are the joint coordinates stored in the original `cad_pose` keyframe.
# They exactly match the reference values in the uploaded deino.xml.
CAD_LEG_TARGETS = {
    "R_hip_roll": 0.0117103,
    "R_hip_pitch": 0.0178765,
    "R_knee": 0.0,
    "L_hip_roll": 0.0,
    "L_hip_pitch": 0.235877,
    "L_knee": 0.195872,
}
WHEEL_ACTUATORS = ("R_wheel", "L_wheel")
WHEEL_BODIES = ("R_wheel", "L_wheel")


@dataclass
class BalanceConfig:
    # Conservative initial commissioning response. Gains are derived from the
    # compiled model at the CAD pose; this is not a claim of hardware tuning.
    natural_frequency_rad_s: float = 4.0
    damping_ratio: float = 1.0
    integral_ratio_per_s: float = 0.0  # Keep I disabled until PD is stable.
    maximum_total_wheel_torque_nm: float = 5.5
    velocity_damping_s_per_m: float = 0.04
    gyro_filter_time_constant_s: float = 0.015
    integral_error_limit_rad_s: float = 1.0
    leg_targets: Dict[str, float] | None = None


@dataclass
class ModelEstimate:
    body_mass_kg: float
    wheel_mass_kg: float
    com_height_above_axle_m: float
    body_pitch_inertia_com_kgm2: float
    wheel_spin_inertia_kgm2: float
    wheel_radius_m: float
    gravity_m_s2: float
    pitch_gravity_coefficient: float
    pitch_torque_coefficient: float


@dataclass
class PIDGains:
    kp_nm_per_rad: float
    ki_nm_per_rad_s: float
    kd_nm_s_per_rad: float
    drive_sign: float
    torque_limit_total_nm: float
    estimate: ModelEstimate


def _name_id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, object_type, name)
    if idx < 0:
        raise ValueError(f"Required MuJoCo object not found: {name}")
    return int(idx)


def _world_inertia_y(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> float:
    rotation = np.asarray(data.ximat[body_id], dtype=float).reshape(3, 3)
    principal = np.asarray(model.body_inertia[body_id], dtype=float)
    return float(np.sum((rotation[1, :] ** 2) * principal))


def estimate_planar_balance_model(model: mujoco.MjModel, data: mujoco.MjData) -> ModelEstimate:
    base_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    wheel_ids = [_name_id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in WHEEL_BODIES]
    wheel_id_set = set(wheel_ids)
    body_ids = [i for i in range(1, model.nbody)
                if i not in wheel_id_set and model.body_mass[i] > 0]
    body_mass = float(sum(model.body_mass[i] for i in body_ids))
    wheel_mass = float(sum(model.body_mass[i] for i in wheel_ids))
    if body_mass <= 0 or wheel_mass < 0:
        raise ValueError("Compiled body/wheel mass is invalid.")

    weighted_com = sum(model.body_mass[i] * np.asarray(data.xipos[i])
                       for i in body_ids) / body_mass
    com = np.asarray(weighted_com, dtype=float)
    body_pitch_inertia = 0.0
    for i in body_ids:
        mi = float(model.body_mass[i])
        pos = np.asarray(data.xipos[i], dtype=float)
        dx, dz = float(pos[0] - com[0]), float(pos[2] - com[2])
        body_pitch_inertia += _world_inertia_y(model, data, i) + mi * (dx * dx + dz * dz)

    axle_z = float(np.mean([data.xpos[i][2] for i in wheel_ids]))
    com_height = float(com[2] - axle_z)
    if com_height <= 0.03:
        raise ValueError(f"Implausible COM height above axle: {com_height:.4f} m")
    wheel_spin_inertia = sum(_world_inertia_y(model, data, i) for i in wheel_ids)

    radii = []
    for gid in range(model.ngeom):
        if (int(model.geom_bodyid[gid]) in wheel_id_set and
                int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            radii.append(float(model.geom_size[gid][0]))
    if not radii:
        raise ValueError("Could not find the original wheel collision cylinders.")
    wheel_radius = max(radii)
    gravity = abs(float(model.opt.gravity[2]))

    # Reduced planar approximation at the supplied (CAD) configuration.
    mass_matrix = np.array([
        [body_mass + wheel_mass + wheel_spin_inertia / wheel_radius**2,
         body_mass * com_height],
        [body_mass * com_height,
         body_pitch_inertia + body_mass * com_height**2],
    ], dtype=float)
    inv_mass = np.linalg.inv(mass_matrix)
    gravity_vector = np.array([0.0, body_mass * gravity * com_height])
    motor_generalized_force = np.array([1.0 / wheel_radius, -1.0])
    a = float((inv_mass @ gravity_vector)[1])
    b = float((inv_mass @ motor_generalized_force)[1])

    return ModelEstimate(body_mass, wheel_mass, com_height, body_pitch_inertia,
                         float(wheel_spin_inertia), wheel_radius, gravity, a, b)


def calculate_pid_gains(model: mujoco.MjModel, data: mujoco.MjData,
                        config: BalanceConfig | None = None) -> PIDGains:
    config = config or BalanceConfig()
    est = estimate_planar_balance_model(model, data)
    b = est.pitch_torque_coefficient
    if abs(b) < 1e-8:
        raise ValueError("Wheel torque has negligible pitch authority.")
    wn, zeta = float(config.natural_frequency_rad_s), float(config.damping_ratio)
    kp = (wn * wn + est.pitch_gravity_coefficient) / abs(b)
    kd = (2.0 * zeta * wn) / abs(b)
    ki = float(config.integral_ratio_per_s) * kp
    drive_sign = -1.0 if b > 0 else 1.0

    wheel_aids = [_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                  for n in WHEEL_ACTUATORS]
    caps = []
    for aid in wheel_aids:
        if bool(model.actuator_forcelimited[aid]):
            caps.append(float(np.max(np.abs(model.actuator_forcerange[aid]))))
        else:
            caps.append(float(np.max(np.abs(model.actuator_ctrlrange[aid]))))
    total_limit = min(float(config.maximum_total_wheel_torque_nm), 2.0 * min(caps))
    if total_limit <= 0:
        raise ValueError("Wheel actuator torque range is not usable.")
    return PIDGains(kp, ki, kd, drive_sign, total_limit, est)


class DeinoStandPID:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 config: BalanceConfig | None = None):
        self.model, self.data = model, data
        self.config = config or BalanceConfig()
        self.config.leg_targets = dict(self.config.leg_targets or CAD_LEG_TARGETS)
        self.base_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.root_joint_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        self.root_dof_adr = int(model.jnt_dofadr[self.root_joint_id])
        self.gyro_sensor_id = _name_id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.gyro_adr = int(model.sensor_adr[self.gyro_sensor_id])
        self.leg_actuators = {n: _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                              for n in self.config.leg_targets}
        self.wheel_actuators = {n: _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                                for n in WHEEL_ACTUATORS}
        self.gains = calculate_pid_gains(model, data, self.config)
        self.integral = 0.0
        self.filtered_pitch_rate = 0.0
        self.last_pitch = 0.0
        self.last_torque_total_nm = 0.0

    @staticmethod
    def _pitch_from_quaternion(q: np.ndarray) -> float:
        w, x, y, z = [float(v) for v in q]
        s = 2.0 * (w * y - z * x)
        return math.asin(max(-1.0, min(1.0, s)))

    def step(self) -> Tuple[float, float, float]:
        dt = float(self.model.opt.timestep)
        pitch = self._pitch_from_quaternion(self.data.xquat[self.base_id])
        gyro_rate = float(self.data.sensordata[self.gyro_adr + 1])
        forward_velocity = float(self.data.qvel[self.root_dof_adr])
        tau_filter = max(1e-5, float(self.config.gyro_filter_time_constant_s))
        alpha = dt / (tau_filter + dt)
        self.filtered_pitch_rate += alpha * (gyro_rate - self.filtered_pitch_rate)

        proportional_error = pitch + float(self.config.velocity_damping_s_per_m) * forward_velocity
        raw = (self.gains.kp_nm_per_rad * proportional_error
               + self.gains.ki_nm_per_rad_s * self.integral
               + self.gains.kd_nm_s_per_rad * self.filtered_pitch_rate)
        command = self.gains.drive_sign * raw
        limit = self.gains.torque_limit_total_nm
        if self.gains.ki_nm_per_rad_s != 0.0:
            if (abs(command) < limit or
                (command >= limit and self.gains.drive_sign * pitch < 0) or
                (command <= -limit and self.gains.drive_sign * pitch > 0)):
                self.integral += pitch * dt
                bound = float(self.config.integral_error_limit_rad_s)
                self.integral = max(-bound, min(bound, self.integral))
                raw = (self.gains.kp_nm_per_rad * proportional_error
                       + self.gains.ki_nm_per_rad_s * self.integral
                       + self.gains.kd_nm_s_per_rad * self.filtered_pitch_rate)
                command = self.gains.drive_sign * raw

        total_torque = max(-limit, min(limit, command))
        per_wheel = 0.5 * total_torque
        for name, aid in self.leg_actuators.items():
            self.data.ctrl[aid] = float(self.config.leg_targets[name])
        for aid in self.wheel_actuators.values():
            self.data.ctrl[aid] = per_wheel
        self.last_pitch = pitch
        self.last_torque_total_nm = total_torque
        return pitch, total_torque, self.filtered_pitch_rate


def reset_to_cad_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the original CAD assembly keyframe, not all-zero `home`."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "cad_pose")
    if key_id < 0:
        raise ValueError("Original MJCF keyframe 'cad_pose' is missing.")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
