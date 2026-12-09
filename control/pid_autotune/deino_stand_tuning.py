#!/usr/bin/env python3
"""Shared simulation utilities for Deino's local PID gain search.

This module deliberately leaves deino.xml and scene.xml unchanged. It starts
from the original CAD keyframe and adjusts only the free-base Z state by a
sub-millimetre amount so the wheel collision cylinders begin in contact with
 the floor (the CAD keyframe otherwise leaves about 0.995 mm clearance).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import mujoco

from stand_controller import BalanceConfig, DeinoStandPID, reset_to_cad_pose

WHEEL_NAMES = ("R_wheel", "L_wheel")


def name_id(model: mujoco.MjModel, obj: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, obj, name)
    if idx < 0:
        raise ValueError(f"MuJoCo object not found: {name}")
    return int(idx)


def pitch_from_quaternion(q: np.ndarray) -> float:
    w, x, y, z = (float(v) for v in q)
    s = 2.0 * (w * y - z * x)
    return math.asin(max(-1.0, min(1.0, s)))


def wheel_collision_geoms(model: mujoco.MjModel) -> dict[str, int]:
    """Return the named wheel body's physical cylinder collision geom."""
    found: dict[str, int] = {}
    for wheel_name in WHEEL_NAMES:
        bid = name_id(model, mujoco.mjtObj.mjOBJ_BODY, wheel_name)
        candidates = [g for g in range(model.ngeom)
                      if int(model.geom_bodyid[g]) == bid
                      and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
                      and int(model.geom_contype[g]) != 0]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one cylinder collision geom on {wheel_name}; found {len(candidates)}"
            )
        found[wheel_name] = int(candidates[0])
    return found


def wheel_floor_contact_bodies(model: mujoco.MjModel, data: mujoco.MjData) -> set[str]:
    floor_id = name_id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    wheel_geom_to_name = {g: n for n, g in wheel_collision_geoms(model).items()}
    contacted: set[str] = set()
    for i in range(data.ncon):
        c = data.contact[i]
        if int(c.geom1) == floor_id and int(c.geom2) in wheel_geom_to_name:
            contacted.add(wheel_geom_to_name[int(c.geom2)])
        elif int(c.geom2) == floor_id and int(c.geom1) in wheel_geom_to_name:
            contacted.add(wheel_geom_to_name[int(c.geom1)])
    return contacted


def prepare_contact_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pitch_deg: float = 0.0,
    penetration_m: float = 0.0004,
) -> int:
    """Load CAD pose, set requested pitch, and align tire bottoms to the floor.

    The root height adjustment is applied to simulation qpos only; no MJCF or
    CAD coordinates are edited. A tiny controlled penetration makes MuJoCo
    generate wheel-floor contacts at t=0 rather than starting 1 mm airborne.
    """
    reset_to_cad_pose(model, data)
    root_id = name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    root_qadr = int(model.jnt_qposadr[root_id])
    angle = math.radians(float(pitch_deg))
    half = 0.5 * angle
    data.qpos[root_qadr + 3:root_qadr + 7] = [math.cos(half), 0.0, math.sin(half), 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    collision_geoms = wheel_collision_geoms(model)
    bottoms = []
    for gid in collision_geoms.values():
        # The original cylinders have their local Z axis rotated onto world Y;
        # their vertical half-extent is therefore the cylinder radius.
        bottom = float(data.geom_xpos[gid][2] - model.geom_size[gid][0])
        bottoms.append(bottom)
    lowest_bottom = min(bottoms)
    data.qpos[root_qadr + 2] += -float(penetration_m) - lowest_bottom
    mujoco.mj_forward(model, data)

    contacts = wheel_floor_contact_bodies(model, data)
    # Contact generation is tolerance-sensitive; progressively increase only
    # the simulation-state penetration if a contact is not yet registered.
    extra = 0.0005
    while not contacts and extra <= 0.003:
        data.qpos[root_qadr + 2] -= extra
        mujoco.mj_forward(model, data)
        contacts = wheel_floor_contact_bodies(model, data)
        extra += 0.0005
    if not contacts:
        raise RuntimeError(
            "No wheel-floor contact after a 3 mm maximum state-only adjustment. "
            "Check floor name, collision masks, and wheel collision geoms."
        )
    return len(contacts)


def load_gain_file(path: str | Path) -> dict[str, float]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Gain file not found: {p}. Run auto_tune_stand.py first.")
    raw = json.loads(p.read_text())
    return {
        "kp": float(raw["kp_nm_per_rad"]),
        "ki": float(raw.get("ki_nm_per_rad_s", 0.0)),
        "kd": float(raw["kd_nm_s_per_rad"]),
        "drive_sign": float(raw.get("drive_sign", 1.0)),
        "torque_limit": float(raw.get("maximum_total_wheel_torque_nm", 5.5)),
        "velocity_damping": float(raw.get("velocity_damping_s_per_m", 0.04)),
    }


def create_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    kp: float,
    kd: float,
    ki: float = 0.0,
    drive_sign: float = 1.0,
    torque_limit: float = 5.5,
    velocity_damping: float = 0.04,
) -> DeinoStandPID:
    cfg = BalanceConfig(integral_ratio_per_s=0.0,
                        velocity_damping_s_per_m=float(velocity_damping))
    controller = DeinoStandPID(model, data, cfg)
    controller.gains.kp_nm_per_rad = float(kp)
    controller.gains.ki_nm_per_rad_s = float(ki)
    controller.gains.kd_nm_s_per_rad = float(kd)
    # Direction is backed by the user's +/-1.5 Nm pulse test: + torque
    # reduces positive pitch in this compiled model.
    controller.gains.drive_sign = float(drive_sign)
    actuator_limit = float(controller.gains.torque_limit_total_nm)
    controller.gains.torque_limit_total_nm = min(float(torque_limit), actuator_limit)
    return controller


def simulate_trial(
    model: mujoco.MjModel,
    kp: float,
    kd: float,
    pitch_deg: float,
    duration: float = 2.5,
    torque_limit: float = 5.5,
    velocity_damping: float = 0.04,
) -> dict[str, Any]:
    data = mujoco.MjData(model)
    initial_contacts = prepare_contact_pose(model, data, pitch_deg=pitch_deg)
    controller = create_controller(model, data, kp, kd, ki=0.0,
                                   drive_sign=1.0, torque_limit=torque_limit,
                                   velocity_damping=velocity_damping)
    base_id = name_id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    dt = float(model.opt.timestep)
    nsteps = max(1, int(float(duration) / dt))

    pitches: list[float] = []
    rates: list[float] = []
    heights: list[float] = []
    velocities: list[float] = []
    contact_both: list[float] = []
    saturated: list[float] = []
    elapsed = 0.0
    fell = False

    for _ in range(nsteps):
        controller.step()
        mujoco.mj_step(model, data)
        elapsed = float(data.time)
        theta = pitch_from_quaternion(data.xquat[base_id])
        rate = float(controller.filtered_pitch_rate)
        z = float(data.xpos[base_id][2])
        wheel_contacts = wheel_floor_contact_bodies(model, data)
        pitches.append(math.degrees(theta))
        rates.append(math.degrees(rate))
        heights.append(z)
        velocities.append(float(data.qvel[controller.root_dof_adr]))
        contact_both.append(1.0 if len(wheel_contacts) == 2 else 0.0)
        saturated.append(1.0 if abs(controller.last_torque_total_nm) >=
                         controller.gains.torque_limit_total_nm * 0.999 else 0.0)
        if abs(theta) > math.radians(55.0) or z < 0.17 or not np.isfinite(theta):
            fell = True
            break

    p = np.asarray(pitches, dtype=float)
    r = np.asarray(rates, dtype=float)
    h = np.asarray(heights, dtype=float)
    v = np.asarray(velocities, dtype=float)
    c = np.asarray(contact_both, dtype=float)
    sat = np.asarray(saturated, dtype=float)
    tail = max(1, int(min(len(p), round(1.0 / dt))))
    rms_tail = float(np.sqrt(np.mean(p[-tail:] ** 2)))
    rms_all = float(np.sqrt(np.mean(p ** 2)))
    rate_rms = float(np.sqrt(np.mean(r ** 2)))
    peak = float(np.max(np.abs(p)))
    z_min = float(np.min(h))
    contact_fraction = float(np.mean(c))
    sat_fraction = float(np.mean(sat))
    v_rms = float(np.sqrt(np.mean(v ** 2)))
    score = (rms_all + 0.025 * rate_rms
             + 120.0 * max(0.0, 0.22 - z_min)
             + 18.0 * (1.0 - contact_fraction)
             + 2.0 * v_rms)
    if fell:
        score += 100.0 + 1.5 * max(0.0, peak - 20.0) + 20.0 * max(0.0, duration - elapsed)
    stable = (not fell and rms_tail <= 5.0 and peak <= 20.0 and z_min >= 0.22
              and contact_fraction >= 0.70 and sat_fraction < 0.35)
    return {
        "kp": float(kp), "kd": float(kd), "initial_tilt_deg": float(pitch_deg),
        "initial_wheel_contacts": int(initial_contacts),
        "duration_reached_s": float(elapsed), "peak_pitch_deg": peak,
        "pitch_rms_deg": rms_all, "last1s_pitch_rms_deg": rms_tail,
        "gyro_rms_deg_s": rate_rms, "min_base_z_m": z_min,
        "max_base_z_m": float(np.max(h)), "both_wheel_contact_fraction": contact_fraction,
        "torque_saturation_fraction": sat_fraction, "forward_speed_rms_m_s": v_rms,
        "fell": bool(fell), "stable": bool(stable), "score": float(score),
    }


def evaluate_candidate(
    model: mujoco.MjModel,
    kp: float,
    kd: float,
    tilt_deg: float,
    duration: float,
) -> dict[str, Any]:
    plus = simulate_trial(model, kp, kd, +abs(tilt_deg), duration)
    minus = simulate_trial(model, kp, kd, -abs(tilt_deg), duration)
    score = 0.5 * (plus["score"] + minus["score"]) + 0.5 * max(plus["score"], minus["score"])
    return {
        "kp_nm_per_rad": float(kp), "kd_nm_s_per_rad": float(kd),
        "score": float(score), "stable_both_directions": bool(plus["stable"] and minus["stable"]),
        "plus": plus, "minus": minus,
    }
