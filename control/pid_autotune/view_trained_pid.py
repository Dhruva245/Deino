
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from stand_controller import (
    DeinoStandPID,
    PIDGains,
    reset_to_cad_pose,
)


# ------------------------------------------------------------
# PATH CONFIGURATION
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_SCENE = Path("../../robot_model/scene.xml")
DEFAULT_GAINS = Path("results/best_stand_gains.json")


def resolve_path(path: Path) -> Path:
    """Resolve relative paths from this script's directory."""

    path = path.expanduser()

    if path.is_absolute():
        return path.resolve()

    return (SCRIPT_DIR / path).resolve()


# ------------------------------------------------------------
# ARGUMENTS
# ------------------------------------------------------------

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="View Deino using auto-tuned PID gains in MuJoCo."
    )

    parser.add_argument(
        "--scene",
        type=Path,
        default=DEFAULT_SCENE,
        help=(
            "Path to MuJoCo scene XML. "
            "Default: ../../robot_model/scene.xml"
        ),
    )

    parser.add_argument(
        "--gains",
        type=Path,
        default=DEFAULT_GAINS,
        help=(
            "Path to auto-tuned PID gains JSON. "
            "Default: results/best_stand_gains.json"
        ),
    )

    return parser.parse_args()


# ------------------------------------------------------------
# LOAD MODEL AND GAINS
# ------------------------------------------------------------

def load_simulation(scene_path: Path):

    if not scene_path.is_file():
        raise FileNotFoundError(
            f"MuJoCo scene XML not found:\n{scene_path}"
        )

    print(f"Loading MuJoCo model: {scene_path}")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)

    print(
        f"Model compiled successfully: "
        f"nbody={model.nbody}, "
        f"njnt={model.njnt}, "
        f"nu={model.nu}"
    )

    return model, data


def load_pid_gains(gains_path: Path, controller: DeinoStandPID):

    if not gains_path.is_file():
        raise FileNotFoundError(
            f"\nPID gains file not found:\n{gains_path}\n\n"
            "Run auto_tune_stand.py first."
        )

    print(f"Loading tuned PID gains: {gains_path}")

    try:
        gains = json.loads(gains_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid PID gains JSON: {gains_path}"
        ) from exc

    required = (
        "kp_nm_per_rad",
        "kd_nm_s_per_rad",
    )

    missing = [key for key in required if key not in gains]

    if missing:
        raise ValueError(
            f"PID gains JSON is missing required fields: {missing}"
        )

    original = controller.gains

    kp = float(gains["kp_nm_per_rad"])
    ki = float(gains.get("ki_nm_per_rad_s", 0.0))
    kd = float(gains["kd_nm_s_per_rad"])
    drive_sign = float(
        gains.get("drive_sign", original.drive_sign)
    )

    requested_limit = float(
        gains.get(
            "maximum_total_wheel_torque_nm",
            original.torque_limit_total_nm,
        )
    )

    values = (kp, ki, kd, drive_sign, requested_limit)

    if not all(math.isfinite(value) for value in values):
        raise ValueError("PID gains contain non-finite values.")

    if kp < 0 or kd < 0 or requested_limit <= 0:
        raise ValueError("Invalid PID gains or torque limit.")

    if drive_sign not in (-1.0, 1.0):
        raise ValueError("drive_sign must be either +1 or -1.")

    # Never exceed the actual compiled actuator torque limits.
    torque_limit = min(
        requested_limit,
        original.torque_limit_total_nm,
    )

    # Replace calculated gains with the auto-tuned gains.
    # Preserve the model estimate from the original controller.
    controller.gains = PIDGains(
        kp_nm_per_rad=kp,
        ki_nm_per_rad_s=ki,
        kd_nm_s_per_rad=kd,
        drive_sign=drive_sign,
        torque_limit_total_nm=torque_limit,
        estimate=original.estimate,
    )

    # Reset controller memory.
    controller.integral = 0.0
    controller.filtered_pitch_rate = 0.0
    controller.last_pitch = 0.0
    controller.last_torque_total_nm = 0.0

    print("\nLoaded PID configuration")
    print("------------------------")
    print(f"Kp:            {kp:.6f} Nm/rad")
    print(f"Ki:            {ki:.6f} Nm/(rad s)")
    print(f"Kd:            {kd:.6f} Nm s/rad")
    print(f"Drive sign:    {drive_sign:+.1f}")
    print(f"Torque limit:  {torque_limit:.3f} Nm")

    validation = gains.get(
        "validation_stable_both_directions",
        False,
    )

    if validation:
        print("Tuner validation: PASS")
    else:
        print("Tuner validation: NOT PASSED")

    return gains


# ------------------------------------------------------------
# SIMULATION INITIALIZATION
# ------------------------------------------------------------

def initialize_robot(model, data):

    print("\nInitializing original CAD pose...")

    # Use the original CAD keyframe.
    reset_to_cad_pose(model, data)

    mujoco.mj_forward(model, data)

    print("CAD pose initialized.")


# ------------------------------------------------------------
# LIVE MUJOCO VIEWER
# ------------------------------------------------------------

def run_viewer(model, data, controller):

    print("\nOpening MuJoCo viewer...")
    print("PID controller is active.")
    print("Close the viewer window or press Ctrl+C to stop.\n")

    last_print = time.monotonic()

    timestep = float(model.opt.timestep)

    with mujoco.viewer.launch_passive(
        model,
        data,
    ) as viewer:

        while viewer.is_running():

            loop_start = time.monotonic()

            # Apply the existing Deino PID controller.
            pitch, torque, gyro = controller.step()

            # Advance MuJoCo physics.
            mujoco.mj_step(model, data)

            # Synchronize the viewer.
            viewer.sync()

            # Print controller telemetry.
            now = time.monotonic()

            if now - last_print >= 0.5:

                pitch_deg = math.degrees(pitch)
                gyro_deg = math.degrees(gyro)

                print(
                    f"\r"
                    f"Pitch: {pitch_deg:+7.2f} deg | "
                    f"Gyro: {gyro_deg:+7.2f} deg/s | "
                    f"Wheel torque: {torque:+6.2f} Nm",
                    end="",
                    flush=True,
                )

                last_print = now

            # Approximate real-time simulation.
            elapsed = time.monotonic() - loop_start
            remaining = timestep - elapsed

            if remaining > 0:
                time.sleep(remaining)

    print("\n\nMuJoCo simulation closed.")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    args = parse_arguments()

    scene_path = resolve_path(args.scene)
    gains_path = resolve_path(args.gains)

    print("\n====================================")
    print("       DEINO PID STAND VIEWER")
    print("====================================")

    print(f"\nScene: {scene_path}")
    print(f"Gains: {gains_path}")

    # Load robot model.
    model, data = load_simulation(scene_path)

    # Initialize CAD pose.
    initialize_robot(model, data)

    # Create existing controller.
    controller = DeinoStandPID(model, data)

    # Load auto-tuned PID gains.
    load_pid_gains(gains_path, controller)

    # Run live simulation.
    run_viewer(model, data, controller)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nSimulation interrupted.")

    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise
