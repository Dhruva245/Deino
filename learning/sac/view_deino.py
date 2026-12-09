#!/usr/bin/env python3
"""Open the original Deino CAD model in the MuJoCo viewer without moving it."""
from __future__ import annotations
import argparse
import time
import mujoco
import mujoco.viewer
from deino_sac_env import DeinoSACEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(ROBOT_SCENE))
    args = ap.parse_args()
    env = DeinoSACEnv(args.scene, target_speed=0.0,
                      pitch_reset_deg=0.0, roll_reset_deg=0.0, yaw_reset_deg=0.0)
    try:
        _, info = env.reset(seed=1)
        print("Deino original CAD scene loaded.")
        print(f"Initial wheel-floor contacts: {info['initial_wheel_contacts']}/2")
        print("Static view only; close the viewer window to exit.")
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.01)
    finally:
        env.close()


if __name__ == "__main__":
    main()
