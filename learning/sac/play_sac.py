#!/usr/bin/env python3
"""Render a deterministic trained SAC policy in the MuJoCo viewer."""
from __future__ import annotations
import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_SCENE = ROOT / "robot_model" / "scene.xml"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
from stable_baselines3 import SAC
from deino_sac_env import DeinoSACEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(ROBOT_SCENE))
    ap.add_argument("--model", default=str(ARTIFACTS / "models" / "best" / "best_model.zip"))
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--real-time", action="store_true", help="Pace simulation at wall-clock speed")
    args = ap.parse_args()
    if not Path(args.model).is_file():
        fallback = ARTIFACTS / "models" / "deino_sac_final.zip"
        if fallback.is_file():
            args.model = str(fallback)
        else:
            raise SystemExit(f"No trained policy found: {args.model}. Train SAC first.")
    policy = SAC.load(args.model, device="auto")
    env = DeinoSACEnv(args.scene, target_speed=args.speed,
                      pitch_reset_deg=0.0, roll_reset_deg=0.0, yaw_reset_deg=0.0,
                      render_mode="human")
    try:
        obs, info = env.reset(seed=23)
        print(f"Loaded {args.model}; initial wheel contacts={info['initial_wheel_contacts']}")
        env.render()
        while True:
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            if args.real_time:
                time.sleep(env.control_dt)
            if terminated or truncated:
                print(
                    f"episode ended: fell={info.get('fell', terminated)}, "
                    f"pitch={info.get('episode_pitch_rms_deg', float('nan')):.2f}deg RMS, "
                    f"distance={info.get('episode_forward_distance_m', 0.0):.2f}m"
                )
                obs, info = env.reset()
    except KeyboardInterrupt:
        print("Viewer stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
