#!/usr/bin/env python3
"""Headless deterministic evaluation for a trained Deino SAC policy."""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_SCENE = ROOT / "robot_model" / "scene.xml"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
import numpy as np
from stable_baselines3 import SAC
from deino_sac_env import DeinoSACEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(ROBOT_SCENE))
    ap.add_argument("--model", default=str(ARTIFACTS / "models" / "best" / "best_model.zip"))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--speed", type=float, default=0.25)
    args = ap.parse_args()
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Policy not found: {model_path}")
    policy = SAC.load(str(model_path), device="auto")
    env = DeinoSACEnv(args.scene, target_speed=args.speed,
                      pitch_reset_deg=2.0, roll_reset_deg=1.2, yaw_reset_deg=2.0)
    records = []
    try:
        for ep in range(args.episodes):
            obs, reset_info = env.reset(seed=1000 + ep)
            total_reward = 0.0
            terminated = truncated = False
            last_info = reset_info
            while not (terminated or truncated):
                action, _ = policy.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = env.step(action)
                total_reward += float(reward)
            records.append({
                "reward": total_reward,
                "fell": bool(last_info.get("fell", terminated)),
                "pitch_rms": float(last_info.get("episode_pitch_rms_deg", np.nan)),
                "roll_rms": float(last_info.get("episode_roll_rms_deg", np.nan)),
                "heading_rms": float(last_info.get("episode_heading_rms_deg", np.nan)),
                "distance": float(last_info.get("episode_forward_distance_m", np.nan)),
                "duration": float(last_info.get("episode_duration_s", np.nan)),
            })
            print(
                f"episode {ep + 1:02d}: {'FELL' if records[-1]['fell'] else 'survived'} "
                f"duration={records[-1]['duration']:.2f}s distance={records[-1]['distance']:.2f}m "
                f"pitch_RMS={records[-1]['pitch_rms']:.2f}deg "
                f"roll_RMS={records[-1]['roll_rms']:.2f}deg "
                f"heading_RMS={records[-1]['heading_rms']:.2f}deg"
            )
    finally:
        env.close()
    print("\nSUMMARY")
    for key in ("duration", "distance", "pitch_rms", "roll_rms", "heading_rms"):
        vals = np.asarray([r[key] for r in records], dtype=float)
        print(f"{key}: mean={np.nanmean(vals):.3f}, std={np.nanstd(vals):.3f}")
    print(f"fallen episodes: {sum(r['fell'] for r in records)}/{len(records)}")


if __name__ == "__main__":
    main()
