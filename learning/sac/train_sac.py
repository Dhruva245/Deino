#!/usr/bin/env python3
"""Train Deino with Soft Actor-Critic (SAC), balance first then roll straight forward."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_SCENE = ROOT / "robot_model" / "scene.xml"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from deino_sac_env import DeinoSACEnv


class StraightSpeedCurriculumCallback(BaseCallback):
    """Ramp walking speed and reset disturbance during stage 2."""
    def __init__(self, eval_env, start_timestep: int, target_speed: float,
                 ramp_steps: int = 300_000, update_every: int = 2_000, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.start_timestep = int(start_timestep)
        self.target_speed = float(target_speed)
        self.ramp_steps = max(1, int(ramp_steps))
        self.update_every = max(1, int(update_every))
        self.last_update = -1

    def _on_step(self) -> bool:
        elapsed = max(0, self.num_timesteps - self.start_timestep)
        if elapsed - self.last_update < self.update_every and elapsed != 0:
            return True
        self.last_update = elapsed
        fraction = min(1.0, elapsed / self.ramp_steps)
        speed = self.target_speed * fraction
        pitch_rand = 0.6 + (2.0 - 0.6) * fraction
        roll_rand = 0.4 + (1.2 - 0.4) * fraction
        yaw_rand = 1.0 + (2.0 - 1.0) * fraction
        self.training_env.env_method(
            "set_task", target_speed=speed, pitch_reset_deg=pitch_rand,
            roll_reset_deg=roll_rand, yaw_reset_deg=yaw_rand,
        )
        self.eval_env.env_method(
            "set_task", target_speed=speed, pitch_reset_deg=pitch_rand,
            roll_reset_deg=roll_rand, yaw_reset_deg=yaw_rand,
        )
        if self.verbose:
            print(f"[curriculum] speed={speed:.3f} m/s, reset tilt={pitch_rand:.2f} deg", flush=True)
        return True


def make_vec_env(scene: str, target_speed: float, pitch_reset: float, roll_reset: float, seed: int):
    def _make():
        env = DeinoSACEnv(
            scene,
            target_speed=target_speed,
            pitch_reset_deg=pitch_reset,
            roll_reset_deg=roll_reset,
            yaw_reset_deg=1.0,
            episode_seconds=8.0,
            control_hz=50.0,
        )
        return Monitor(
            env,
            info_keywords=(
                "episode_pitch_rms_deg", "episode_roll_rms_deg",
                "episode_heading_rms_deg", "episode_forward_distance_m",
                "episode_duration_s", "fell",
            ),
        )
    vec = DummyVecEnv([_make])
    vec.seed(seed)
    return vec


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a SAC forward-locomotion policy for Deino")
    ap.add_argument("--scene", default=str(ROBOT_SCENE), help="Original scene XML in the project folder")
    ap.add_argument("--balance-steps", type=int, default=500_000,
                    help="Stage 1: learn upright balance at zero commanded speed")
    ap.add_argument("--walk-steps", type=int, default=2_000_000,
                    help="Stage 2: fine-tune to roll straight at 0.25 m/s")
    ap.add_argument("--target-speed", type=float, default=0.25, help="Forward speed target in m/s")
    ap.add_argument("--models-dir", default=str(ARTIFACTS / "models"))
    ap.add_argument("--logs-dir", default=str(ARTIFACTS / "logs"))
    ap.add_argument("--eval-freq", type=int, default=25_000)
    ap.add_argument("--checkpoint-freq", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", default=None, help="Optional existing SB3 SAC .zip model")
    args = ap.parse_args()

    scene = Path(args.scene).resolve()
    if not scene.is_file():
        raise SystemExit(f"Scene not found: {scene}. Run this command from the Deino project folder.")
    models_dir = Path(args.models_dir)
    logs_dir = Path(args.logs_dir)
    (models_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (models_dir / "best").mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Avoid CPU oversubscription on small locomotion MLP updates.
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    print(f"Scene: {scene}")
    print(f"Stage 1 balance steps: {args.balance_steps:,}")
    print(f"Stage 2 straight-forward steps: {args.walk_steps:,} at {args.target_speed:.3f} m/s")
    print("Policy: SAC, MLP [256, 256], continuous 8D actuator action")
    print("Action: 6 small leg-position residuals around CAD pose + 2 independent wheel torques")

    train_env = make_vec_env(str(scene), 0.0, pitch_reset=0.6, roll_reset=0.4, seed=args.seed)
    eval_env = make_vec_env(str(scene), 0.0, pitch_reset=0.8, roll_reset=0.5, seed=args.seed + 100)

    if args.resume:
        print(f"Loading SAC policy: {args.resume}")
        model = SAC.load(args.resume, env=train_env, device="auto")
    else:
        model = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=3.0e-4,
            buffer_size=400_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=(1, "step"),
            gradient_steps=1,
            ent_coef="auto_0.1",
            policy_kwargs={"net_arch": [256, 256]},
            tensorboard_log=str(logs_dir),
            seed=args.seed,
            verbose=1,
            device="auto",
        )

    def callbacks(stage: str):
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=str(models_dir / "best"),
            log_path=str(logs_dir / stage),
            eval_freq=max(1, args.eval_freq),
            n_eval_episodes=5,
            deterministic=True,
            render=False,
            verbose=1,
        )
        checkpoint_callback = CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq),
            save_path=str(models_dir / "checkpoints"),
            name_prefix=f"deino_sac_{stage}",
            save_replay_buffer=True,
            save_vecnormalize=False,
        )
        return CallbackList([eval_callback, checkpoint_callback])

    if args.balance_steps > 0:
        print("\n=== STAGE 1/2: BALANCE ===", flush=True)
        train_env.env_method("set_task", target_speed=0.0,
                             pitch_reset_deg=0.6, roll_reset_deg=0.4, yaw_reset_deg=1.0)
        eval_env.env_method("set_task", target_speed=0.0,
                            pitch_reset_deg=0.8, roll_reset_deg=0.5, yaw_reset_deg=1.0)
        model.learn(
            total_timesteps=args.balance_steps,
            callback=callbacks("balance"),
            log_interval=10,
            tb_log_name="deino_sac_balance",
            reset_num_timesteps=False,
            progress_bar=False,
        )
        model.save(str(models_dir / "deino_sac_after_balance"))

    if args.walk_steps > 0:
        print("\n=== STAGE 2/2: STRAIGHT-FORWARD LOCOMOTION ===", flush=True)
        stage2_start = int(model.num_timesteps)
        train_env.env_method("set_task", target_speed=0.0,
                             pitch_reset_deg=0.6, roll_reset_deg=0.4, yaw_reset_deg=1.0)
        eval_env.env_method("set_task", target_speed=0.0,
                            pitch_reset_deg=0.6, roll_reset_deg=0.4, yaw_reset_deg=1.0)
        walk_callbacks = callbacks("walk")
        walk_callbacks.callbacks.insert(
            0,
            StraightSpeedCurriculumCallback(
                eval_env, start_timestep=stage2_start,
                target_speed=args.target_speed, ramp_steps=min(300_000, max(1, args.walk_steps // 2)),
                update_every=2_000, verbose=1,
            ),
        )
        model.learn(
            total_timesteps=args.walk_steps,
            callback=walk_callbacks,
            log_interval=10,
            tb_log_name="deino_sac_walk",
            reset_num_timesteps=False,
            progress_bar=False,
        )

    final_path = models_dir / "deino_sac_final"
    model.save(str(final_path))
    print("\nTRAINING FINISHED")
    print(f"Final policy: {final_path}.zip")
    print(f"Best evaluated policy (when evaluation beats previous best): {models_dir / 'best' / 'best_model.zip'}")
    print("Next: python evaluate_sac.py --model models/best/best_model.zip")
    print("If no best_model.zip exists yet, evaluate models/deino_sac_final.zip instead.")
    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
