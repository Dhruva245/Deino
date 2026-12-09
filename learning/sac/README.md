# SAC locomotion

Deino uses Soft Actor-Critic (SAC) with a continuous 8-value action: six small leg-position residuals around the original `cad_pose`, plus independent right/left wheel torque commands. The task is balanced wheeled forward locomotion, not a footstep gait.

## Reward (per control step)

| Term | Weight | Definition / intent |
|---|---:|---|
| Upright | +2.20 | `exp(-(pitch/0.20)^2 -(roll/0.20)^2)` |
| Forward speed | +1.60 | `exp(-((vx-target)/0.18)^2)` |
| Heading | +0.65 | `exp(-(yaw_error/0.30)^2)` |
| Base height | +0.70 | `exp(-((z-z_nominal)/0.055)^2)` |
| Wheel contacts | +0.20 | Number of wheel contacts / 2 |
| Pitch/roll gyro | -0.045 | Squared roll and pitch rates |
| Yaw gyro | -0.035 | Squared yaw rate |
| Lateral speed | -0.50 | Squared lateral velocity |
| Heading error | -0.25 | Squared yaw error scaled by 0.5 rad |
| Leg deviation | -0.025 | Squared normalized deviation from CAD pose |
| Wheel effort | -0.012 | Squared normalized wheel actions |
| Action smoothness | -0.008 | Squared action change |
| Alive bonus | +0.20 | Surviving the current step |

Episodes terminate for excessive pitch/roll, invalid base height, excessive lateral displacement, or leaving the bounded test area.

## Train

From repository root, after asset import and setup validation:

```bash
python -m pip install -r learning/sac/requirements-sac.txt
python learning/sac/check_sac_setup.py
python learning/sac/train_sac.py --balance-steps 500000 --walk-steps 2000000 --target-speed 0.25
```

Artifacts are written under `learning/sac/artifacts/` and are ignored by Git. Resume with `--resume PATH_TO_SAC_ZIP`. Evaluate and view:

```bash
python learning/sac/evaluate_sac.py --model learning/sac/artifacts/models/best/best_model.zip
python learning/sac/play_sac.py --model learning/sac/artifacts/models/best/best_model.zip --speed 0.25 --real-time
python learning/sac/view_deino.py
```

**Readiness gate:** `check_sac_setup.py` must report 44/44 meshes and 2/2 wheel contacts. The current local CAD pose/contact issue must be resolved before training. No trained policy is included.
