# Deino — in-house biped robot

Deino is an in-house , wheel-legged biped robot. This repository contains the original mesh-based MuJoCo model, its simulation scene, a multi-candidate PID gain search, and the latest SAC forward-locomotion training code. The robot XML, scene, link geometry, joint layout, and original CAD mesh names are preserved.

## Repository map

```text
Deino/
├── robot_model/
│   ├── deino.xml                 # Original articulated MJCF
│   ├── scene.xml                 # Floor, lighting, camera and scene
│   ├── assets/                   # 44 per-part STL files
│   ├── actuator_limits.csv
│   └── joint_limits.csv
├── control/
│   └── pid_autotune/             # Multi-candidate Kp/Kd search + its small controller dependency
├── learning/
│   └── sac/                      # SAC environment, training, eval and viewer
├── .gitignore
└── README.md
```

## Actuators and joint limits

All angles are radians. Position-servo effort limits are the original MJCF `forcerange` values. Wheel motors are direct torque actuators with ±3 N·m control/force limits (gear 1). These are simulation limits, not verified hardware ratings.

| Actuator | Joint | Type | Joint position range | Control range | Force range |
|---|---|---|---:|---:|---:|
| `R_hip_roll` | `R_hip_roll` | Position servo | [-0.5, 0.5] | [-0.5, 0.5] rad | [-8, 8] |
| `R_hip_pitch` | `R_hip_pitch` | Position servo | [-1.3, 1.3] | [-1.3, 1.3] rad | [-8, 8] |
| `R_knee` | `R_knee` | Position servo | [-1.2354, 1.4] | [-1.2354, 1.4] rad | [-8, 8] |
| `R_wheel` | `R_wheel` | Torque motor | Continuous | [-3, 3] Nm | [-3, 3] Nm |
| `L_hip_roll` | `L_hip_roll` | Position servo | [-0.5, 0.5] | [-0.5, 0.5] rad | [-8, 8] |
| `L_hip_pitch` | `L_hip_pitch` | Position servo | [-1.3, 1.3] | [-1.3, 1.3] rad | [-8, 8] |
| `L_knee` | `L_knee` | Position servo | [-1.2352, 1.4] | [-1.2352, 1.4] rad | [-8, 8] |
| `L_wheel` | `L_wheel` | Torque motor | Continuous | [-3, 3] Nm | [-3, 3] Nm |

The joint damping, armature and friction-loss values remain those in the original MJCF. Wheel joints are continuous; no artificial angular stop is added. See `robot_model/joint_limits.csv` and `robot_model/actuator_limits.csv` for machine-readable tables.

## CAD assets

The model references 44 individual STL components by exact filename. Place those original CAD exports in `robot_model/assets/`. The assembled `Deino.stl` is not a substitute for articulated part meshes. The archive includes `REQUIRED_COMPONENT_MESHES.txt`; import from your existing `~/Deino` tree with `python tools/import_cad_assets.py`.

## Setup and validation

Use the existing Python environment if it already has the packages installed:

```bash
python -m pip install -r learning/sac/requirements-sac.txt
python learning/sac/check_sac_setup.py
```
  

## PID search

```bash
python -m pip install -r control/pid_autotune/requirements.txt
python control/pid_autotune/auto_tune_stand.py --duration 2.5 --tilt-deg 3 --refine-rounds 2
```

## SAC forward locomotion

See [`learning/sac/README.md`](learning/sac/README.md) for reward terms, curriculum, training, evaluation and viewer commands. The SAC task is balanced wheeled forward locomotion; it does not synthesize a footstep gait.

