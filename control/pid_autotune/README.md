# PID gain search

This is the retained multi-candidate PID tuner. It tests positive and negative initial pitch disturbances, searches Kp/Kd combinations, refines around the best candidate, and writes a gain JSON plus a CSV history. It is a simulation search, not a hardware tune.

```bash
python control/pid_autotune/auto_tune_stand.py --duration 2.5 --tilt-deg 3 --refine-rounds 2
```
  