#!/usr/bin/env python3
"""Compile the original Deino model and check SAC environment readiness."""
from pathlib import Path
import re
import sys
import mujoco

ROOT = Path(__file__).resolve().parents[2]
ROBOT = ROOT / "robot_model"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deino_sac_env import DeinoSACEnv

def main():
    scene = ROBOT / "scene.xml"
    robot = ROBOT / "deino.xml"
    text = robot.read_text()
    expected = re.findall(r'<mesh\s+name="[^"]+"\s+file="([^"]+\.stl)"', text)
    missing = [name for name in expected if not (ROBOT / "assets" / name).is_file()]
    print(f"Original CAD meshes: {len(expected)-len(missing)}/{len(expected)} available")
    if missing:
        raise SystemExit("Missing STL assets: " + ", ".join(missing))
    model = mujoco.MjModel.from_xml_path(str(scene))
    print(f"MuJoCo compile: PASS | bodies={model.nbody}, joints={model.njnt}, actuators={model.nu}")
    if model.nu != 8:
        raise SystemExit(f"Expected 8 actuators; got {model.nu}")
    env = DeinoSACEnv(scene, target_speed=0.0, pitch_reset_deg=0, roll_reset_deg=0, yaw_reset_deg=0)
    try:
        obs, info = env.reset(seed=1)
        print(f"Observation: {obs.shape}; action: {env.action_space.shape}")
        print(f"Initial wheel contacts: {info['initial_wheel_contacts']}/2; base z={info['initial_base_z_m']:.4f} m")
        if info['initial_wheel_contacts'] != 2:
            raise SystemExit("Wheel contact check failed; do not train yet.")
        _, _, terminated, _, _ = env.step(env.action_space.sample() * 0)
        if terminated: raise SystemExit("Environment terminated on zero-action step.")
    finally: env.close()
    print("SAC setup: READY")
if __name__ == '__main__': main()
