#!/usr/bin/env python3
"""Run a local simulation-based coarse-to-fine PID search for Deino.

This is controller gain search, not policy/RL training. It compiles the user's
existing XML and performs repeatable MuJoCo trials from the original CAD pose.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_SCENE = ROOT / "robot_model" / "scene.xml"
RESULTS = Path(__file__).resolve().parent / "results"

import mujoco

from deino_stand_tuning import evaluate_candidate

# Empirical local linearization inferred from the user's pulse test:
# +1.5 Nm: +4.000 -> -3.224 deg; 0 Nm: +4.000 -> +4.124 deg;
# -1.5 Nm: +4.000 -> +11.216 deg, each over 0.12 s.
T_PULSE = 0.12
THETA0 = math.radians(4.0)
THETA_ZERO = math.radians(4.124)
THETA_POS = math.radians(-3.224)
THETA_NEG = math.radians(11.216)
TAU = 1.5
EMPIRICAL_A = 2.0 * (THETA_ZERO - THETA0) / (THETA0 * T_PULSE**2)
EMPIRICAL_B = (THETA_POS - THETA_NEG) / (TAU * T_PULSE**2)
SEED_KP = (4.0**2 + EMPIRICAL_A) / abs(EMPIRICAL_B)
SEED_KD = (2.0 * 1.0 * 4.0) / abs(EMPIRICAL_B)


def main() -> None:
    ap = argparse.ArgumentParser(description="Automatically tune Deino wheel-balance PD gains")
    ap.add_argument("--scene", default=str(ROBOT_SCENE))
    ap.add_argument("--duration", type=float, default=2.5, help="seconds per signed trial")
    ap.add_argument("--tilt-deg", type=float, default=3.0, help="positive and negative initial test tilt")
    ap.add_argument("--refine-rounds", type=int, default=2)
    ap.add_argument("--validate-duration", type=float, default=5.0)
    ap.add_argument("--validate-tilt-deg", type=float, default=4.0)
    ap.add_argument("--output", default=str(RESULTS / "best_stand_gains.json"))
    ap.add_argument("--history", default=str(RESULTS / "pid_tuning_history.csv"))
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.scene).resolve()
    print(f"Compiling model: {model_path}")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    print(f"MuJoCo model compiled: nbody={model.nbody}, njnt={model.njnt}, nu={model.nu}")
    print(f"Empirical local dynamics from your torque pulse test: A={EMPIRICAL_A:.3f} 1/s^2, B={EMPIRICAL_B:.3f} rad/s^2/Nm")
    print(f"Starting empirical PD seed: Kp={SEED_KP:.4f}, Ki=0, Kd={SEED_KD:.4f}")
    print("Each candidate is tested from both +tilt and -tilt, with wheels placed in floor contact.")

    kp_factors = [0.45, 0.65, 0.80, 0.95, 1.10, 1.30, 1.60, 2.00]
    kd_factors = [0.40, 0.60, 0.80, 1.00, 1.25, 1.60, 2.00, 2.50]
    candidates = {(round(SEED_KP * a, 7), round(SEED_KD * b, 7))
                  for a in kp_factors for b in kd_factors}
    tried: set[tuple[float, float]] = set()
    results: list[dict] = []

    def run_candidates(batch: list[tuple[float, float]]) -> None:
        for kp, kd in batch:
            key = (round(kp, 7), round(kd, 7))
            if key in tried:
                continue
            tried.add(key)
            r = evaluate_candidate(model, kp, kd, args.tilt_deg, args.duration)
            results.append(r)
            p, m = r["plus"], r["minus"]
            print(
                f"[{len(tried):03d}] Kp={kp:.4f} Kd={kd:.4f} score={r['score']:.3f} "
                f"+tilt peak/RMS={p['peak_pitch_deg']:.1f}/{p['last1s_pitch_rms_deg']:.1f}deg "
                f"-tilt peak/RMS={m['peak_pitch_deg']:.1f}/{m['last1s_pitch_rms_deg']:.1f}deg "
                f"contacts={p['both_wheel_contact_fraction']:.2f}/{m['both_wheel_contact_fraction']:.2f} "
                f"{'PASS' if r['stable_both_directions'] else 'no'}"
            , flush=True)
            with Path(args.history).open("w", newline="") as f:
                fieldnames = ["kp_nm_per_rad", "kd_nm_s_per_rad", "score", "stable_both_directions",
                              "plus_peak_deg", "plus_rms_deg", "plus_min_z_m", "plus_contacts",
                              "minus_peak_deg", "minus_rms_deg", "minus_min_z_m", "minus_contacts"]
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for item in sorted(results, key=lambda x: x["score"]):
                    w.writerow({
                        "kp_nm_per_rad": item["kp_nm_per_rad"],
                        "kd_nm_s_per_rad": item["kd_nm_s_per_rad"],
                        "score": item["score"],
                        "stable_both_directions": item["stable_both_directions"],
                        "plus_peak_deg": item["plus"]["peak_pitch_deg"],
                        "plus_rms_deg": item["plus"]["last1s_pitch_rms_deg"],
                        "plus_min_z_m": item["plus"]["min_base_z_m"],
                        "plus_contacts": item["plus"]["both_wheel_contact_fraction"],
                        "minus_peak_deg": item["minus"]["peak_pitch_deg"],
                        "minus_rms_deg": item["minus"]["last1s_pitch_rms_deg"],
                        "minus_min_z_m": item["minus"]["min_base_z_m"],
                        "minus_contacts": item["minus"]["both_wheel_contact_fraction"],
                    })

    run_candidates(sorted(candidates))
    for round_idx in range(max(0, args.refine_rounds)):
        best = min(results, key=lambda x: x["score"])
        center_kp = best["kp_nm_per_rad"]
        center_kd = best["kd_nm_s_per_rad"]
        local_factors = [0.72, 0.86, 1.0, 1.16, 1.38]
        batch = [(round(center_kp * a, 7), round(center_kd * b, 7))
                 for a in local_factors for b in local_factors]
        print(f"\nREFINEMENT ROUND {round_idx + 1}: centered on Kp={center_kp:.4f}, Kd={center_kd:.4f}")
        run_candidates(batch)

    best = min(results, key=lambda x: x["score"])
    validation_plus = evaluate_candidate(model, best["kp_nm_per_rad"], best["kd_nm_s_per_rad"],
                                          args.validate_tilt_deg, args.validate_duration)
    # evaluate_candidate already tests both signs; use the same validation record.
    output = {
        "controller": "Deino wheel-balance PD; empirically seeded and simulation-searched",
        "kp_nm_per_rad": best["kp_nm_per_rad"],
        "ki_nm_per_rad_s": 0.0,
        "kd_nm_s_per_rad": best["kd_nm_s_per_rad"],
        "drive_sign": 1.0,
        "maximum_total_wheel_torque_nm": 5.5,
        "velocity_damping_s_per_m": 0.04,
        "empirical_seed": {"A_per_s2": EMPIRICAL_A, "B_rad_s2_per_nm": EMPIRICAL_B,
                            "kp": SEED_KP, "kd": SEED_KD},
        "search_score": best["score"],
        "search_stable_both_directions": best["stable_both_directions"],
        "validation_tilt_deg": args.validate_tilt_deg,
        "validation_duration_s": args.validate_duration,
        "validation_stable_both_directions": validation_plus["stable_both_directions"],
        "validation_plus": validation_plus["plus"],
        "validation_minus": validation_plus["minus"],
        "warning": "Simulation-tuned gains only; validate torque/current limits before hardware use.",
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")

    print("\nBEST SEARCH CANDIDATE")
    print(f"  Kp={output['kp_nm_per_rad']:.6f} Nm/rad")
    print("  Ki=0 Nm/(rad s)")
    print(f"  Kd={output['kd_nm_s_per_rad']:.6f} Nm s/rad")
    print(f"  search stable both directions: {best['stable_both_directions']}")
    print(f"  4-degree validation stable both directions: {validation_plus['stable_both_directions']}")
    print(f"  gain file: {Path(args.output).resolve()}")
    print(f"  search history: {Path(args.history).resolve()}")
    if validation_plus["stable_both_directions"]:
        print("RESULT: VALIDATED IN THIS MUJOCO STAND TEST")
    else:
        print("RESULT: BEST CANDIDATE SAVED, BUT NO STABLE GAINS FOUND YET")
        print("Review the contact fractions and trial metrics before increasing search duration.")

if __name__ == "__main__":
    main()
