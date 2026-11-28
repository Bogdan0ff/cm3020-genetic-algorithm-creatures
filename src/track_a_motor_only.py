#!/usr/bin/env python3
"""
Track A: Fixed Body Plan, Motor Control Evolution Only

Tests the hypothesis that freezing morphology (body geometry, topology, mass)
and evolving ONLY motor control genes (waveform, amplitude, frequency) prevents
ballistic exploits and forces genuine climbing gaits.

Two templates:
  1. QUADRUPED_TEMPLATE from legged_ga.py (baseline flat-terrain walker)
  2. CLIMBER_TEMPLATE (hand-designed for ~40° slope: longer legs, wider stance,
     lower/heavier body, nose-forward weight bias)

Mask: columns 14 (I_WFORM), 15 (I_AMP), 16 (I_FREQ) free; all other genes frozen.
Simulation: AmpWiredSimulation to activate I_AMP gene locally.

Usage:
    python3 track_a_motor_only.py --budget-hours 6.3

Outputs:
    results/waypoint_trackA/quadruped/    - Template 1 results
    results/waypoint_trackA/climber/      - Template 2 results
    results/waypoint_trackA/champion.csv  - Best of the two
"""

import argparse
import os
import time
import json

import numpy as np

import mask_ga
import genome


# Gene column constants (from legged_ga.py)
I_SHAPE  = 0
I_LEN    = 1
I_RAD    = 2
I_RECUR  = 3
I_MASS   = 4
I_JTYPE  = 5
I_JPAR   = 6
I_JAXIS  = 7
I_RPY1   = 8
I_RPY2   = 9
I_RPY3   = 10
I_XYZ1   = 11
I_XYZ2   = 12
I_XYZ3   = 13
I_WFORM  = 14
I_AMP    = 15
I_FREQ   = 16


def _gene(length, radius, recur, parent, axis,
          rpy1, rpy2, rpy3, xyz1, xyz2, xyz3,
          waveform, amp, freq, mass=0.5):
    """Build a single gene array from human-readable parameters (all 0-1)."""
    g = np.zeros(17)
    g[I_SHAPE] = 0.5
    g[I_LEN]   = length
    g[I_RAD]   = radius
    g[I_RECUR] = recur
    g[I_MASS]  = mass
    g[I_JTYPE] = 0.9
    g[I_JPAR]  = parent
    g[I_JAXIS] = axis
    g[I_RPY1]  = rpy1
    g[I_RPY2]  = rpy2
    g[I_RPY3]  = rpy3
    g[I_XYZ1]  = xyz1
    g[I_XYZ2]  = xyz2
    g[I_XYZ3]  = xyz3
    g[I_WFORM] = waveform
    g[I_AMP]   = amp
    g[I_FREQ]  = freq
    return g


# Template 1: Baseline quadruped from legged_ga.py (unchanged)
QUADRUPED_TEMPLATE = np.array([
    # Gene 0 — body: wide, flat, heavy root
    _gene(length=0.30, radius=0.30, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.9),

    # Gene 1 — front upper legs: 2 copies, X-axis, sideways offset
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.0,
          xyz1=0.45, xyz2=0.20, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 2 — back upper legs: 2 copies, anti-phase
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.5,
          xyz1=0.45, xyz2=-0.20, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 3 — lower leg / foot: hangs below each upper leg
    _gene(length=0.22, radius=0.05, recur=0.0,
          parent=0.0, axis=0.4,
          rpy1=0.08, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.30,
          waveform=0.9, amp=1.0, freq=0.70),

    # Gene 4 — forward spine extension
    _gene(length=0.20, radius=0.15, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.35, xyz3=0.0,
          waveform=0.9, amp=0.3, freq=0.3),

    # Gene 5 — tail stabiliser
    _gene(length=0.18, radius=0.10, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=-0.35, xyz3=0.0,
          waveform=0.9, amp=0.2, freq=0.3),
])


# Template 2: CLIMBER variant optimized for ~40° slope
# Key changes from QUADRUPED_TEMPLATE:
#   - Lower body radius (0.25 vs 0.30) → lower center of mass
#   - Heavier body mass (0.95 vs 0.9) → resists flip/launch
#   - Wider stance (xyz1=0.55 vs 0.45) → lateral stability
#   - Longer lower legs (0.28 vs 0.22) → better reach uphill
#   - Higher leg frequency (0.65 vs 0.55) → faster gait for momentum
#   - Heavier spine (mass 0.70 vs default 0.5) → nose-forward weight bias for traction
CLIMBER_TEMPLATE = np.array([
    # Gene 0 — body: LOWER and HEAVIER
    _gene(length=0.30, radius=0.25, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.95),

    # Gene 1 — front upper legs: WIDER stance, HIGHER frequency
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.0,
          xyz1=0.55, xyz2=0.20, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.65),

    # Gene 2 — back upper legs: WIDER stance, HIGHER frequency
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.5,
          xyz1=0.55, xyz2=-0.20, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.65),

    # Gene 3 — lower leg: LONGER for better uphill reach
    _gene(length=0.28, radius=0.05, recur=0.0,
          parent=0.0, axis=0.4,
          rpy1=0.08, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.35,
          waveform=0.9, amp=1.0, freq=0.70),

    # Gene 4 — spine: HEAVIER for nose-forward weight distribution
    _gene(length=0.20, radius=0.15, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.35, xyz3=0.0,
          waveform=0.9, amp=0.3, freq=0.3,
          mass=0.70),

    # Gene 5 — tail: unchanged
    _gene(length=0.18, radius=0.10, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=-0.35, xyz3=0.0,
          waveform=0.9, amp=0.2, freq=0.3),
])


def run_parallel_split(budget_hours, base_output_dir):
    """
    Run both templates sequentially, splitting the budget 40/60.

    Template 1 (QUADRUPED): ~40% of budget
    Template 2 (CLIMBER):   ~60% of budget

    After both runs, compare champions and copy the better one to the
    top-level champion.csv + champion_meta.json.

    Args:
        budget_hours: total budget in hours
        base_output_dir: results/waypoint_trackA/
    """
    os.makedirs(base_output_dir, exist_ok=True)

    # Mask: only motor columns (14, 15, 16) free
    free_mask = mask_ga.make_column_mask(6, [I_WFORM, I_AMP, I_FREQ])

    # Budget split
    budget_1 = budget_hours * 0.40
    budget_2 = budget_hours * 0.60

    templates = [
        ("quadruped", QUADRUPED_TEMPLATE, budget_1),
        ("climber",   CLIMBER_TEMPLATE,   budget_2),
    ]

    results = []

    for template_name, template, budget in templates:
        output_dir = os.path.join(base_output_dir, template_name)
        os.makedirs(output_dir, exist_ok=True)

        print("=" * 80, flush=True)
        print(f"Track A: Running template '{template_name}' with {budget:.2f}h budget", flush=True)
        print("=" * 80, flush=True)
        print(flush=True)

        start_time = time.time()

        mask_ga.run_escalation_driver(
            track_name=f"trackA_{template_name}",
            template=template,
            free_mask=free_mask,
            output_dir=output_dir,
            budget_hours=budget,
            sim_id=10,  # unique ID for this track
            ladder=None,  # use default ladder
            sim_class=mask_ga.AmpWiredSimulation,  # activate I_AMP gene
            gene_log_note=f"motor_cols_only(14,15,16)_template={template_name}",
        )

        elapsed = (time.time() - start_time) / 60.0

        # Load champion results
        champ_path = os.path.join(output_dir, "champion.csv")
        meta_path = os.path.join(output_dir, "champion_meta.json")

        if os.path.exists(champ_path) and os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)

            results.append({
                "template": template_name,
                "champion_path": champ_path,
                "meta_path": meta_path,
                "waypoints_reached": meta.get("waypoints_reached", 0),
                "fitness": meta.get("fitness", -1.0),
                "force": meta.get("force", 0),
                "elapsed_min": elapsed,
                "meta": meta,
            })

            print(flush=True)
            print(f"Template '{template_name}' complete: "
                  f"WP={meta.get('waypoints_reached', 0)} "
                  f"fit={meta.get('fitness', -1.0):.3f} "
                  f"force={meta.get('force', 0)}N "
                  f"({elapsed:.1f} min)", flush=True)
            print(flush=True)
        else:
            print(f"WARNING: No champion found for template '{template_name}'", flush=True)
            print(flush=True)

    # Compare and pick the best champion
    if not results:
        print("ERROR: No champions produced by any template.", flush=True)
        return

    # Sort by (waypoints_reached DESC, fitness DESC)
    results.sort(key=lambda r: (r["waypoints_reached"], r["fitness"]), reverse=True)
    best = results[0]

    print("=" * 80, flush=True)
    print("Track A: Champion Selection", flush=True)
    print("=" * 80, flush=True)
    for r in results:
        marker = "*** CHAMPION ***" if r == best else ""
        print(f"  {r['template']:12s}: WP={r['waypoints_reached']} fit={r['fitness']:7.3f} "
              f"force={r['force']:2d}N {marker}", flush=True)
    print(flush=True)

    # Copy best champion to top-level
    import shutil
    top_champ_path = os.path.join(base_output_dir, "champion.csv")
    top_meta_path = os.path.join(base_output_dir, "champion_meta.json")

    shutil.copy(best["champion_path"], top_champ_path)

    # Update meta to record which template won
    final_meta = best["meta"].copy()
    final_meta["winning_template"] = best["template"]
    final_meta["track_name"] = "trackA_motor_only"
    final_meta["mask_note"] = "motor_cols_only(14,15,16)_best_of_quadruped_and_climber"

    with open(top_meta_path, 'w') as f:
        json.dump(final_meta, f, indent=2)

    print(f"Top-level champion written to {top_champ_path}", flush=True)
    print(f"Winning template: {best['template']}", flush=True)
    print(f"Verify with: python3 verify_champion.py {top_champ_path} --sim-class amp", flush=True)
    print(flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Track A: Motor-only evolution on fixed quadruped body plans"
    )
    parser.add_argument("--budget-hours", type=float, default=6.3,
                        help="Total wall-clock budget in hours (split 40/60 between templates)")
    args = parser.parse_args()

    base_output_dir = os.path.join(
        os.path.dirname(__file__),
        "results",
        "waypoint_trackA"
    )

    print(flush=True)
    print("=" * 80, flush=True)
    print("Track A: Fixed Body Plan, Motor Control Evolution Only", flush=True)
    print("=" * 80, flush=True)
    print(f"Budget: {args.budget_hours:.2f}h total (split 40/60 between templates)", flush=True)
    print(f"Output: {base_output_dir}", flush=True)
    print(f"Mask: motor columns only (14=waveform, 15=amp, 16=freq)", flush=True)
    print(f"Sim: AmpWiredSimulation (I_AMP gene active)", flush=True)
    print(flush=True)

    run_parallel_split(args.budget_hours, base_output_dir)

    print("=" * 80, flush=True)
    print("Track A: Run Complete", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
