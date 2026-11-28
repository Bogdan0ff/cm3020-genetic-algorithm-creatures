#!/usr/bin/env python3
"""
Automated escalation driver for the 3-waypoint traverse evolution.

Runs batches of GA evolution.  After each batch it checks whether progress
has been made (more waypoints reached, or >2% fitness gain).  If the driver
stalls for K consecutive batches it climbs an escalation ladder that increases
population size, generation count, mutation rate, and crucially motor force
(the most likely lever for enabling a creature to climb a 40° slope).

Runs until the wall-clock budget or batch cap is reached — no hard success gate.
On exit it prints a summary: best tier achieved, best distance-to-next-waypoint,
and the viewer command to watch the champion.

Usage:
    python3 evolve_driver.py                       # 3-hour default
    python3 evolve_driver.py --budget-hours 6
    python3 evolve_driver.py --budget-hours 0.25   # quick 15-min test
    python3 evolve_driver.py --max-batches 10      # fixed batch count
"""

import argparse
import csv
import json
import os
import time

import numpy as np

import genome
import waypoint_ga
import waypoint_config as cfg


# ----------------------------------------------------------------------- ladder
# Each level ramps up population, generation length, mutation, and especially
# motor force (5 → 8 → 12 → 16 → 20 N).  Higher force means the joints can
# push harder against gravity — the most direct fix for "too weak to climb".

ESCALATION_LADDER = [
    # Level 0 — quick exploration
    dict(pop=10, gens=10, mut=0.10, shrink=0.25, grow=0.10,
         force=5,  seed_frac=0.30, noise=0.10),
    # Level 1 — more individuals
    dict(pop=20, gens=15, mut=0.10, shrink=0.20, grow=0.10,
         force=8,  seed_frac=0.40, noise=0.10),
    # Level 2 — higher force, more mutation for variation
    dict(pop=20, gens=20, mut=0.15, shrink=0.15, grow=0.10,
         force=12, seed_frac=0.40, noise=0.12),
    # Level 3 — aggressive force escalation
    dict(pop=30, gens=20, mut=0.15, shrink=0.10, grow=0.10,
         force=16, seed_frac=0.50, noise=0.12),
    # Level 4 — maximum effort
    dict(pop=30, gens=25, mut=0.20, shrink=0.10, grow=0.15,
         force=20, seed_frac=0.50, noise=0.15),
]

STALL_THRESHOLD = 2       # batches without progress before climbing the ladder
DIVERSITY_SEED_FRAC = 0.1 # seed fraction used during a diversity-restart batch
LOG_FIELDS = [
    "batch", "level", "force", "pop", "gens",
    "best_fit", "waypoints_reached", "closest_dist",
    "elapsed_min", "tier",
]


def tier_label(n):
    return {0: "T0-height_gain", 1: "T1-peak_reached", 2: "T2-full_traverse"}.get(n, f"T{n}")


# ----------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Automated 3-waypoint traverse evolution driver"
    )
    parser.add_argument("--budget-hours", type=float, default=3.0,
                        help="Wall-clock time budget in hours (default: 3.0)")
    parser.add_argument("--max-batches", type=int, default=1000,
                        help="Hard batch count ceiling (default: 1000)")
    parser.add_argument("--output-dir", type=str, default="results/waypoint",
                        help="Root output directory (default: results/waypoint)")
    parser.add_argument("--gene-count", type=int, default=3,
                        help="Gene count for fresh random creatures (default: 3)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    champion_path = os.path.join(args.output_dir, "champion.csv")
    log_path = os.path.join(args.output_dir, "driver_log.csv")

    # CSV log — append-safe so restarts accumulate rather than overwrite
    write_header = not os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    log_writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
    if write_header:
        log_writer.writeheader()
        log_file.flush()

    budget_seconds = args.budget_hours * 3600
    start_time = time.time()

    # Driver state
    level = 0
    stall_count = 0
    diversity_mode = False

    # Global bests (used to judge progress and update champion.csv)
    global_best_wp = 0
    global_best_fit = -1.0
    global_best_dist = float('inf')

    batch_num = 0

    print("=" * 70)
    print("3-WAYPOINT TRAVERSE EVOLUTION DRIVER")
    print(f"  Budget : {args.budget_hours:.1f} hours  |  Max batches: {args.max_batches}")
    print(f"  Output : {args.output_dir}")
    print(f"  Champion: {champion_path}")
    print(f"  Log     : {log_path}")
    print()
    print("  Waypoints:")
    for wp in cfg.WAYPOINTS:
        print(f"    {wp['name']:10s}  pos={wp['pos']}  r={wp['radius']}")
    print("=" * 70)
    print()

    while True:
        elapsed = time.time() - start_time

        if elapsed >= budget_seconds:
            print(f"\nTime budget exhausted ({args.budget_hours:.1f}h). Stopping.")
            break
        if batch_num >= args.max_batches:
            print(f"\nMax batches ({args.max_batches}) reached. Stopping.")
            break

        lv = ESCALATION_LADDER[level]
        actual_seed_frac = DIVERSITY_SEED_FRAC if diversity_mode else lv["seed_frac"]
        if diversity_mode:
            print("  [Diversity restart: reduced seeding for fresh exploration]")
            diversity_mode = False

        batch_dir = os.path.join(args.output_dir, f"batch_{batch_num:04d}")
        remaining_h = (budget_seconds - elapsed) / 3600
        print(f"Batch {batch_num:04d} | Level {level}/{len(ESCALATION_LADDER)-1} | "
              f"Force={lv['force']}N | Pop={lv['pop']} | Gens={lv['gens']} | "
              f"Elapsed={elapsed/60:.1f}min | Remaining={remaining_h:.2f}h")

        summary = waypoint_ga.run_waypoint_batch(
            batch_id=batch_num,
            pop_size=lv["pop"],
            num_generations=lv["gens"],
            gene_count=args.gene_count,
            mutation_rate=lv["mut"],
            shrink_rate=lv["shrink"],
            grow_rate=lv["grow"],
            motor_force=lv["force"],
            seed_fraction=actual_seed_frac,
            seed_noise=lv["noise"],
            champion_path=champion_path,
            output_dir=batch_dir,
        )

        batch_wp = summary["best_waypoints_reached"]
        batch_fit = summary["best_fitness"]
        batch_dist = summary["best_closest_dist"]
        batch_dna = summary["best_genome"]
        elapsed_now = time.time() - start_time

        # ------- champion update (driver owns champion.csv)
        is_better = (
            batch_wp > global_best_wp or
            (batch_wp == global_best_wp and batch_fit > global_best_fit)
        )
        if is_better and batch_dna is not None:
            genome.Genome.to_csv(batch_dna, champion_path)
            # Save metadata alongside champion so viewer knows the training force
            meta = {
                "force": lv["force"],
                "level": level,
                "batch": batch_num,
                "waypoints_reached": batch_wp,
                "fitness": round(batch_fit, 4),
                "tier": tier_label(batch_wp),
                "elapsed_min": round(elapsed_now / 60, 2),
            }
            meta_path = champion_path.replace(".csv", "_meta.json")
            with open(meta_path, "w") as mf:
                json.dump(meta, mf, indent=2)
            print(f"  *** New champion saved: "
                  f"WP={batch_wp} ({tier_label(batch_wp)})  "
                  f"fit={batch_fit:.3f}  dist={batch_dist:.2f}  force={lv['force']}N ***")

        # ------- update global bests
        if batch_wp > global_best_wp:
            global_best_wp = batch_wp
            global_best_dist = batch_dist
            global_best_fit = batch_fit
        elif batch_wp == global_best_wp:
            if batch_fit > global_best_fit:
                global_best_fit = batch_fit
            if batch_dist < global_best_dist:
                global_best_dist = batch_dist

        # ------- log row
        log_writer.writerow({
            "batch": batch_num,
            "level": level,
            "force": lv["force"],
            "pop": lv["pop"],
            "gens": lv["gens"],
            "best_fit": round(batch_fit, 4),
            "waypoints_reached": batch_wp,
            "closest_dist": round(batch_dist, 4) if batch_dist != float('inf') else 9999,
            "elapsed_min": round(elapsed_now / 60, 2),
            "tier": tier_label(batch_wp),
        })
        log_file.flush()

        # ------- progress check
        progressed = (
            batch_wp > global_best_wp or
            (batch_wp == global_best_wp and
             batch_fit > global_best_fit * 1.02)  # >2% gain counts as progress
        )
        # Note: global bests already updated above, so re-check against fresh values
        progressed = is_better

        if progressed:
            stall_count = 0
        else:
            stall_count += 1

        print(f"  -> {tier_label(batch_wp)} | "
              f"fit={batch_fit:.3f} | distNext={batch_dist:.2f} | "
              f"stall={stall_count}/{STALL_THRESHOLD}")

        # ------- escalate if stalled
        if stall_count >= STALL_THRESHOLD:
            if level < len(ESCALATION_LADDER) - 1:
                level += 1
                stall_count = 0
                print(f"\n  >>> Escalating to Level {level} "
                      f"(force={ESCALATION_LADDER[level]['force']}N, "
                      f"pop={ESCALATION_LADDER[level]['pop']}) <<<\n")
            else:
                # Top of ladder — inject diversity
                diversity_mode = True
                stall_count = 0
                print("\n  >>> Top of ladder — diversity restart <<<\n")

        batch_num += 1

    log_file.close()

    # ------- final summary
    elapsed_total = time.time() - start_time
    print()
    print("=" * 70)
    print("EVOLUTION COMPLETE — SUMMARY")
    print(f"  Batches run      : {batch_num}")
    print(f"  Time elapsed     : {elapsed_total/3600:.2f}h")
    print(f"  Best tier        : {tier_label(global_best_wp)}")
    print(f"  Waypoints reached: {global_best_wp}/2")
    print(f"  Best dist-to-next: {global_best_dist:.3f}")
    print(f"  Final force level: {ESCALATION_LADDER[level]['force']}N (Level {level})")
    print()
    if os.path.exists(champion_path):
        print(f"  Champion: {champion_path}")
        print(f"  Visualize with:")
        print(f"    python3 waypoint_viewer.py {champion_path}")
    else:
        print("  No champion saved (check that at least one batch completed).")
    print()
    print(f"  Progress log: {log_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
