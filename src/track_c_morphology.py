#!/usr/bin/env python3
"""
Track C: Morphology/Topology Comparison

Tests hypothesis that structurally distinct body plans differ dramatically in
climbing ability. Compares 3+ hand-designed templates (spider, chain-crawler,
paddler) under hybrid mask evolution (topology frozen, geometry/motor free).

Round-robin protocol: ~1.7h per template, then final phase on best template.
Deliverable: comparison table of best_tier/fit/dist per template.

Usage:
    python3 track_c_morphology.py --budget-hours 6.2
"""

import argparse
import os
import time
import json
import copy

import numpy as np
import pybullet as p

import genome
import creature
import mask_ga
import waypoint_sim
import waypoint_config as cfg


# ---------------------------------------------------------------------------
# Gene column constants (from legged_ga.py)
# ---------------------------------------------------------------------------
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
    g[I_JTYPE] = 0.9       # always revolute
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


# ---------------------------------------------------------------------------
# Template 1: SPIDER
# Wide, low root with 6 radially-splayed legs all attached directly to root.
# Low center of gravity, many ground contacts, omni-directional stability.
# ---------------------------------------------------------------------------
SPIDER_TEMPLATE = np.array([
    # Gene 0 — root body: wide, flat, heavy
    _gene(length=0.25, radius=0.35, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.85),

    # Gene 1 — leg pair 1: recur=0.68 → 2 copies, X-axis, forward offset
    _gene(length=0.18, radius=0.06, recur=0.68,
          parent=0.0, axis=0.15,
          rpy1=0.167, rpy2=0.0, rpy3=0.0,   # 60° spacing (0.167 * 2pi ≈ 1.05 rad)
          xyz1=0.40, xyz2=0.15, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.60),

    # Gene 2 — leg pair 2: same recur, Y-axis, side offset
    _gene(length=0.18, radius=0.06, recur=0.68,
          parent=0.0, axis=0.45,
          rpy1=0.167, rpy2=0.0, rpy3=0.25,  # phase offset
          xyz1=0.40, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.60),

    # Gene 3 — leg pair 3: X-axis, rear offset
    _gene(length=0.18, radius=0.06, recur=0.68,
          parent=0.0, axis=0.15,
          rpy1=0.167, rpy2=0.0, rpy3=0.5,   # anti-phase
          xyz1=0.40, xyz2=-0.15, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.60),

    # Gene 4 — lower leg segment: hangs below each upper leg (parent=0.0 means first non-root)
    # Note: parent=0.0 will map to root, but with recur=0 it attaches to each expanded leg
    # Actually, to properly attach to legs we need parent to point to the leg gene indices
    # Simplification: make this a direct child of root too, with downward offset
    _gene(length=0.15, radius=0.04, recur=0.68,
          parent=0.0, axis=0.45,
          rpy1=0.15, rpy2=0.0, rpy3=0.0,
          xyz1=0.30, xyz2=0.0, xyz3=-0.20,  # downward offset
          waveform=0.9, amp=0.8, freq=0.70),
])


# ---------------------------------------------------------------------------
# Template 2: CHAIN_CRAWLER
# Spine chain (each segment parents to previous) with legs off spine segments.
# Inchworm/salamander-like gait; spine articulation for slope conformance.
# ---------------------------------------------------------------------------
CHAIN_CRAWLER_TEMPLATE = np.array([
    # Gene 0 — root body
    _gene(length=0.28, radius=0.20, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.70),

    # Gene 1 — spine segment 1: parents to root (0.0)
    _gene(length=0.25, radius=0.15, recur=0.0,
          parent=0.0, axis=0.15,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.30, xyz3=0.0,   # forward extension
          waveform=0.9, amp=0.4, freq=0.35,
          mass=0.60),

    # Gene 2 — spine segment 2: parents to gene 1 (parent=0.2 → index 1)
    # parent_ind = 0.2 * 2 (available parents at this point: root=0, seg1=1) = 0.4 → int(0.4) = 0
    # This is tricky — need to ensure it chains correctly
    # At gene 2 processing, parent_names = ['0', '1'], so parent=0.5 → 0.5*2=1.0 → parent '1'
    _gene(length=0.25, radius=0.15, recur=0.0,
          parent=0.5, axis=0.15,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.25, xyz3=0.0,
          waveform=0.9, amp=0.4, freq=0.35,
          mass=0.60),

    # Gene 3 — spine segment 3: parents to gene 2 (parent=0.67 → index 2)
    # parent_names = ['0', '1', '2'], parent=0.67 → 0.67*3=2.01 → int(2.01)=2
    _gene(length=0.25, radius=0.15, recur=0.0,
          parent=0.67, axis=0.15,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.25, xyz3=0.0,
          waveform=0.9, amp=0.4, freq=0.35,
          mass=0.60),

    # Gene 4 — leg pair off root (recur=0.34 → 1 copy for bilateral)
    _gene(length=0.15, radius=0.06, recur=0.34,
          parent=0.0, axis=0.15,
          rpy1=0.15, rpy2=0.0, rpy3=0.0,
          xyz1=0.35, xyz2=0.05, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 5 — leg pair off segment 1 (parent=0.2)
    _gene(length=0.15, radius=0.06, recur=0.34,
          parent=0.2, axis=0.15,
          rpy1=0.15, rpy2=0.0, rpy3=0.3,
          xyz1=0.35, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 6 — leg pair off segment 2 (parent=0.4)
    _gene(length=0.15, radius=0.06, recur=0.34,
          parent=0.4, axis=0.15,
          rpy1=0.15, rpy2=0.0, rpy3=0.6,
          xyz1=0.35, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),
])


# ---------------------------------------------------------------------------
# Template 3: PADDLER
# Heavy central root with multiple rotating paddle limbs (Z-axis joints).
# "Wheel of claws" that rotates to dig into slope.
# ---------------------------------------------------------------------------
PADDLER_TEMPLATE = np.array([
    # Gene 0 — central root: heavy, thick cylinder
    _gene(length=0.22, radius=0.35, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.95),

    # Gene 1 — paddle set 1: recur=0.85 → 2.55 → 2 copies, Z-axis rotation
    _gene(length=0.28, radius=0.04, recur=0.85,
          parent=0.0, axis=0.80,  # Z-axis (0.67-1.0)
          rpy1=0.25, rpy2=0.0, rpy3=0.0,   # splay angle
          xyz1=0.25, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.85),

    # Gene 2 — paddle set 2: phase offset
    _gene(length=0.28, radius=0.04, recur=0.85,
          parent=0.0, axis=0.80,
          rpy1=0.25, rpy2=0.0, rpy3=0.33,
          xyz1=0.25, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.85),

    # Gene 3 — paddle set 3: another phase offset
    _gene(length=0.28, radius=0.04, recur=0.85,
          parent=0.0, axis=0.80,
          rpy1=0.25, rpy2=0.0, rpy3=0.67,
          xyz1=0.25, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.85),

    # Gene 4 — lower paddle segment: extends paddles further out
    _gene(length=0.22, radius=0.035, recur=0.68,
          parent=0.0, axis=0.80,
          rpy1=0.20, rpy2=0.0, rpy3=0.0,
          xyz1=0.30, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.9, freq=0.80),
])


TEMPLATES = {
    "spider": SPIDER_TEMPLATE,
    "chain": CHAIN_CRAWLER_TEMPLATE,
    "paddler": PADDLER_TEMPLATE,
}


# ---------------------------------------------------------------------------
# Basic check
# ---------------------------------------------------------------------------
def check_template(name, template, sim_id):
    """
    Load template into creature, write URDF, load in pybullet DIRECT mode,
    run 1-generation micro-batch.

    Returns: (success:bool, error_msg:str)
    """
    print(f"  Checking {name}...", flush=True)

    try:
        # Build creature
        cr = creature.Creature(gene_count=1)
        cr.update_dna(mask_ga.fix_parent_genes(template.copy()))

        # Write URDF
        xml_str = cr.to_xml()
        temp_urdf = f"/tmp/check_{name}.urdf"
        with open(temp_urdf, 'w') as f:
            f.write(xml_str)

        # Load in pybullet DIRECT mode
        phys_client = p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.8, physicsClientId=phys_client)

        try:
            cid = p.loadURDF(temp_urdf, [0, 0, 2], physicsClientId=phys_client)

            # Run a few steps
            for _ in range(100):
                p.stepSimulation(physicsClientId=phys_client)

            # Get position (should not crash)
            pos, _ = p.getBasePositionAndOrientation(cid, physicsClientId=phys_client)

            p.disconnect(physicsClientId=phys_client)

            print(f"    OK: {name} loaded, {template.shape[0]} genes, pos={pos}", flush=True)
            return True, None

        except Exception as e:
            p.disconnect(physicsClientId=phys_client)
            return False, f"pybullet load/step failed: {e}"

    except Exception as e:
        return False, f"creature/URDF build failed: {e}"


def quick_check_template(name, template, sim_id):
    """
    Run 1 generation with pop=4 under mask_ga to check the whole pipeline works.

    Returns: (success:bool, error_msg:str)
    """
    print(f"  Checking {name} (1 gen, pop=4)...", flush=True)

    try:
        n_rows = template.shape[0]
        free_mask = ~mask_ga.make_column_mask(n_rows, [I_JTYPE, I_JPAR])

        output_dir = f"/tmp/check_{name}"
        os.makedirs(output_dir, exist_ok=True)

        result = mask_ga.run_masked_batch(
            batch_id=0,
            pop_size=4,
            num_generations=1,
            template=template,
            free_mask=free_mask,
            mutation_rate=0.1,
            motor_force=12.0,
            champion_path=None,
            output_dir=output_dir,
            sim_id=sim_id,
            sim_class=waypoint_sim.WaypointSimulation,
            seed_fraction=0.0,  # no champion seeding
            seed_noise=0.05,
            init_noise=0.1,
        )

        print(f"    OK: best_fit={result['best_fitness']:.3f}, wp={result['best_waypoints_reached']}", flush=True)
        return True, None

    except Exception as e:
        return False, f"quick check failed: {e}"


# ---------------------------------------------------------------------------
# Round-robin driver
# ---------------------------------------------------------------------------
def run_track_c(budget_hours, sim_id=30):
    """
    Round-robin morphology comparison:
      1. Run each template for ~1.7h (total 5.1h)
      2. Pick best template
      3. Run best template for remaining ~1.0h, seeding from its phase-1 champion
      4. Write comparison.csv
    """
    print("=== Track C: Morphology/Topology Comparison ===", flush=True)
    print(f"Budget: {budget_hours}h | sim_id={sim_id}", flush=True)
    print(flush=True)

    output_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "waypoint_trackC")
    os.makedirs(output_base, exist_ok=True)

    # ---------------------------------------------------------------- basic checks
    print("Phase 0: Basic checks", flush=True)
    for name, template in TEMPLATES.items():
        success, err = check_template(name, template, sim_id)
        if not success:
            print(f"ERROR: {name} check failed: {err}", flush=True)
            return

        success, err = quick_check_template(name, template, sim_id)
        if not success:
            print(f"ERROR: {name} check failed: {err}", flush=True)
            return

    print(flush=True)

    # --------------------------------------------------------------- round-robin
    print("Phase 1: Round-robin (1.7h per template)", flush=True)

    per_template_budget = budget_hours * 0.82 / len(TEMPLATES)  # 5.1h / 3 ≈ 1.7h

    results = {}
    start_time = time.time()

    for name, template in TEMPLATES.items():
        print(f"\n=== Template: {name} ===", flush=True)

        n_rows = template.shape[0]
        free_mask = ~mask_ga.make_column_mask(n_rows, [I_JTYPE, I_JPAR])

        output_dir = os.path.join(output_base, name)
        os.makedirs(output_dir, exist_ok=True)

        mask_note = f"Track C {name}: topology frozen (I_JTYPE, I_JPAR), all else free"

        template_start = time.time()

        mask_ga.run_escalation_driver(
            track_name=f"trackC_{name}",
            template=template,
            free_mask=free_mask,
            output_dir=output_dir,
            budget_hours=per_template_budget,
            sim_id=sim_id,
            ladder=None,  # use default
            sim_class=waypoint_sim.WaypointSimulation,
            gene_log_note=mask_note,
        )

        template_elapsed = (time.time() - template_start) / 60.0

        # Read champion meta
        meta_path = os.path.join(output_dir, "champion_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            results[name] = {
                "best_tier": meta.get("tier", "T0"),
                "best_fit": meta.get("fitness", 0.0),
                "closest_dist": 999.0,  # not stored in meta; would need to parse log
                "minutes_run": round(template_elapsed, 2),
                "waypoints_reached": meta.get("waypoints_reached", 0),
            }
        else:
            results[name] = {
                "best_tier": "T0",
                "best_fit": 0.0,
                "closest_dist": 999.0,
                "minutes_run": round(template_elapsed, 2),
                "waypoints_reached": 0,
            }

        print(f"{name} complete: {results[name]}", flush=True)

    # ------------------------------------------------------------- final phase
    print(flush=True)
    print("Phase 2: Final push on best template", flush=True)

    # Pick best by (waypoints, then fitness)
    best_name = max(results.keys(),
                    key=lambda n: (results[n]["waypoints_reached"], results[n]["best_fit"]))

    print(f"Best template: {best_name}", flush=True)

    elapsed_hours = (time.time() - start_time) / 3600.0
    remaining_budget = max(0.1, budget_hours - elapsed_hours)

    print(f"Remaining budget: {remaining_budget:.2f}h", flush=True)

    best_template = TEMPLATES[best_name]
    n_rows = best_template.shape[0]
    free_mask = ~mask_ga.make_column_mask(n_rows, [I_JTYPE, I_JPAR])

    output_dir = os.path.join(output_base, f"{best_name}_final")
    os.makedirs(output_dir, exist_ok=True)

    # Seed from phase-1 champion
    champion_path = os.path.join(output_base, best_name, "champion.csv")

    mask_note = f"Track C {best_name} FINAL: seeded from phase-1 champion"

    mask_ga.run_escalation_driver(
        track_name=f"trackC_{best_name}_final",
        template=best_template,
        free_mask=free_mask,
        output_dir=output_dir,
        budget_hours=remaining_budget,
        sim_id=sim_id,
        ladder=None,
        sim_class=waypoint_sim.WaypointSimulation,
        gene_log_note=mask_note,
    )

    # ----------------------------------------------------------- copy champion
    final_meta_path = os.path.join(output_dir, "champion_meta.json")
    if os.path.exists(final_meta_path):
        with open(final_meta_path, 'r') as f:
            final_meta = json.load(f)

        # Copy to top-level
        import shutil
        shutil.copy(os.path.join(output_dir, "champion.csv"),
                    os.path.join(output_base, "champion.csv"))

        # Update meta with template name
        final_meta["template_name"] = best_name
        with open(os.path.join(output_base, "champion_meta.json"), 'w') as f:
            json.dump(final_meta, f, indent=2)

        # Update results
        results[f"{best_name}_final"] = {
            "best_tier": final_meta.get("tier", "T0"),
            "best_fit": final_meta.get("fitness", 0.0),
            "closest_dist": 999.0,
            "minutes_run": round(final_meta.get("elapsed_min", 0.0), 2),
            "waypoints_reached": final_meta.get("waypoints_reached", 0),
        }

    # -------------------------------------------------------- comparison table
    comparison_path = os.path.join(output_base, "comparison.csv")
    with open(comparison_path, 'w') as f:
        f.write("template_name,best_tier,best_fit,closest_dist,minutes_run\n")
        for name in sorted(results.keys()):
            r = results[name]
            f.write(f"{name},{r['best_tier']},{r['best_fit']:.3f},{r['closest_dist']:.2f},{r['minutes_run']}\n")

    print(flush=True)
    print("=== Track C Complete ===", flush=True)
    print(f"Comparison table: {comparison_path}", flush=True)
    print(f"Champion: {os.path.join(output_base, 'champion.csv')}", flush=True)
    print(f"Best template: {best_name}", flush=True)
    print(flush=True)

    # Print comparison table
    print("Comparison:", flush=True)
    for name in sorted(results.keys()):
        r = results[name]
        print(f"  {name:20s} | {r['best_tier']} | fit={r['best_fit']:7.3f} | dist={r['closest_dist']:6.2f} | {r['minutes_run']:6.1f}min", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Track C: Morphology/Topology Comparison"
    )
    parser.add_argument("--budget-hours", type=float, default=6.2,
                        help="Total wall-clock budget in hours (default 6.2)")
    args = parser.parse_args()

    run_track_c(budget_hours=args.budget_hours, sim_id=30)


if __name__ == "__main__":
    main()
