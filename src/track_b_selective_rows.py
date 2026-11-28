#!/usr/bin/env python3
"""
Track B: Selective Row Evolution — Frozen Torso, Free Leg Rows

HYPOTHESIS:
Freezing the torso rows (stable chassis) while leg rows evolve with FULL gene
freedom (shape/length/radius/joint/motor — all 17 columns) lets evolution find
leg geometries better than any hand guess without destabilising the body plan.

MASK:
- Template: legged_ga.QUADRUPED_TEMPLATE (6 rows)
- Frozen rows: 0 (body), 4 (spine), 5 (tail)
- Free rows: 1 (front legs), 2 (back legs), 3 (lower legs) — ALL 17 columns
- Note: I_RECUR (col 3) is free on leg rows, so leg COUNT can evolve

SIM CLASS:
- Plain waypoint_sim.WaypointSimulation (default)
- I_AMP stays dead (no motor amp activation)
- This differs from Track A on exactly one dimension: which genes are free

USAGE:
    python3 track_b_selective_rows.py --budget-hours 6.3

    # Launch detached:
    cd "/path/to/src" && mkdir -p results/waypoint_trackB && \
    nohup /opt/anaconda3/bin/python3 track_b_selective_rows.py --budget-hours 6.3 \
    > results/waypoint_trackB/run.log 2>&1 & echo $! > results/waypoint_trackB/run.pid

    # Verify champion:
    python3 verify_champion.py results/waypoint_trackB/champion.csv --sim-class plain
"""

import argparse

import mask_ga
import legged_ga


def main():
    parser = argparse.ArgumentParser(
        description="Track B: Frozen torso, free leg rows (all 17 cols)"
    )
    parser.add_argument(
        "--budget-hours",
        type=float,
        default=6.3,
        help="Wall-clock budget in hours (default 6.3)"
    )
    args = parser.parse_args()

    # Template: 6-row quadruped
    template = legged_ga.QUADRUPED_TEMPLATE

    # Mask: rows 1, 2, 3 (legs) fully free; rows 0, 4, 5 (torso) fully frozen
    free_mask = mask_ga.make_row_mask(6, [1, 2, 3])

    # Track metadata
    track_name = "trackB_selective_rows"
    gene_log_note = (
        "Row mask: rows 0,4,5 (body/spine/tail) FROZEN; "
        "rows 1,2,3 (front/back/lower legs) FREE (all 17 cols including I_RECUR)"
    )

    print("=" * 70, flush=True)
    print("Track B: Selective Row Evolution", flush=True)
    print("=" * 70, flush=True)
    print(f"Template: {template.shape[0]} rows (QUADRUPED_TEMPLATE)", flush=True)
    print(f"Frozen rows: 0 (body), 4 (spine), 5 (tail)", flush=True)
    print(f"Free rows:   1 (front legs), 2 (back legs), 3 (lower legs)", flush=True)
    print(f"Sim class: WaypointSimulation (default, no amp activation)", flush=True)
    print(f"Budget: {args.budget_hours}h", flush=True)
    print(f"Output: results/waypoint_trackB/", flush=True)
    print("=" * 70, flush=True)
    print(flush=True)

    # Run escalation driver
    mask_ga.run_escalation_driver(
        track_name=track_name,
        template=template,
        free_mask=free_mask,
        output_dir="results/waypoint_trackB",
        budget_hours=args.budget_hours,
        sim_id=20,
        ladder=None,  # use default (force 12->16->20)
        sim_class=None,  # plain WaypointSimulation
        gene_log_note=gene_log_note,
    )

    print("=" * 70, flush=True)
    print("Track B: Complete", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
