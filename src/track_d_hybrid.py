#!/usr/bin/env python3
"""
Track D: Hybrid Encoding — Frozen Torso + Leg Geometry + Motor Co-evolution

Hypothesis: The most constrained-but-expressive encoding. Torso rows (body, spine,
tail) fully frozen; leg rows (front, back, lower) have TOPOLOGY frozen (JPAR, RECUR,
JTYPE, JAXIS) so the body plan stays a stable quadruped, but GEOMETRY (LEN, RAD,
RPY, XYZ) and MOTOR (WFORM, AMP, FREQ) genes co-adapt together.

This balances Track A (motor-only) and Track B (fully-free legs): legs can reshape
and retune gait simultaneously, but can't mutate into chaos (topology stable).

Template: Hand-designed climber quadruped optimized for ~40° slope traversal.
"""

import argparse
import sys
import numpy as np

import mask_ga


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
# CLIMBER TEMPLATE — optimized for ~40° slope traverse
# ---------------------------------------------------------------------------
# Design rationale (vs QUADRUPED_TEMPLATE):
#
# 1. LONGER LOWER LEGS (0.35 vs 0.22): More reach to find footholds on steep
#    terrain; creature can "stretch" up the slope.
#
# 2. WIDER STANCE (xyz1=0.55 vs 0.45): Lower center of gravity by splaying legs
#    further out; improves stability on incline and prevents side-rolling.
#
# 3. LOWER, HEAVIER BODY (rad=0.35 vs 0.30, mass=0.95 vs 0.9): Keeps COM low
#    and centered; heavier body provides more inertia to resist tipping backward
#    on steep slopes.
#
# 4. REDUCED BACK LEG OFFSET (xyz2=-0.15 vs -0.20): Tighter wheelbase means
#    the creature doesn't "stretch out" as much; on a steep slope, a compact
#    stance is more stable than a long one.
#
# 5. STRONGER LOWER LEG MOTORS (amp=1.0, freq=0.80 vs 1.0/0.70): More power
#    at the ground contact point; higher frequency ankle flex helps "grab"
#    terrain as the creature climbs.
#
# 6. NOSE-DOWN WEIGHT BIAS (forward spine xyz2=0.40 vs 0.35, mass=0.6 vs 0.5):
#    Shifts COM slightly forward so the creature naturally leans into the climb
#    rather than flipping backward.
#
# 7. TAIL GEOMETRY: No major change; remains a rear stabilizer.
#
# Topology (6 rows) unchanged: body, front legs, back legs, lower legs, spine, tail.
# ---------------------------------------------------------------------------

CLIMBER_TEMPLATE = np.array([
    # Gene 0 — body (root): wider, heavier for low COM stability
    _gene(length=0.30, radius=0.35, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.95),

    # Gene 1 — front upper legs: wider stance (xyz1=0.55), slightly forward (xyz2=0.18)
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.0,
          xyz1=0.55, xyz2=0.18, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 2 — back upper legs: tighter wheelbase (xyz2=-0.15), same wide stance
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.5,
          xyz1=0.55, xyz2=-0.15, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 3 — lower leg / foot: LONGER (0.35 vs 0.22) for more reach,
    #   STRONGER motors (freq=0.80 vs 0.70) for better grip
    _gene(length=0.35, radius=0.05, recur=0.0,
          parent=0.0, axis=0.4,
          rpy1=0.08, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.30,
          waveform=0.9, amp=1.0, freq=0.80),

    # Gene 4 — forward spine: nose-down weight bias (xyz2=0.40, mass=0.6)
    _gene(length=0.20, radius=0.15, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.40, xyz3=0.0,
          waveform=0.9, amp=0.3, freq=0.3,
          mass=0.6),

    # Gene 5 — tail: rear stabilizer (unchanged)
    _gene(length=0.18, radius=0.10, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=-0.35, xyz3=0.0,
          waveform=0.9, amp=0.2, freq=0.3),
])


# ---------------------------------------------------------------------------
# Mask specification
# ---------------------------------------------------------------------------
# Rows 0, 4, 5 (body, spine, tail): FULLY FROZEN (all 17 columns)
# Rows 1, 2, 3 (front legs, back legs, lower legs): FREE in columns:
#   - I_LEN (1), I_RAD (2): leg geometry
#   - I_RPY1-3 (8,9,10), I_XYZ1-3 (11,12,13): leg placement/orientation
#   - I_WFORM (14), I_AMP (15), I_FREQ (16): motor parameters
#
# Frozen columns EVERYWHERE (including leg rows):
#   - I_SHAPE (0): shape fixed (cylinders)
#   - I_RECUR (3): leg count fixed (no adding/removing recurrence copies)
#   - I_MASS (4): mass distribution fixed
#   - I_JTYPE (5): joint type fixed (revolute)
#   - I_JPAR (6): parent indices fixed (TOPOLOGY FROZEN)
#   - I_JAXIS (7): joint axes fixed
#
# This is the key insight of Track D: leg rows CAN'T change their topology
# (which leg attaches where, how many copies), but CAN change shape, size,
# placement, and gait timing all together. The quadruped body plan is locked in.

FREE_COLS_FOR_LEGS = [1, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16]
FREE_MASK = mask_ga.make_row_mask(6, [1, 2, 3], free_cols_for_free_rows=FREE_COLS_FOR_LEGS)


def main():
    parser = argparse.ArgumentParser(
        description="Track D: Hybrid encoding (frozen torso + leg geometry + motor)"
    )
    parser.add_argument("--budget-hours", type=float, default=6.3,
                        help="Wall-clock budget in hours (default 6.3)")
    args = parser.parse_args()

    # Check: template shape
    assert CLIMBER_TEMPLATE.shape == (6, 17), \
        f"Template shape {CLIMBER_TEMPLATE.shape} != (6,17)"

    # Check: mask shape matches template
    assert FREE_MASK.shape == CLIMBER_TEMPLATE.shape, \
        f"Mask shape {FREE_MASK.shape} != template {CLIMBER_TEMPLATE.shape}"

    # Check: rows 0,4,5 fully frozen
    for row in [0, 4, 5]:
        assert np.all(~FREE_MASK[row, :]), \
            f"Row {row} (torso) should be fully frozen but has free genes"

    # Check: rows 1,2,3 have exactly the expected free columns
    for row in [1, 2, 3]:
        free_cols_actual = np.where(FREE_MASK[row, :])[0]
        assert np.array_equal(free_cols_actual, FREE_COLS_FOR_LEGS), \
            f"Row {row} (leg) free columns mismatch: {free_cols_actual} != {FREE_COLS_FOR_LEGS}"

    print("=== Track D: Hybrid Encoding (Frozen Torso + Leg Geometry + Motor) ===", flush=True)
    print(f"Template: CLIMBER (6 rows, hand-designed for ~40° slope)", flush=True)
    print(f"Mask: Rows 0,4,5 frozen; Rows 1,2,3 free in cols {FREE_COLS_FOR_LEGS}", flush=True)
    print(f"Simulation: AmpWiredSimulation (I_AMP gene active)", flush=True)
    print(f"Budget: {args.budget_hours} hours", flush=True)
    print(f"Output: results/waypoint_trackD/", flush=True)
    print(flush=True)

    # Run escalation driver
    mask_ga.run_escalation_driver(
        track_name="trackD_hybrid",
        template=CLIMBER_TEMPLATE,
        free_mask=FREE_MASK,
        output_dir="results/waypoint_trackD",
        budget_hours=args.budget_hours,
        sim_id=40,  # unique ID for this track
        sim_class=mask_ga.AmpWiredSimulation,  # activate amp gene
        gene_log_note=(
            "Rows 0,4,5 (body/spine/tail) frozen; "
            "Rows 1,2,3 (legs) topology frozen (JPAR/RECUR/JTYPE/JAXIS), "
            "geometry+motor free (LEN/RAD/RPY/XYZ/WFORM/AMP/FREQ)"
        ),
    )


if __name__ == "__main__":
    main()
