#!/usr/bin/env python3
"""
Shared constants for the 3-waypoint traverse system.

Import ONLY from this file in both waypoint_sim.py / waypoint_ga.py and
waypoint_viewer.py so training and playback can never drift apart.
"""

# ----------------------------------------------------------------------- spawn
# Creature starts near the base of the mountain on the -X side, facing +X
# toward the peak at origin.  This replaces the old [0,0,10] drop-on-peak spawn.
SPAWN_POS = [-7.5, 0.0, 2.5]      # well clear of mountain footprint (±5); high enough to not clip
SPAWN_ORN_RPY = [0.0, 0.0, 0.0]   # yaw=0 → faces +X toward peak

# -------------------------------------------------------------------- physics
MOTOR_FORCE = 5.0       # N — default; evolve_driver escalates this up the ladder
MOTOR_CADENCE = 24      # physics steps between motor updates (matches simulation.py)
ITERATIONS = 2400       # physics steps per creature evaluation (10 s @ 240 fps)

# If True, scale targetVelocity by each link's control_amp gene, activating the
# gene that motor.get_output() in creature.py intentionally leaves as dead code.
# Leave False for the first run (full-speed = more climbing torque).
FIX_CONTROL_AMP = False

# ----------------------------------------------------------------- waypoints
# Ordered list: WP0 = spawn (auto-reached), WP1 = peak, WP2 = far-side flat.
# Mountain loads at [0,0,-1]; peak is world Z ≈ 4.0, footprint ≈ ±5.
WAYPOINTS = [
    {"name": "spawn",    "pos": [-7.5, 0.0, 2.5], "radius": 2.0},
    {"name": "peak",     "pos": [  0.0, 0.0, 4.0], "radius": 2.0},
    {"name": "far_side", "pos": [  6.0, 0.0, 0.0], "radius": 2.0},
]

# WP1 (peak) requires this minimum Z height so the creature must physically
# climb, not just wander into the XY radius from the floor.
PEAK_MIN_Z = 3.0

# Anti-fly penalty threshold: more than this many consecutive airborne steps
# triggers a 0.5× fitness multiplier.
AIRBORNE_THRESHOLD = 100
