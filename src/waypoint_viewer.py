#!/usr/bin/env python3
"""
Waypoint Viewer — matched-physics playback with 3 waypoint markers.

CRITICAL: spawn position, motor force, cadence, and amp scaling are all imported
from waypoint_config.py — the same constants used during training.  This is what
was broken in mountain_viewer.py (which hard-coded spawn=[4,0,2] and omitted
force=, causing PyBullet to use its own default).  This viewer faithfully
reproduces what the GA actually evaluated.

Waypoint markers:
  Green  sphere — WP0: spawn (auto-reached)
  Yellow sphere — WP1: peak  (target: get over the mountain)
  Red    sphere — WP2: far side (target: descend to flat ground)

Usage:
    python3 waypoint_viewer.py results/waypoint/champion.csv
    python3 waypoint_viewer.py results/waypoint/champion.csv --duration 120
    python3 waypoint_viewer.py results/waypoint/batch_0042/elite_gen_0024.csv
"""

import argparse
import math
import os
import random
import sys
import time

import pybullet as p
import numpy as np

import creature
import genome
import waypoint_config as cfg


# -------------------------------------------------------------------- helpers

def make_arena(arena_size=20, wall_height=1):
    t = 0.5
    fs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena_size/2, arena_size/2, t])
    fv = p.createVisualShape(p.GEOM_BOX, halfExtents=[arena_size/2, arena_size/2, t],
                              rgbaColor=[1, 1, 0, 1])
    p.createMultiBody(0, fs, fv, [0, 0, -t])
    for pos in ([0, arena_size/2, wall_height/2], [0, -arena_size/2, wall_height/2]):
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena_size/2, t/2, wall_height/2])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[arena_size/2, t/2, wall_height/2],
                                  rgbaColor=[0.7, 0.7, 0.7, 1])
        p.createMultiBody(0, cs, cv, pos)
    for pos in ([arena_size/2, 0, wall_height/2], [-arena_size/2, 0, wall_height/2]):
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[t/2, arena_size/2, wall_height/2])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[t/2, arena_size/2, wall_height/2],
                                  rgbaColor=[0.7, 0.7, 0.7, 1])
        p.createMultiBody(0, cs, cv, pos)


def make_mountain_rocks(num_rocks=300, arena_size=10, mountain_height=5):
    """Visual-only rocks to show the mountain shape (no collision)."""
    def gaussian(x, y, sigma=arena_size / 4):
        return mountain_height * math.exp(-((x**2 + y**2) / (2 * sigma**2)))
    for _ in range(num_rocks):
        x = random.uniform(-arena_size / 2, arena_size / 2)
        y = random.uniform(-arena_size / 2, arena_size / 2)
        z = gaussian(x, y)
        size_factor = 1 - (z / mountain_height)
        size = random.uniform(0.05, 0.2) * size_factor + 0.05
        orn = p.getQuaternionFromEuler([random.uniform(0, 3.14)] * 3)
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[size, size, size])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[size, size, size],
                                  rgbaColor=[0.3, 0.3, 0.3, 1])
        p.createMultiBody(0, cs, cv, [x, y, z], orn)


def add_waypoint_markers():
    """
    Place coloured sphere markers at each waypoint position.
    Returns list of multibody IDs (in case the caller wants to change colour later).
    """
    colours = [
        [0.2, 0.9, 0.2, 0.7],   # WP0 green  — spawn
        [1.0, 0.9, 0.1, 0.7],   # WP1 yellow — peak
        [0.9, 0.2, 0.2, 0.7],   # WP2 red    — far side
    ]
    ids = []
    for i, wp in enumerate(cfg.WAYPOINTS):
        r = 0.45
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=colours[i])
        mid = p.createMultiBody(0, -1, vs, wp["pos"])
        ids.append(mid)
        # Label above the marker
        label_pos = [wp["pos"][0], wp["pos"][1], wp["pos"][2] + 0.9]
        p.addUserDebugText(
            f"WP{i}: {wp['name']}",
            label_pos,
            textColorRGB=colours[i][:3],
            textSize=1.2,
        )
    return ids


# -------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Watch an evolved creature attempt the 3-waypoint traverse"
    )
    parser.add_argument("csv_file",
                        help="Creature genome CSV (e.g. results/waypoint/champion.csv)")
    parser.add_argument("--duration", type=int, default=60,
                        help="Seconds to run (0 = infinite, default: 60)")
    parser.add_argument("--force", type=float, default=None,
                        help="Motor force in N (overrides waypoint_config; "
                             "use the force from driver_log.csv for the batch that saved the champion)")
    args = parser.parse_args()

    # Determine motor force: CLI > metadata file > config default
    motor_force = cfg.MOTOR_FORCE
    meta_path = args.csv_file.replace(".csv", "_meta.json")
    if not meta_path.endswith("_meta.json"):
        meta_path = args.csv_file + "_meta.json"
    if args.force is not None:
        motor_force = args.force
    elif os.path.exists(meta_path):
        import json
        try:
            with open(meta_path) as mf:
                meta = json.load(mf)
            motor_force = float(meta.get("force", cfg.MOTOR_FORCE))
            print(f"[meta] Using force={motor_force}N from {meta_path}")
        except Exception:
            pass

    if not os.path.exists(args.csv_file):
        print(f"Error: CSV not found: {args.csv_file}", file=sys.stderr)
        sys.exit(1)

    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.setGravity(0, 0, -10)

    # Arena + mountain
    make_arena(arena_size=20)
    shapes_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shapes")
    p.setAdditionalSearchPath(shapes_path)
    p.loadURDF("gaussian_pyramid.urdf", [0, 0, -1],
               p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=1)

    make_mountain_rocks(num_rocks=300, arena_size=10, mountain_height=5)
    add_waypoint_markers()

    # Load creature
    dna = genome.Genome.from_csv(args.csv_file)
    cr = creature.Creature(gene_count=1)
    cr.update_dna(dna)
    with open("viewer_wp_temp.urdf", "w") as f:
        f.write(cr.to_xml())
    rob = p.loadURDF("viewer_wp_temp.urdf")

    # --- IDENTICAL spawn to training (imported from waypoint_config) ---
    spawn_orn = p.getQuaternionFromEuler(cfg.SPAWN_ORN_RPY)
    p.resetBasePositionAndOrientation(rob, cfg.SPAWN_POS, spawn_orn)

    # Side-on camera: creature traverses along X, waypoints sit at Y=0.
    # yaw=0 puts the camera off the X-axis (on Y), so spawn/peak/far-side read
    # left-to-right in frame instead of lining up behind the mountain (yaw=270
    # looked straight down the travel axis and hid the far waypoint behind it —
    # verified empirically by rendering candidate angles headlessly).
    # Drag to rotate freely in the GUI.
    p.resetDebugVisualizerCamera(
        cameraDistance=20,
        cameraYaw=0,
        cameraPitch=-12,
        cameraTargetPosition=[0, 0, 1.5],
    )

    print(f"Viewing   : {args.csv_file}")
    print(f"Spawn     : {cfg.SPAWN_POS}  orn={cfg.SPAWN_ORN_RPY}")
    print(f"MotorForce: {motor_force} N  (use --force N to match training force)")
    print(f"Cadence   : every {cfg.MOTOR_CADENCE} steps")
    print()
    print("  Green  = WP0 spawn")
    print("  Yellow = WP1 peak  (must reach z≥{:.1f})".format(cfg.PEAK_MIN_Z))
    print("  Red    = WP2 far side")
    print()
    print("Controls: drag=rotate  scroll=zoom  close window=quit")
    print()

    step = 0
    wp_reached = [True, False, False]
    next_wp = 1
    respawn_count = 0
    start = time.time()

    while True:
        p.stepSimulation()
        step += 1

        if step % cfg.MOTOR_CADENCE == 0:
            motors = cr.get_motors()
            num_joints = p.getNumJoints(rob)

            # Optionally read expanded links for amp scaling
            exp_links = None
            if cfg.FIX_CONTROL_AMP:
                try:
                    exp_links = cr.get_expanded_links()
                except Exception:
                    pass

            for jid in range(min(len(motors), num_joints)):
                vel = motors[jid].get_output()
                if exp_links is not None:
                    link_idx = jid + 1
                    if link_idx < len(exp_links):
                        try:
                            vel *= exp_links[link_idx].control_amp
                        except AttributeError:
                            pass

                p.setJointMotorControl2(
                    rob, jid,
                    controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=vel,
                    force=motor_force,
                )

            pos, orn = p.getBasePositionAndOrientation(rob)

            # Waypoint detection
            if next_wp < len(cfg.WAYPOINTS):
                wp = cfg.WAYPOINTS[next_wp]
                wp_pos = wp["pos"]
                xy_dist = math.sqrt(
                    (pos[0] - wp_pos[0])**2 + (pos[1] - wp_pos[1])**2
                )
                height_ok = (next_wp != 1) or (pos[2] >= cfg.PEAK_MIN_Z)
                if xy_dist < wp["radius"] and height_ok:
                    wp_reached[next_wp] = True
                    next_wp += 1
                    print(f"\n  *** Reached WP{next_wp - 1}: {wp['name']}! ***")

            # HUD
            r_str = (
                f"spawn:{'Y' if wp_reached[0] else 'N'} "
                f"peak:{'Y' if wp_reached[1] else 'N'} "
                f"far:{'Y' if wp_reached[2] else 'N'}"
            )
            if next_wp < len(cfg.WAYPOINTS):
                wp_pos = cfg.WAYPOINTS[next_wp]["pos"]
                d_next = math.sqrt(
                    (pos[0]-wp_pos[0])**2 + (pos[1]-wp_pos[1])**2
                )
                dist_str = f"{d_next:.2f}"
            else:
                dist_str = "0.00"

            print(
                f"  t={time.time()-start:5.1f}s  "
                f"h={pos[2]:.2f}  "
                f"xy=({pos[0]:.1f},{pos[1]:.1f})  "
                f"distNext={dist_str}  "
                f"[{r_str}]  "
                f"respawns={respawn_count}",
                end="\r",
            )

            # Respawn if escaped arena
            xy_from_centre = math.sqrt(pos[0]**2 + pos[1]**2)
            if xy_from_centre > 9.5 or pos[2] < -1.5:
                respawn_count += 1
                cr.update_dna(cr.dna)  # reset motor phases
                p.resetBasePositionAndOrientation(rob, cfg.SPAWN_POS, spawn_orn)
                wp_reached = [True, False, False]
                next_wp = 1
                print(f"\n  Respawned (escaped arena) — attempt {respawn_count}")

        time.sleep(1.0 / 240)

        if args.duration > 0 and (time.time() - start) > args.duration:
            break

    print()
    print(f"Finished. Reached: spawn={'Y' if wp_reached[0] else 'N'} "
          f"peak={'Y' if wp_reached[1] else 'N'} "
          f"far_side={'Y' if wp_reached[2] else 'N'}")


if __name__ == "__main__":
    main()
