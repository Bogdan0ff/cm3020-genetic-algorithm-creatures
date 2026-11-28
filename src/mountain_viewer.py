#!/usr/bin/env python3
"""
Mountain Viewer — visualise an evolved creature on the mountain.

Usage:
    python3 mountain_viewer.py results_sensory/elite_gen_0019.csv
    python3 mountain_viewer.py results/run1/elite_gen_0009.csv --landscape steep
"""

import os
import sys
import math
import random
import argparse
import time

import pybullet as p
import pybullet_data
import numpy as np

import genome
import creature


LANDSCAPE_URDFS = {
    "default": "gaussian_pyramid.urdf",
    "steep":   "mountain_steep.urdf",
    "gradual": "mountain_gradual.urdf",
    "rough":   "mountain_rough.urdf",
}


def make_arena(arena_size=20, wall_height=1):
    t = 0.5
    # Yellow floor
    fs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena_size/2, arena_size/2, t])
    fv = p.createVisualShape(p.GEOM_BOX, halfExtents=[arena_size/2, arena_size/2, t], rgbaColor=[1, 1, 0, 1])
    p.createMultiBody(0, fs, fv, [0, 0, -t])
    # Walls
    for pos in ([0, arena_size/2, wall_height/2], [0, -arena_size/2, wall_height/2]):
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena_size/2, t/2, wall_height/2])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[arena_size/2, t/2, wall_height/2], rgbaColor=[0.7, 0.7, 0.7, 1])
        p.createMultiBody(0, cs, cv, pos)
    for pos in ([arena_size/2, 0, wall_height/2], [-arena_size/2, 0, wall_height/2]):
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[t/2, arena_size/2, wall_height/2])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[t/2, arena_size/2, wall_height/2], rgbaColor=[0.7, 0.7, 0.7, 1])
        p.createMultiBody(0, cs, cv, pos)


def make_mountain_rocks(num_rocks=200, arena_size=10, mountain_height=5):
    """Visual-only rocks to show the mountain shape (same as cw-envt.py)."""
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
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[size, size, size], rgbaColor=[0.3, 0.3, 0.3, 1])
        p.createMultiBody(0, cs, cv, [x, y, z], orn)


def main():
    parser = argparse.ArgumentParser(description="Visualise evolved creature on mountain")
    parser.add_argument("csv_file", help="Path to elite creature CSV")
    parser.add_argument("--landscape", choices=list(LANDSCAPE_URDFS), default="default",
                        help="Which mountain terrain to use (default: default)")
    parser.add_argument("--duration", type=int, default=60,
                        help="How many seconds to run (default: 60, 0=infinite)")
    args = parser.parse_args()

    assert os.path.exists(args.csv_file), f"CSV not found: {args.csv_file}"

    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.setGravity(0, 0, -10)

    # Build arena
    make_arena(arena_size=20)

    # Load mountain URDF
    shapes_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shapes")
    p.setAdditionalSearchPath(shapes_path)
    urdf_name = LANDSCAPE_URDFS[args.landscape]
    p.loadURDF(urdf_name, [0, 0, -1], p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=1)

    # Add visual rocks on top so the mountain shape is clear
    make_mountain_rocks(num_rocks=300, arena_size=10, mountain_height=5)

    # Load creature from CSV
    dna = genome.Genome.from_csv(args.csv_file)
    cr = creature.Creature(gene_count=1)
    cr.update_dna(dna)

    with open("viewer_temp.urdf", "w") as f:
        f.write(cr.to_xml())

    rob = p.loadURDF("viewer_temp.urdf")

    # Spawn at mountain base facing inward (toward peak at origin).
    # Yaw = pi rotates creature to face -X, i.e. toward centre.
    spawn_pos = [4.0, 0.0, 2.0]
    spawn_orn = p.getQuaternionFromEuler([0, 0, math.pi])
    p.resetBasePositionAndOrientation(rob, spawn_pos, spawn_orn)

    # Camera angled to see mountain and creature together
    p.resetDebugVisualizerCamera(
        cameraDistance=14,
        cameraYaw=30,
        cameraPitch=-25,
        cameraTargetPosition=[0, 0, 2]
    )

    print(f"Viewing: {args.csv_file}")
    print(f"Landscape: {args.landscape}  |  spawn: {spawn_pos}")
    print("Controls: mouse drag=rotate  scroll=zoom  close window=quit")
    print()

    step = 0
    respawn_count = 0
    start = time.time()

    while True:
        p.stepSimulation()
        step += 1

        if step % 24 == 0:
            motors = cr.get_motors()
            num_joints = p.getNumJoints(rob)
            for jid in range(min(len(motors), num_joints)):
                p.setJointMotorControl2(
                    rob, jid,
                    controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=motors[jid].get_output()
                )

            pos, orn = p.getBasePositionAndOrientation(rob)
            dist_from_centre = math.sqrt(pos[0]**2 + pos[1]**2)
            print(f"  t={time.time()-start:5.1f}s  "
                  f"height={pos[2]:.3f}  "
                  f"dist_from_peak={dist_from_centre:.2f}  "
                  f"respawns={respawn_count}",
                  end="\r")

            # Respawn if creature escapes the mountain area (hits walls)
            if dist_from_centre > 8.0 or pos[2] < -1.0:
                respawn_count += 1
                cr.update_dna(cr.dna)  # reset motor phases
                p.resetBasePositionAndOrientation(rob, spawn_pos, spawn_orn)
                print(f"\n  Respawned (escaped arena) — attempt {respawn_count}")

        time.sleep(1.0 / 240)

        if args.duration > 0 and (time.time() - start) > args.duration:
            break


if __name__ == "__main__":
    main()
