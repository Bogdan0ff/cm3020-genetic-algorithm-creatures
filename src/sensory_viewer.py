#!/usr/bin/env python3
"""
Sensory Viewer — visualise an evolved SensoryCreature on the mountain.

SensoryCreature's DNA has an extra trailing row (sensor weights) that a plain
mountain_viewer.py load would misinterpret as a body-link gene. This viewer
loads the CSV into a SensoryCreature and calls update_sensors() every motor
update, exactly as SensorySimulation does during training.

Usage:
    python3 sensory_viewer.py results_sensory/elite_gen_0019.csv
"""

import os
import sys
import math
import random
import argparse
import time

import pybullet as p
import numpy as np

import genome
import sensory_ga


def make_arena(arena_size=20, wall_height=1):
    t = 0.5
    fs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena_size/2, arena_size/2, t])
    fv = p.createVisualShape(p.GEOM_BOX, halfExtents=[arena_size/2, arena_size/2, t], rgbaColor=[1, 1, 0, 1])
    p.createMultiBody(0, fs, fv, [0, 0, -t])
    for pos in ([0, arena_size/2, wall_height/2], [0, -arena_size/2, wall_height/2]):
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena_size/2, t/2, wall_height/2])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[arena_size/2, t/2, wall_height/2], rgbaColor=[0.7, 0.7, 0.7, 1])
        p.createMultiBody(0, cs, cv, pos)
    for pos in ([arena_size/2, 0, wall_height/2], [-arena_size/2, 0, wall_height/2]):
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[t/2, arena_size/2, wall_height/2])
        cv = p.createVisualShape(p.GEOM_BOX, halfExtents=[t/2, arena_size/2, wall_height/2], rgbaColor=[0.7, 0.7, 0.7, 1])
        p.createMultiBody(0, cs, cv, pos)


def make_mountain_rocks(num_rocks=300, arena_size=10, mountain_height=5):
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
    parser = argparse.ArgumentParser(description="Visualise an evolved SensoryCreature on the mountain")
    parser.add_argument("csv_file", help="Path to sensory elite CSV (e.g. results_sensory/elite_gen_0019.csv)")
    parser.add_argument("--duration", type=int, default=60, help="Seconds to run (0=infinite, default 60)")
    args = parser.parse_args()

    assert os.path.exists(args.csv_file), f"CSV not found: {args.csv_file}"

    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.setGravity(0, 0, -10)

    make_arena(arena_size=20)
    shapes_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shapes")
    p.setAdditionalSearchPath(shapes_path)
    p.loadURDF("gaussian_pyramid.urdf", [0, 0, -1], p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=1)
    make_mountain_rocks(num_rocks=300, arena_size=10, mountain_height=5)

    dna = genome.Genome.from_csv(args.csv_file)
    cr = sensory_ga.SensoryCreature(gene_count=1)
    cr.update_dna(dna)

    with open("viewer_sensory_temp.urdf", "w") as f:
        f.write(cr.to_xml())
    rob = p.loadURDF("viewer_sensory_temp.urdf")

    spawn_pos = [4.0, 0.0, 2.0]
    spawn_orn = p.getQuaternionFromEuler([0, 0, math.pi])
    p.resetBasePositionAndOrientation(rob, spawn_pos, spawn_orn)

    p.resetDebugVisualizerCamera(
        cameraDistance=14, cameraYaw=30, cameraPitch=-25, cameraTargetPosition=[0, 0, 2]
    )

    print(f"Viewing: {args.csv_file}  (SensoryCreature, {sensory_ga.NUM_SENSORS} sensor channels)")
    print("Sensors: heading_x, heading_y, roll, pitch (relative to mountain peak)")
    print("Controls: mouse drag=rotate  scroll=zoom  close window=quit")
    print()

    step = 0
    respawn_count = 0
    start = time.time()

    while True:
        p.stepSimulation()
        step += 1

        if step % 24 == 0:
            pos, orn = p.getBasePositionAndOrientation(rob)
            cr.update_sensors(pos, orn, peak_z=4.0)

            motors = cr.get_motors()
            num_joints = p.getNumJoints(rob)
            for jid in range(min(len(motors), num_joints)):
                p.setJointMotorControl2(
                    rob, jid, controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=motors[jid].get_output(),
                )

            dist_from_centre = math.sqrt(pos[0]**2 + pos[1]**2)
            print(f"  t={time.time()-start:5.1f}s  height={pos[2]:.3f}  "
                  f"dist_from_peak={dist_from_centre:.2f}  respawns={respawn_count}", end="\r")

            if dist_from_centre > 8.0 or pos[2] < -1.0:
                respawn_count += 1
                cr.update_dna(cr.dna)
                p.resetBasePositionAndOrientation(rob, spawn_pos, spawn_orn)
                print(f"\n  Respawned (escaped arena) — attempt {respawn_count}")

        time.sleep(1.0 / 240)
        if args.duration > 0 and (time.time() - start) > args.duration:
            break


if __name__ == "__main__":
    main()
