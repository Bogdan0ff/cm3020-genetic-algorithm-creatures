#!/usr/bin/env python3
"""
Champion Verification Tool

Re-runs a champion genome headless with instrumentation to detect cheating.

Usage:
    python3 verify_champion.py <champion.csv> [--force N] [--meta path] [--sim-class amp|plain]

Outputs an honesty report:
  - Waypoints reached, steps, fitness
  - Max height, max consecutive airborne steps
  - Overall contact ratio
  - Per-waypoint: contact ratio in 120 steps before detection, XY travel, Z at detection
  - VERDICT: GENUINE or SUSPICIOUS with reasons

Heuristic criteria for SUSPICIOUS:
  - Airborne penalty fired (max_consecutive_airborne > 100)
  - Any reached-waypoint 120-step window has contact ratio < 0.5
  - Pre-detection 120-step XY travel > 2.5 units (ballistic arrival)
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import pybullet as p

import creature
import genome
import waypoint_config as cfg
import waypoint_sim
import mask_ga


class InstrumentedSimulation(waypoint_sim.WaypointSimulation):
    """
    Subclass that records per-step position and contact data during run_creature.
    """

    def __init__(self, sim_id=0, motor_force=None, use_amp=False):
        super().__init__(sim_id=sim_id, motor_force=motor_force)
        self.use_amp = use_amp
        self.step_log = []  # list of dicts: {step, pos, on_ground}

    def update_motors(self, cid, cr):
        """Override to optionally apply control_amp scaling."""
        if self.use_amp:
            # Use AmpWiredSimulation logic
            pid = self.physicsClientId
            motors = cr.get_motors()

            try:
                exp_links = cr.get_expanded_links()
            except Exception:
                exp_links = None

            for jid in range(p.getNumJoints(cid, physicsClientId=pid)):
                if jid >= len(motors):
                    break
                vel = motors[jid].get_output()

                if exp_links is not None:
                    link_idx = jid + 1
                    if link_idx < len(exp_links):
                        try:
                            vel *= exp_links[link_idx].control_amp
                        except AttributeError:
                            pass

                p.setJointMotorControl2(
                    cid, jid,
                    controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=vel,
                    force=self.motor_force,
                    physicsClientId=pid,
                )
        else:
            # Standard update_motors
            super().update_motors(cid, cr)

    def run_creature(self, cr, iterations=None):
        """
        Override to record per-step data.
        """
        if iterations is None:
            iterations = cfg.ITERATIONS

        pid = self.physicsClientId
        p.resetSimulation(physicsClientId=pid)
        p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=pid)
        p.setGravity(0, 0, -10, physicsClientId=pid)

        self._create_arena(20, pid)
        self.terrain_id = self._load_mountain(pid)

        xml_file = 'temp_wp' + str(self.sim_id) + '.urdf'
        try:
            with open(xml_file, 'w') as f:
                f.write(cr.to_xml())
            cid = p.loadURDF(xml_file, physicsClientId=pid)
        except Exception as e:
            self._set_sim_failed(cr)
            return

        spawn_orn = p.getQuaternionFromEuler(cfg.SPAWN_ORN_RPY)
        p.resetBasePositionAndOrientation(
            cid, cfg.SPAWN_POS, spawn_orn, physicsClientId=pid
        )

        # Reset step log
        self.step_log = []

        # Waypoint state
        wp_reached = [True, False, False]
        wp_reach_step = [-1, -1, -1]
        next_wp = 1
        closest_dist_to_next = math.inf

        max_height = float(cfg.SPAWN_POS[2])
        consecutive_airborne = 0
        max_consecutive_airborne = 0

        for step in range(iterations):
            p.stepSimulation(physicsClientId=pid)

            if step % cfg.MOTOR_CADENCE == 0:
                self.update_motors(cid=cid, cr=cr)

            try:
                pos, orn = p.getBasePositionAndOrientation(cid, physicsClientId=pid)
            except Exception:
                break
            cr.update_position(pos)

            if pos[2] > max_height:
                max_height = pos[2]

            # Contact tracking
            contacts = p.getContactPoints(bodyA=cid, physicsClientId=pid)
            on_ground = len(contacts) > 0

            # Record step data
            self.step_log.append({
                'step': step,
                'pos': pos,
                'on_ground': on_ground,
            })

            if on_ground:
                consecutive_airborne = 0
            else:
                consecutive_airborne += 1
                if consecutive_airborne > max_consecutive_airborne:
                    max_consecutive_airborne = consecutive_airborne

            # Waypoint detection
            if next_wp < len(cfg.WAYPOINTS):
                wp = cfg.WAYPOINTS[next_wp]
                wp_pos = wp["pos"]
                xy_dist = math.sqrt(
                    (pos[0] - wp_pos[0]) ** 2 + (pos[1] - wp_pos[1]) ** 2
                )
                if xy_dist < closest_dist_to_next:
                    closest_dist_to_next = xy_dist

                in_radius = xy_dist < wp["radius"]
                height_ok = (next_wp != 1) or (pos[2] >= cfg.PEAK_MIN_Z)

                if in_radius and height_ok and on_ground:
                    wp_reached[next_wp] = True
                    wp_reach_step[next_wp] = step
                    next_wp += 1
                    closest_dist_to_next = math.inf

        if next_wp >= len(cfg.WAYPOINTS):
            closest_dist_to_next = 0.0

        # Attach metrics
        cr.max_height = max_height
        cr.max_consecutive_airborne = max_consecutive_airborne
        cr.wp_reached = wp_reached
        cr.wp_reach_step = wp_reach_step
        cr.closest_dist_to_next = closest_dist_to_next
        cr.num_waypoints_reached = sum(wp_reached[1:])


def analyze_champion(champion_path, force, use_amp=False):
    """
    Load and run champion, return analysis dict.
    """
    # Load genome
    dna = genome.Genome.from_csv(champion_path)
    cr = creature.Creature(gene_count=1)
    cr.update_dna(dna)

    # Run with instrumentation
    sim = InstrumentedSimulation(sim_id=999, motor_force=force, use_amp=use_amp)
    sim.run_creature(cr)

    # Get metrics
    wp_reached = getattr(cr, 'wp_reached', [True, False, False])
    wp_reach_step = getattr(cr, 'wp_reach_step', [-1, -1, -1])
    num_reached = getattr(cr, 'num_waypoints_reached', 0)
    max_height = getattr(cr, 'max_height', 0.0)
    max_consecutive_airborne = getattr(cr, 'max_consecutive_airborne', 0)
    fitness = waypoint_sim.get_waypoint_fitness(cr)

    # Overall contact ratio
    total_steps = len(sim.step_log)
    contact_steps = sum(1 for s in sim.step_log if s['on_ground'])
    overall_contact_ratio = contact_steps / total_steps if total_steps > 0 else 0.0

    # Per-waypoint analysis
    wp_analysis = []
    for i in range(1, len(cfg.WAYPOINTS)):
        if wp_reached[i]:
            reach_step = wp_reach_step[i]
            # 120 steps before detection
            window_start = max(0, reach_step - 120)
            window_end = reach_step

            window_steps = [s for s in sim.step_log if window_start <= s['step'] <= window_end]
            window_contact = sum(1 for s in window_steps if s['on_ground'])
            window_contact_ratio = window_contact / len(window_steps) if window_steps else 0.0

            # XY travel in window
            if window_steps:
                first_pos = window_steps[0]['pos']
                last_pos = window_steps[-1]['pos']
                xy_travel = math.sqrt(
                    (last_pos[0] - first_pos[0]) ** 2 + (last_pos[1] - first_pos[1]) ** 2
                )
                z_at_detection = last_pos[2]
            else:
                xy_travel = 0.0
                z_at_detection = 0.0

            wp_analysis.append({
                'wp_index': i,
                'wp_name': cfg.WAYPOINTS[i]['name'],
                'reach_step': reach_step,
                'contact_ratio': window_contact_ratio,
                'xy_travel': xy_travel,
                'z_at_detection': z_at_detection,
            })

    return {
        'wp_reached': wp_reached,
        'wp_reach_step': wp_reach_step,
        'num_reached': num_reached,
        'fitness': fitness,
        'max_height': max_height,
        'max_consecutive_airborne': max_consecutive_airborne,
        'overall_contact_ratio': overall_contact_ratio,
        'wp_analysis': wp_analysis,
    }


def print_report(analysis):
    """Print human-readable honesty report."""
    print("=" * 70)
    print("CHAMPION VERIFICATION REPORT")
    print("=" * 70)
    print()

    print(f"Waypoints Reached: {analysis['num_reached']}/2")
    for i in range(1, len(cfg.WAYPOINTS)):
        wp_name = cfg.WAYPOINTS[i]['name']
        if analysis['wp_reached'][i]:
            step = analysis['wp_reach_step'][i]
            print(f"  WP{i} ({wp_name}): step {step}")
        else:
            print(f"  WP{i} ({wp_name}): NOT reached")
    print()

    print(f"Fitness: {analysis['fitness']:.3f}")
    print(f"Max Height: {analysis['max_height']:.2f}")
    print(f"Max Consecutive Airborne: {analysis['max_consecutive_airborne']}")
    print(f"Overall Contact Ratio: {analysis['overall_contact_ratio']:.3f}")
    print()

    # Airborne penalty check
    penalty_fired = analysis['max_consecutive_airborne'] > cfg.AIRBORNE_THRESHOLD
    if penalty_fired:
        print(f"AIRBORNE PENALTY: FIRED (>{cfg.AIRBORNE_THRESHOLD} consecutive steps)")
    else:
        print(f"AIRBORNE PENALTY: not fired")
    print()

    # Per-waypoint analysis
    if analysis['wp_analysis']:
        print("Per-Waypoint Analysis (120-step window before detection):")
        print("-" * 70)
        for wp in analysis['wp_analysis']:
            print(f"  {wp['wp_name']} (WP{wp['wp_index']}):")
            print(f"    Reach step: {wp['reach_step']}")
            print(f"    Contact ratio: {wp['contact_ratio']:.3f}")
            print(f"    XY travel: {wp['xy_travel']:.2f} units")
            print(f"    Z at detection: {wp['z_at_detection']:.2f}")
            print()

    # Verdict
    print("=" * 70)
    print("VERDICT:")
    print("=" * 70)

    suspicious = False
    reasons = []

    if penalty_fired:
        suspicious = True
        reasons.append("airborne penalty fired")

    for wp in analysis['wp_analysis']:
        if wp['contact_ratio'] < 0.5:
            suspicious = True
            reasons.append(f"{wp['wp_name']} contact ratio < 0.5 ({wp['contact_ratio']:.3f})")
        if wp['xy_travel'] > 2.5:
            suspicious = True
            reasons.append(f"{wp['wp_name']} XY travel > 2.5 ({wp['xy_travel']:.2f})")

    if suspicious:
        print("SUSPICIOUS")
        print()
        print("Reasons:")
        for r in reasons:
            print(f"  - {r}")
    else:
        print("GENUINE")
        print()
        print("All checks passed. Creature appears to have legitimately climbed/walked.")

    print()
    print("Note: Verdict is based on heuristics and may have false positives/negatives.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Verify champion genome honesty"
    )
    parser.add_argument("champion_csv", help="Path to champion.csv")
    parser.add_argument("--force", type=float, default=None,
                       help="Motor force (default: read from sibling _meta.json)")
    parser.add_argument("--meta", type=str, default=None,
                       help="Path to champion_meta.json (default: derive from champion_csv)")
    parser.add_argument("--sim-class", choices=['amp', 'plain'], default='plain',
                       help="Simulation class: amp=AmpWiredSimulation, plain=WaypointSimulation")
    args = parser.parse_args()

    if not os.path.exists(args.champion_csv):
        print(f"Error: {args.champion_csv} not found", file=sys.stderr)
        sys.exit(1)

    # Determine force
    force = args.force
    if force is None:
        # Try to read from meta
        meta_path = args.meta
        if meta_path is None:
            # Derive: champion.csv -> champion_meta.json
            base = os.path.splitext(args.champion_csv)[0]
            meta_path = base + "_meta.json"

        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                force = meta.get('force')
            except Exception as e:
                print(f"Warning: Could not read force from {meta_path}: {e}", file=sys.stderr)

        if force is None:
            print("Error: --force not specified and could not read from meta", file=sys.stderr)
            sys.exit(1)

    use_amp = (args.sim_class == 'amp')

    print(f"Verifying: {args.champion_csv}")
    print(f"Force: {force}N")
    print(f"Sim class: {'AmpWiredSimulation' if use_amp else 'WaypointSimulation'}")
    print()

    analysis = analyze_champion(args.champion_csv, force, use_amp=use_amp)
    print_report(analysis)


if __name__ == "__main__":
    main()
