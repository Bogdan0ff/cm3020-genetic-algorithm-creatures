#!/usr/bin/env python3
"""
Waypoint Simulation + Fitness for the 3-point traverse task.

WaypointSimulation(MountainSimulation) overrides:
  - run_creature  : spawns at SPAWN_POS (not the old [0,0,10] drop-on-peak),
                    tracks ordered waypoint progress during the run, stores
                    all metrics as attributes on the creature.
  - update_motors : uses self.motor_force (configurable by evolve_driver)
                    instead of the hardcoded 5 in simulation.Simulation.

Module-level helpers:
  get_waypoint_fitness(cr)   -- staged curriculum fitness function
  safe_select_parent(fitmap) -- guarded roulette (handles all-zero edge case)
"""

import math
import os

import numpy as np
import pybullet as p

import creature
import genome
import mountain_ga
import population
import waypoint_config as cfg


class WaypointSimulation(mountain_ga.MountainSimulation):
    """Mountain simulation with waypoint tracking and configurable motor force."""

    def __init__(self, sim_id=0, motor_force=None):
        super().__init__(sim_id)
        self.motor_force = motor_force if motor_force is not None else cfg.MOTOR_FORCE

    # ----------------------------------------------------------------- motors

    def update_motors(self, cid, cr):
        """
        Override: use self.motor_force instead of the hardcoded 5 in
        simulation.Simulation.update_motors.

        If waypoint_config.FIX_CONTROL_AMP is True, also scales each joint's
        targetVelocity by the link's control_amp gene value (activates what
        creature.py's Motor.get_output leaves as dead code).
        """
        pid = self.physicsClientId
        motors = cr.get_motors()

        exp_links = None
        if cfg.FIX_CONTROL_AMP:
            try:
                exp_links = cr.get_expanded_links()
            except Exception:
                exp_links = None

        for jid in range(p.getNumJoints(cid, physicsClientId=pid)):
            if jid >= len(motors):
                break
            vel = motors[jid].get_output()

            if exp_links is not None:
                # exp_links[0] is the root body; joints start at index 1
                link_idx = jid + 1
                if link_idx < len(exp_links):
                    try:
                        vel *= exp_links[link_idx].control_amp
                    except AttributeError:
                        pass  # link object doesn't expose control_amp — skip

            p.setJointMotorControl2(
                cid, jid,
                controlMode=p.VELOCITY_CONTROL,
                targetVelocity=vel,
                force=self.motor_force,
                physicsClientId=pid,
            )

    # ---------------------------------------------------------------- failure

    def _set_sim_failed(self, cr):
        """Assign near-zero fitness attrs when URDF generation or physics fails."""
        cr.max_height = float(cfg.SPAWN_POS[2])
        cr.max_consecutive_airborne = cfg.ITERATIONS
        cr.wp_reached = [True, False, False]
        cr.wp_reach_step = [-1, -1, -1]
        cr.closest_dist_to_next = float('inf')
        cr.num_waypoints_reached = 0

    # ----------------------------------------------------------------- run

    def run_creature(self, cr, iterations=None):
        """
        Run creature from SPAWN_POS, tracking ordered waypoint progress.

        After the run, the following attributes are set on cr:
          cr.max_height               -- highest Z reached
          cr.max_consecutive_airborne -- anti-fly metric
          cr.wp_reached               -- [True, bool, bool] for WP0/1/2
          cr.wp_reach_step            -- step index when each WP was reached (-1 = not reached)
          cr.closest_dist_to_next     -- minimum XY distance ever seen to the
                                         first unreached waypoint (0.0 if all reached)
          cr.num_waypoints_reached    -- sum of wp_reached[1:] (0, 1, or 2)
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
            # Degenerate genome — URDF generation or loading failed; skip creature
            self._set_sim_failed(cr)
            return

        spawn_orn = p.getQuaternionFromEuler(cfg.SPAWN_ORN_RPY)
        p.resetBasePositionAndOrientation(
            cid, cfg.SPAWN_POS, spawn_orn, physicsClientId=pid
        )

        # Waypoint state — WP0 is the spawn, auto-reached
        wp_reached = [True, False, False]
        wp_reach_step = [-1, -1, -1]
        next_wp = 1                      # index of first unreached waypoint
        closest_dist_to_next = math.inf  # min XY dist ever seen to next target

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
                # Physics body became invalid (explosive dynamics or bad URDF)
                break
            cr.update_position(pos)

            if pos[2] > max_height:
                max_height = pos[2]

            # Airborne tracking
            contacts = p.getContactPoints(bodyA=cid, physicsClientId=pid)
            on_ground = len(contacts) > 0
            if on_ground:
                consecutive_airborne = 0
            else:
                consecutive_airborne += 1
                if consecutive_airborne > max_consecutive_airborne:
                    max_consecutive_airborne = consecutive_airborne

            # Waypoint detection (ordered — WP2 only after WP1)
            # Requires ground contact so a flying/bouncing creature cannot
            # score waypoints by passing through the detection zone airborne.
            if next_wp < len(cfg.WAYPOINTS):
                wp = cfg.WAYPOINTS[next_wp]
                wp_pos = wp["pos"]
                xy_dist = math.sqrt(
                    (pos[0] - wp_pos[0]) ** 2 + (pos[1] - wp_pos[1]) ** 2
                )
                if xy_dist < closest_dist_to_next:
                    closest_dist_to_next = xy_dist

                in_radius = xy_dist < wp["radius"]
                # Peak (WP1) additionally requires the creature to be high enough
                height_ok = (next_wp != 1) or (pos[2] >= cfg.PEAK_MIN_Z)

                if in_radius and height_ok and on_ground:
                    wp_reached[next_wp] = True
                    wp_reach_step[next_wp] = step
                    next_wp += 1
                    closest_dist_to_next = math.inf  # reset for new next target

        # If all waypoints reached, distance is zero
        if next_wp >= len(cfg.WAYPOINTS):
            closest_dist_to_next = 0.0

        # Attach metrics to creature
        cr.max_height = max_height
        cr.max_consecutive_airborne = max_consecutive_airborne
        cr.wp_reached = wp_reached
        cr.wp_reach_step = wp_reach_step
        cr.closest_dist_to_next = closest_dist_to_next
        cr.num_waypoints_reached = sum(wp_reached[1:])  # exclude auto WP0


# ----------------------------------------------------------------------- fitness

def get_waypoint_fitness(cr):
    """
    Staged curriculum fitness for the 3-waypoint traverse task.

    Components:
      base   = 100.0 × waypoints_reached   (dominant staircase; enforces ordering)
      prox   = 10.0 / (1 + closest_dist)   (smooth gradient toward next target)
      height = 5.0 × min(max_height,4)/4   (only before peak to prevent fly-cheat)

    Anti-fly penalty: ×0.5 if max_consecutive_airborne > AIRBORNE_THRESHOLD.
    Never returns exactly 0 so Population.select_parent never gets a zero fitmap.
    """
    if not hasattr(cr, 'wp_reached'):
        return 1e-6

    num_reached = getattr(cr, 'num_waypoints_reached', 0)
    base = 100.0 * num_reached

    prox_dist = getattr(cr, 'closest_dist_to_next', math.inf)
    if prox_dist == math.inf:
        prox = 0.0
    elif num_reached >= 2:
        prox = 10.0
    else:
        prox = 10.0 / (1.0 + prox_dist)

    if not getattr(cr, 'wp_reached', [True, False, False])[1]:
        h = getattr(cr, 'max_height', 0.0)
        height = 5.0 * min(h, 4.0) / 4.0
    else:
        height = 5.0

    fitness = base + prox + height

    if getattr(cr, 'max_consecutive_airborne', 0) > cfg.AIRBORNE_THRESHOLD:
        fitness *= 0.5

    return max(fitness, 1e-6)


def safe_select_parent(fit_map):
    """
    Roulette-wheel parent selection guarded against the all-zero fitness case.
    Population.select_parent returns None when the cumulative sum is 0;
    this falls back to index 0 rather than crashing.
    """
    idx = population.Population.select_parent(fit_map)
    return idx if idx is not None else 0
