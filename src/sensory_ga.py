#!/usr/bin/env python3
"""
Sensory Motor Control GA

Extends the mountain climbing GA with proprioceptive sensing. Each creature
receives four sensor signals derived from its orientation and heading relative
to the mountain peak. Motor amplitudes are modulated by these signals via
evolvable sensor-weight genes, allowing evolution to discover orientation-aware
locomotion strategies.

Sensor channels (normalised to [-1, 1]):
  0 - heading_x: signed X-component of unit vector from creature to peak
  1 - heading_y: signed Y-component of unit vector from creature to peak
  2 - roll:      creature roll angle / pi
  3 - pitch:     creature pitch angle / pi

Motor modulation formula:
  output = base_output * (1 + sum(sensor_weight[i] * sensor_value[i]))
  clamped to [-2, 2] to prevent runaway values.

Genome extension:
  Original DNA rows 0..N-1 encode N body links (17 genes each, unchanged).
  One extra row (NUM_SENSOR_WEIGHTS values) is appended and holds the sensor
  weights. Existing code that reads only the first N rows is unaffected.

Usage:
    python sensory_ga.py [--pop_size N] [--generations N] [--output_dir PATH]
"""

import argparse
import os
import copy
import random

import numpy as np
import pybullet as p

import genome
import creature
import population
import mountain_ga

# Number of sensor channels — must match SensoryCreature.update_sensors()
NUM_SENSORS = 4
# Mountain peak is at XY origin; Z determined at runtime
PEAK_XY = (0.0, 0.0)


class SensoryMotor(creature.Motor):
    """Motor that scales its base output by a weighted sum of sensor readings."""

    def __init__(self, control_waveform, control_amp, control_freq, sensor_weights):
        super().__init__(control_waveform, control_amp, control_freq)
        # sensor_weights: array of NUM_SENSORS floats in [-1, 1]
        self.sensor_weights = np.array(sensor_weights, dtype=float)
        self.sensor_values = np.zeros(NUM_SENSORS)

    def set_sensor_values(self, sensor_values):
        self.sensor_values = np.array(sensor_values, dtype=float)

    def get_output(self):
        base = super().get_output()
        modulation = float(np.dot(self.sensor_weights, self.sensor_values))
        output = base * (1.0 + modulation)
        # Clamp to avoid physics instability
        return float(np.clip(output, -2.0, 2.0))


class SensoryCreature(creature.Creature):
    """
    Creature subclass whose motors respond to environmental sensors.

    The last row of self.dna holds NUM_SENSORS sensor-weight values (scaled
    from [0,1] to [-1,1]). All earlier rows are standard link genes.
    """

    def __init__(self, gene_count):
        super().__init__(gene_count)
        # Append a sensor-weight gene row padded to match DNA row width (17 genes)
        dna_arr = np.array(self.dna)
        gene_len = dna_arr.shape[1]
        sensor_gene = np.random.rand(gene_len)
        self.dna = np.append(dna_arr, [sensor_gene], axis=0)

    def get_flat_links(self):
        """Override: use only body genes (all rows except the last sensor row)."""
        if self.flat_links is None:
            body_dna = self.dna[:-1]
            gdicts = genome.Genome.get_genome_dicts(body_dna, self.spec)
            self.flat_links = genome.Genome.genome_to_links(gdicts)
        return self.flat_links

    def _get_sensor_weights(self):
        """Extract first NUM_SENSORS values from last DNA row, scaled to [-1, 1]."""
        raw = np.array(self.dna[-1])[:NUM_SENSORS]
        return raw * 2.0 - 1.0  # map [0,1] -> [-1,1]

    def get_motors(self):
        """Override: return SensoryMotor instances sharing the evolved weights."""
        self.get_expanded_links()
        if self.motors is None:
            weights = self._get_sensor_weights()
            motors = []
            for i in range(1, len(self.exp_links)):
                lnk = self.exp_links[i]
                m = SensoryMotor(
                    lnk.control_waveform,
                    lnk.control_amp,
                    lnk.control_freq,
                    weights,
                )
                motors.append(m)
            self.motors = motors
        return self.motors

    def update_sensors(self, pos, orn, peak_z):
        """
        Compute 4 sensor values and push them to all motors.

        Args:
            pos: (x, y, z) base position from PyBullet
            orn: (x, y, z, w) orientation quaternion from PyBullet
            peak_z: Z height of mountain peak (used only for future extensions)
        """
        # Heading vector (XY plane) from creature toward peak
        dx = PEAK_XY[0] - pos[0]
        dy = PEAK_XY[1] - pos[1]
        dist = max(np.sqrt(dx * dx + dy * dy), 1e-6)
        heading_x = dx / dist  # already in [-1, 1]
        heading_y = dy / dist

        # Roll and pitch from orientation quaternion
        euler = p.getEulerFromQuaternion(orn)  # (roll, pitch, yaw)
        roll = float(np.clip(euler[0] / np.pi, -1.0, 1.0))
        pitch = float(np.clip(euler[1] / np.pi, -1.0, 1.0))

        sensor_values = [heading_x, heading_y, roll, pitch]

        motors = self.get_motors()
        for m in motors:
            if isinstance(m, SensoryMotor):
                m.set_sensor_values(sensor_values)

    def update_dna(self, dna):
        """Override to ensure sensor gene row is always present."""
        dna = np.array(dna)
        if len(dna) == 0:
            dna = np.zeros((1, NUM_SENSORS))
        # Guarantee a sensor row exists (last row)
        self.dna = dna
        self.flat_links = None
        self.exp_links = None
        self.motors = None
        self.start_position = None
        self.last_position = None


class SensorySimulation(mountain_ga.MountainSimulation):
    """
    MountainSimulation that calls update_sensors() on SensoryCreature each step.
    The mountain peak Z is estimated from the terrain URDF name (gaussian_pyramid
    peak height ≈ 5 units above the spawn base at z=-1, so peak_z ≈ 4).
    """

    PEAK_Z = 4.0  # approximate peak height above arena floor

    def run_creature(self, cr, iterations=2400):
        pid = self.physicsClientId
        p.resetSimulation(physicsClientId=pid)
        p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=pid)
        p.setGravity(0, 0, -10, physicsClientId=pid)

        self._create_arena(20, pid)
        self.terrain_id = self._load_mountain(pid)

        xml_file = 'temp' + str(self.sim_id) + '.urdf'
        xml_str = cr.to_xml()
        with open(xml_file, 'w') as f:
            f.write(xml_str)

        cid = p.loadURDF(xml_file, physicsClientId=pid)
        p.resetBasePositionAndOrientation(cid, [0, 0, 10], [0, 0, 0, 1], physicsClientId=pid)

        max_height = 0
        consecutive_airborne = 0
        max_consecutive_airborne = 0

        for step in range(iterations):
            p.stepSimulation(physicsClientId=pid)

            if step % 24 == 0:
                # Update sensors before applying motor outputs
                pos, orn = p.getBasePositionAndOrientation(cid, physicsClientId=pid)
                if isinstance(cr, SensoryCreature):
                    cr.update_sensors(pos, orn, self.PEAK_Z)
                self.update_motors(cid=cid, cr=cr)

            pos, orn = p.getBasePositionAndOrientation(cid, physicsClientId=pid)
            cr.update_position(pos)

            if pos[2] > max_height:
                max_height = pos[2]

            contacts = p.getContactPoints(bodyA=cid, physicsClientId=pid)
            if contacts:
                consecutive_airborne = 0
            else:
                consecutive_airborne += 1
                if consecutive_airborne > max_consecutive_airborne:
                    max_consecutive_airborne = consecutive_airborne

        cr.max_height = max_height
        cr.max_consecutive_airborne = max_consecutive_airborne


def _make_sensory_creature(gene_count):
    """Create a SensoryCreature with gene_count body genes."""
    return SensoryCreature(gene_count)


def _crossover_sensory(p1, p2):
    """
    Crossover two SensoryCreatures. Body genes and sensor gene are
    crossed independently to preserve the sensor row structure.
    """
    # Body genes (all rows except last)
    body1 = p1.dna[:-1]
    body2 = p2.dna[:-1]
    new_body = genome.Genome.crossover(body1, body2)

    # Sensor weights: uniform crossover of last rows
    sw1 = p1.dna[-1]
    sw2 = p2.dna[-1]
    mask = np.random.rand(len(sw1)) < 0.5
    new_sensor = np.where(mask, sw1, sw2)

    return np.append(new_body, [new_sensor], axis=0)


def _mutate_sensory(dna, point_rate=0.1, point_amount=0.25,
                    shrink_rate=0.25, grow_rate=0.1):
    """Apply standard mutations to body rows; point-mutate sensor row."""
    body = dna[:-1]
    sensor = dna[-1].copy()

    body = genome.Genome.point_mutate(body, rate=point_rate, amount=point_amount)
    body = genome.Genome.shrink_mutate(body, rate=shrink_rate)
    body = genome.Genome.grow_mutate(body, rate=grow_rate)

    # Point-mutate sensor weights
    for i in range(len(sensor)):
        if random.random() < point_rate:
            sensor[i] += random.uniform(-point_amount, point_amount)
            sensor[i] = float(np.clip(sensor[i], 0.0, 1.0))

    return np.append(body, [sensor], axis=0)


def run_sensory_ga(pop_size=10, num_generations=10, gene_count=3, output_dir="results_sensory"):
    os.makedirs(output_dir, exist_ok=True)

    # Build initial population of SensoryCreatures
    creatures = [_make_sensory_creature(gene_count) for _ in range(pop_size)]
    sim = SensorySimulation()

    print(f"Sensory GA: pop={pop_size}, gens={num_generations}, gene_count={gene_count}")
    print(f"Sensor channels: heading_x, heading_y, roll, pitch")

    for generation in range(num_generations):
        for cr in creatures:
            sim.run_creature(cr, iterations=2400)

        fits = [mountain_ga.get_mountain_fitness(cr) for cr in creatures]
        print(f"Gen {generation:4d} | Best: {np.max(fits):6.3f} | "
              f"Mean: {np.mean(fits):6.3f} | Std: {np.std(fits):6.3f}")

        fit_map = population.Population.get_fitness_map(fits)

        new_creatures = []
        for _ in range(pop_size):
            idx1 = population.Population.select_parent(fit_map)
            idx2 = population.Population.select_parent(fit_map)
            new_dna = _crossover_sensory(creatures[idx1], creatures[idx2])
            new_dna = _mutate_sensory(new_dna)
            child = SensoryCreature(1)
            child.update_dna(new_dna)
            new_creatures.append(child)

        # Elitism
        best_fit = np.max(fits)
        for cr in creatures:
            if mountain_ga.get_mountain_fitness(cr) == best_fit:
                elite = SensoryCreature(1)
                elite.update_dna(cr.dna)
                new_creatures[0] = elite
                genome.Genome.to_csv(cr.dna, os.path.join(output_dir, f"elite_gen_{generation:04d}.csv"))
                break

        creatures = new_creatures

    print(f"\nSensory GA complete. Results in {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Evolve creatures with sensory motor control")
    parser.add_argument("--pop_size", type=int, default=10)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--gene_count", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default="results_sensory")
    args = parser.parse_args()
    run_sensory_ga(
        pop_size=args.pop_size,
        num_generations=args.generations,
        gene_count=args.gene_count,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
