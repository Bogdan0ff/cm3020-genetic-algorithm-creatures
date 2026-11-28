#!/usr/bin/env python3
"""
Mountain Climbing Genetic Algorithm

Evolves creatures to climb a mountain terrain using PyBullet physics simulation.
Fitness is based on maximum height (Z-coordinate) achieved during simulation,
with penalties for losing ground contact (anti-flying measure).

Usage:
    python mountain_ga.py [--pop_size N] [--generations N] [--output_dir PATH]
"""

import argparse
import os
import sys
import numpy as np
import pybullet as p

# Import the existing modules
import population
import simulation
import genome
import creature


class MountainSimulation(simulation.Simulation):
    """
    Extended Simulation class that loads the mountain environment
    instead of a flat plane.
    """

    def __init__(self, sim_id=0):
        super().__init__(sim_id)
        self.terrain_id = None

    def run_creature(self, cr, iterations=2400):
        """
        Run a creature in the mountain environment and track its maximum height.

        Args:
            cr: Creature object
            iterations: Number of simulation steps (default 2400 = 10 seconds at 240fps)
        """
        pid = self.physicsClientId
        p.resetSimulation(physicsClientId=pid)
        p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=pid)
        p.setGravity(0, 0, -10, physicsClientId=pid)

        # Create the mountain environment
        arena_size = 20
        self._create_arena(arena_size, pid)
        self.terrain_id = self._load_mountain(pid)

        # Create and load creature URDF
        xml_file = 'temp' + str(self.sim_id) + '.urdf'
        xml_str = cr.to_xml()
        with open(xml_file, 'w') as f:
            f.write(xml_str)

        cid = p.loadURDF(xml_file, physicsClientId=pid)

        # Spawn creature at high altitude so it lands on mountain
        p.resetBasePositionAndOrientation(cid, [0, 0, 10], [0, 0, 0, 1], physicsClientId=pid)

        # Track maximum height and ground contact
        max_height = 0
        consecutive_airborne_steps = 0
        max_consecutive_airborne = 0

        for step in range(iterations):
            p.stepSimulation(physicsClientId=pid)

            # Update motors every 24 steps
            if step % 24 == 0:
                self.update_motors(cid=cid, cr=cr)

            # Get current position
            pos, orn = p.getBasePositionAndOrientation(cid, physicsClientId=pid)
            cr.update_position(pos)

            # Track maximum height
            current_height = pos[2]
            if current_height > max_height:
                max_height = current_height

            # Check ground contact for anti-flying penalty
            contact_points = p.getContactPoints(bodyA=cid, physicsClientId=pid)
            has_ground_contact = len(contact_points) > 0

            if has_ground_contact:
                consecutive_airborne_steps = 0
            else:
                consecutive_airborne_steps += 1
                if consecutive_airborne_steps > max_consecutive_airborne:
                    max_consecutive_airborne = consecutive_airborne_steps

        # Store fitness metrics on creature
        cr.max_height = max_height
        cr.max_consecutive_airborne = max_consecutive_airborne

    def _create_arena(self, arena_size, pid):
        """Create the arena walls and floor."""
        wall_thickness = 0.5
        wall_height = 1

        # Floor
        floor_collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[arena_size/2, arena_size/2, wall_thickness],
            physicsClientId=pid
        )
        floor_visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[arena_size/2, arena_size/2, wall_thickness],
            rgbaColor=[1, 1, 0, 1],
            physicsClientId=pid
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=floor_collision_shape,
            baseVisualShapeIndex=floor_visual_shape,
            basePosition=[0, 0, -wall_thickness],
            physicsClientId=pid
        )

        # Walls (4 sides)
        wall_collision_shape_ns = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[arena_size/2, wall_thickness/2, wall_height/2],
            physicsClientId=pid
        )
        wall_visual_shape_ns = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[arena_size/2, wall_thickness/2, wall_height/2],
            rgbaColor=[0.7, 0.7, 0.7, 1],
            physicsClientId=pid
        )

        # North and South walls
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall_collision_shape_ns,
            baseVisualShapeIndex=wall_visual_shape_ns,
            basePosition=[0, arena_size/2, wall_height/2],
            physicsClientId=pid
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall_collision_shape_ns,
            baseVisualShapeIndex=wall_visual_shape_ns,
            basePosition=[0, -arena_size/2, wall_height/2],
            physicsClientId=pid
        )

        # East and West walls
        wall_collision_shape_ew = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[wall_thickness/2, arena_size/2, wall_height/2],
            physicsClientId=pid
        )
        wall_visual_shape_ew = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[wall_thickness/2, arena_size/2, wall_height/2],
            rgbaColor=[0.7, 0.7, 0.7, 1],
            physicsClientId=pid
        )

        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall_collision_shape_ew,
            baseVisualShapeIndex=wall_visual_shape_ew,
            basePosition=[arena_size/2, 0, wall_height/2],
            physicsClientId=pid
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=wall_collision_shape_ew,
            baseVisualShapeIndex=wall_visual_shape_ew,
            basePosition=[-arena_size/2, 0, wall_height/2],
            physicsClientId=pid
        )

    def _load_mountain(self, pid):
        """Load the mountain URDF from shapes directory."""
        # Set search path for shapes
        shapes_path = os.path.join(os.path.dirname(__file__), 'shapes')
        p.setAdditionalSearchPath(shapes_path, physicsClientId=pid)

        # Load the gaussian pyramid mountain
        mountain_position = [0, 0, -1]
        mountain_orientation = p.getQuaternionFromEuler([0, 0, 0])
        mountain_id = p.loadURDF(
            "gaussian_pyramid.urdf",
            mountain_position,
            mountain_orientation,
            useFixedBase=1,
            physicsClientId=pid
        )
        return mountain_id


def get_mountain_fitness(cr):
    """
    Calculate fitness for a creature based on mountain climbing performance.

    Fitness is the maximum height achieved, with a penalty for excessive flying
    (losing ground contact for too many consecutive steps).

    Args:
        cr: Creature object (must have max_height and max_consecutive_airborne attributes)

    Returns:
        float: Fitness score
    """
    if not hasattr(cr, 'max_height'):
        return 0.0

    fitness = cr.max_height

    # Apply anti-flying penalty if creature was airborne for too long
    # Threshold: 100 consecutive steps without ground contact (about 1 second)
    # Penalty: multiply fitness by 0.5
    if hasattr(cr, 'max_consecutive_airborne'):
        if cr.max_consecutive_airborne > 100:
            fitness *= 0.5

    return fitness


def run_ga(pop_size=10, num_generations=10, gene_count=3, output_dir="."):
    """
    Run the genetic algorithm to evolve mountain-climbing creatures.

    Args:
        pop_size: Population size
        num_generations: Number of generations to evolve
        gene_count: Number of genes per creature
        output_dir: Directory to save elite creature genomes
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Initialize population
    pop = population.Population(pop_size=pop_size, gene_count=gene_count)

    # Create simulation (DIRECT mode for headless operation)
    sim = MountainSimulation()

    print(f"Starting GA with pop_size={pop_size}, generations={num_generations}")
    print(f"Gene count={gene_count}")
    print()

    for generation in range(num_generations):
        # Evaluate all creatures
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=2400)

        # Calculate fitness using mountain fitness function
        fits = [get_mountain_fitness(cr) for cr in pop.creatures]
        links = [len(cr.get_expanded_links()) for cr in pop.creatures]

        # Print generation stats
        print(f"Gen {generation:4d} | "
              f"Best: {np.max(fits):6.3f} | "
              f"Mean: {np.mean(fits):6.3f} | "
              f"Std: {np.std(fits):6.3f} | "
              f"Links: {np.mean(links):.1f}/{np.max(links):.0f}")

        # Create fitness map for selection
        fit_map = population.Population.get_fitness_map(fits)

        # Create new generation
        new_creatures = []
        for i in range(len(pop.creatures)):
            # Select two parents
            p1_ind = population.Population.select_parent(fit_map)
            p2_ind = population.Population.select_parent(fit_map)
            p1 = pop.creatures[p1_ind]
            p2 = pop.creatures[p2_ind]

            # Crossover
            dna = genome.Genome.crossover(p1.dna, p2.dna)

            # Mutations
            dna = genome.Genome.point_mutate(dna, rate=0.1, amount=0.25)
            dna = genome.Genome.shrink_mutate(dna, rate=0.25)
            dna = genome.Genome.grow_mutate(dna, rate=0.1)

            # Create new creature with mutated DNA
            cr = creature.Creature(1)
            cr.update_dna(dna)
            new_creatures.append(cr)

        # Elitism: preserve best creature
        max_fit = np.max(fits)
        for cr in pop.creatures:
            if get_mountain_fitness(cr) == max_fit:
                new_cr = creature.Creature(1)
                new_cr.update_dna(cr.dna)
                new_creatures[0] = new_cr

                # Save elite creature to CSV
                filename = os.path.join(output_dir, f"elite_gen_{generation:04d}.csv")
                genome.Genome.to_csv(cr.dna, filename)
                break

        # Update population
        pop.creatures = new_creatures

    print()
    print("GA complete!")
    print(f"Elite creatures saved to {output_dir}/")


def main():
    """Parse command-line arguments and run GA."""
    parser = argparse.ArgumentParser(
        description="Evolve creatures to climb a mountain using genetic algorithms"
    )
    parser.add_argument(
        '--pop_size',
        type=int,
        default=10,
        help='Population size (default: 10)'
    )
    parser.add_argument(
        '--generations',
        type=int,
        default=10,
        help='Number of generations (default: 10)'
    )
    parser.add_argument(
        '--gene_count',
        type=int,
        default=3,
        help='Initial gene count per creature (default: 3)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='results',
        help='Directory to save elite creature genomes (default: results)'
    )

    args = parser.parse_args()

    # Run the GA
    run_ga(
        pop_size=args.pop_size,
        num_generations=args.generations,
        gene_count=args.gene_count,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
