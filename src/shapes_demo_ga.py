#!/usr/bin/env python3
"""
Shapes Demo GA

Demonstrates evolution with alternative link shapes (cylinders, boxes, spheres).
Uses CreatureWithShapes from creature_shapes.py module.

Usage:
    python shapes_demo_ga.py --pop_size 10 --generations 10
"""

import argparse
import os
import numpy as np

import population
import genome
from creature_shapes import CreatureWithShapes
from mountain_ga import MountainSimulation, get_mountain_fitness


class ShapesPopulation:
    """
    Population using CreatureWithShapes for multi-geometry support.
    """

    def __init__(self, pop_size, gene_count):
        self.creatures = [
            CreatureWithShapes(gene_count=gene_count)
            for i in range(pop_size)
        ]


def run_shapes_ga(pop_size=10, num_generations=10, gene_count=3, output_dir="shapes_results"):
    """
    Run GA with alternative link shapes enabled.

    Args:
        pop_size: Population size
        num_generations: Number of generations
        gene_count: Number of genes per creature
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)

    # Initialize population with shape support
    pop = ShapesPopulation(pop_size=pop_size, gene_count=gene_count)

    # Create simulation
    sim = MountainSimulation()

    print(f"Starting Shapes Demo GA")
    print(f"Population size: {pop_size}")
    print(f"Generations: {num_generations}")
    print(f"Gene count: {gene_count}")
    print(f"Shape encoding: link-shape gene maps to cylinder/box/sphere")
    print(f"  0.00-0.33: Cylinder")
    print(f"  0.34-0.66: Box")
    print(f"  0.67-1.00: Sphere")
    print()

    for generation in range(num_generations):
        # Evaluate all creatures
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=2400)

        # Calculate fitness
        fits = [get_mountain_fitness(cr) for cr in pop.creatures]
        links = [len(cr.get_expanded_links()) for cr in pop.creatures]

        # Count shape types in population
        shape_counts = {'cylinder': 0, 'box': 0, 'sphere': 0}
        for cr in pop.creatures:
            for gene in cr.dna:
                shape_val = gene[0]
                if shape_val <= 0.33:
                    shape_counts['cylinder'] += 1
                elif shape_val <= 0.66:
                    shape_counts['box'] += 1
                else:
                    shape_counts['sphere'] += 1

        # Print generation stats
        print(f"Gen {generation:4d} | "
              f"Best: {np.max(fits):6.3f} | "
              f"Mean: {np.mean(fits):6.3f} | "
              f"Std: {np.std(fits):6.3f} | "
              f"Links: {np.mean(links):.1f}/{np.max(links):.0f} | "
              f"Shapes C:{shape_counts['cylinder']} B:{shape_counts['box']} S:{shape_counts['sphere']}")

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

            # Create new creature with shape support
            cr = CreatureWithShapes(1)
            cr.update_dna(dna)
            new_creatures.append(cr)

        # Elitism: preserve best creature
        max_fit = np.max(fits)
        for cr in pop.creatures:
            if get_mountain_fitness(cr) == max_fit:
                new_cr = CreatureWithShapes(1)
                new_cr.update_dna(cr.dna)
                new_creatures[0] = new_cr

                # Save elite creature
                filename = os.path.join(output_dir, f"shapes_elite_gen_{generation:04d}.csv")
                genome.Genome.to_csv(cr.dna, filename)

                # Also save URDF for inspection
                urdf_filename = os.path.join(output_dir, f"shapes_elite_gen_{generation:04d}.urdf")
                with open(urdf_filename, 'w') as f:
                    f.write(cr.to_xml())
                break

        # Update population
        pop.creatures = new_creatures

    print()
    print("Shapes Demo GA complete!")
    print(f"Results saved to {output_dir}/")
    print("Elite creature URDFs saved for inspection")


def main():
    """Parse command-line arguments and run shapes GA."""
    parser = argparse.ArgumentParser(
        description="Evolve creatures with alternative link shapes"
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
        default='shapes_results',
        help='Directory to save results (default: shapes_results)'
    )

    args = parser.parse_args()

    run_shapes_ga(
        pop_size=args.pop_size,
        num_generations=args.generations,
        gene_count=args.gene_count,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
