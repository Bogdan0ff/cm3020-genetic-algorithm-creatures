#!/usr/bin/env python3
"""
Motor-Only Genetic Algorithm

A variant of mountain_ga.py where the body structure is fixed and only
motor control parameters evolve.

Gene Structure (17 genes per link):
- Frozen genes (body): indices 0-13
  - link-shape, link-length, link-radius, link-recurrence, link-mass
  - joint-type, joint-parent, joint-axis-xyz
  - joint-origin-rpy-1,2,3, joint-origin-xyz-1,2,3
- Evolvable genes (motors): indices 14-16
  - control-waveform, control-amp, control-freq

Usage:
    python motor_ga.py --pop_size 10 --generations 10
"""

import argparse
import os
import numpy as np
import copy

import population
import creature
import genome
from mountain_ga import MountainSimulation, get_mountain_fitness


class MotorOnlyPopulation:
    """
    Population where all individuals share the same fixed body structure
    and only motor control genes evolve.
    """

    def __init__(self, pop_size, gene_count):
        """
        Initialize population with fixed body structure.

        Args:
            pop_size: Number of individuals in population
            gene_count: Number of genes (links) per creature
        """
        self.pop_size = pop_size
        self.gene_count = gene_count

        # Generate a single random creature to use as the fixed body template
        template_creature = creature.Creature(gene_count)
        self.fixed_body_genome = copy.deepcopy(template_creature.dna)

        # Create population where all creatures have this body with random motors
        self.creatures = []
        for i in range(pop_size):
            cr = creature.Creature(1)  # dummy init
            dna = self._create_motor_variant(self.fixed_body_genome)
            cr.update_dna(dna)
            self.creatures.append(cr)

    def _create_motor_variant(self, body_genome):
        """
        Create a genome variant with the fixed body but randomized motors.

        Args:
            body_genome: The fixed body genome template

        Returns:
            New genome with same body but random motor genes
        """
        dna = copy.deepcopy(body_genome)

        # Randomize motor genes (indices 14, 15, 16) for each link
        for gene in dna:
            gene[14] = np.random.random()  # control-waveform
            gene[15] = np.random.random()  # control-amp
            gene[16] = np.random.random()  # control-freq

        return dna

    @staticmethod
    def motor_only_crossover(g1, g2, fixed_body_genome):
        """
        Crossover that only exchanges motor genes, preserves body structure.

        Args:
            g1, g2: Parent genomes
            fixed_body_genome: The fixed body template

        Returns:
            Offspring genome with fixed body and crossed-over motor genes
        """
        # Start with the fixed body
        offspring = copy.deepcopy(fixed_body_genome)

        # Perform standard crossover on motor genes only
        x1 = np.random.randint(0, len(g1))
        x2 = np.random.randint(0, len(g2))

        # For each gene in offspring, decide motor genes from crossover
        for i in range(len(offspring)):
            # Determine which parent to take motor genes from
            # based on crossover points
            if i < x1:
                source_gene = g1[i] if i < len(g1) else g2[i % len(g2)]
            else:
                source_gene = g2[(i - x1 + x2) % len(g2)]

            # Copy only motor genes (indices 14, 15, 16)
            offspring[i][14] = source_gene[14]
            offspring[i][15] = source_gene[15]
            offspring[i][16] = source_gene[16]

        return offspring

    @staticmethod
    def motor_only_point_mutate(dna, fixed_body_genome, rate, amount):
        """
        Point mutation that only affects motor genes.

        Args:
            dna: Genome to mutate
            fixed_body_genome: The fixed body template (unused but kept for consistency)
            rate: Probability of mutation per gene
            amount: Mutation amount (unused in current implementation)

        Returns:
            Mutated genome
        """
        new_genome = copy.deepcopy(dna)

        for gene in new_genome:
            # Only mutate motor genes: indices 14, 15, 16
            for motor_idx in [14, 15, 16]:
                if np.random.random() < rate:
                    gene[motor_idx] += np.random.uniform(-0.1, 0.1)
                    # Clamp to valid range [0, 1)
                    if gene[motor_idx] >= 1.0:
                        gene[motor_idx] = 0.9999
                    if gene[motor_idx] < 0.0:
                        gene[motor_idx] = 0.0

        return new_genome


def run_motor_ga(pop_size=10, num_generations=10, gene_count=3, output_dir="motor_results"):
    """
    Run motor-only genetic algorithm.

    Args:
        pop_size: Population size
        num_generations: Number of generations
        gene_count: Number of genes (links) per creature
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)

    # Initialize motor-only population
    pop = MotorOnlyPopulation(pop_size=pop_size, gene_count=gene_count)

    # Create simulation
    sim = MountainSimulation()

    print(f"Starting Motor-Only GA")
    print(f"Population size: {pop_size}")
    print(f"Generations: {num_generations}")
    print(f"Gene count: {gene_count}")
    print(f"Fixed body template saved at initialization")
    print(f"Evolving only motor genes: control-waveform, control-amp, control-freq")
    print()

    for generation in range(num_generations):
        # Evaluate all creatures
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=2400)

        # Calculate fitness
        fits = [get_mountain_fitness(cr) for cr in pop.creatures]
        links = [len(cr.get_expanded_links()) for cr in pop.creatures]

        # Print generation stats
        print(f"Gen {generation:4d} | "
              f"Best: {np.max(fits):6.3f} | "
              f"Mean: {np.mean(fits):6.3f} | "
              f"Std: {np.std(fits):6.3f} | "
              f"Links: {np.mean(links):.1f} (fixed)")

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

            # Motor-only crossover
            dna = MotorOnlyPopulation.motor_only_crossover(
                p1.dna, p2.dna, pop.fixed_body_genome
            )

            # Motor-only point mutation
            dna = MotorOnlyPopulation.motor_only_point_mutate(
                dna, pop.fixed_body_genome, rate=0.2, amount=0.25
            )

            # No shrink/grow mutations - body structure is fixed

            # Create new creature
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

                # Save elite creature
                filename = os.path.join(output_dir, f"motor_elite_gen_{generation:04d}.csv")
                genome.Genome.to_csv(cr.dna, filename)
                break

        # Update population
        pop.creatures = new_creatures

    # Save the fixed body template for reference
    template_file = os.path.join(output_dir, "fixed_body_template.csv")
    genome.Genome.to_csv(pop.fixed_body_genome, template_file)

    print()
    print("Motor-Only GA complete!")
    print(f"Results saved to {output_dir}/")
    print(f"Fixed body template saved as: {template_file}")


def main():
    """Parse command-line arguments and run motor-only GA."""
    parser = argparse.ArgumentParser(
        description="Evolve motor controls with fixed body structure"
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
        help='Number of genes (links) per creature (default: 3)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='motor_results',
        help='Directory to save results (default: motor_results)'
    )

    args = parser.parse_args()

    run_motor_ga(
        pop_size=args.pop_size,
        num_generations=args.generations,
        gene_count=args.gene_count,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
