#!/usr/bin/env python3
"""
Partial Body Evolution Genetic Algorithm

A variant where the root link (torso) is fixed and all other links (limbs) evolve.

Gene Structure:
- Frozen: Gene 0 (root link/torso) - all 17 values
- Evolvable: All other genes (limbs)

This allows evolution of limb structures and motor controls while maintaining
a consistent torso across the population.

Usage:
    python partial_body_ga.py --pop_size 10 --generations 10
"""

import argparse
import os
import numpy as np
import copy

import population
import creature
import genome
from mountain_ga import MountainSimulation, get_mountain_fitness


class PartialBodyPopulation:
    """
    Population where the root link (torso) is fixed and limbs evolve.
    """

    def __init__(self, pop_size, gene_count):
        """
        Initialize population with fixed root link.

        Args:
            pop_size: Number of individuals in population
            gene_count: Number of genes (links) per creature (must be >= 1)
        """
        self.pop_size = pop_size
        self.gene_count = max(gene_count, 1)  # Ensure at least 1 gene

        # Generate a single random root link to use as the fixed torso
        template_creature = creature.Creature(self.gene_count)
        # Extract only the first gene (root link)
        self.fixed_root_gene = copy.deepcopy(template_creature.dna[0])

        # Create population with fixed root and random limbs
        self.creatures = []
        for i in range(pop_size):
            cr = creature.Creature(self.gene_count)
            # Replace root gene with fixed template
            cr.dna[0] = copy.deepcopy(self.fixed_root_gene)
            self.creatures.append(cr)

    @staticmethod
    def partial_crossover(g1, g2, fixed_root_gene):
        """
        Crossover that preserves the fixed root gene and crosses over limbs.

        Args:
            g1, g2: Parent genomes
            fixed_root_gene: The fixed root gene

        Returns:
            Offspring genome with fixed root and crossed-over limb genes
        """
        # Perform standard crossover
        offspring = genome.Genome.crossover(g1, g2)

        # Ensure offspring has at least the root gene
        if len(offspring) == 0:
            offspring = np.array([copy.deepcopy(fixed_root_gene)])
        else:
            # Replace root gene with fixed template
            offspring[0] = copy.deepcopy(fixed_root_gene)

        return offspring

    @staticmethod
    def partial_point_mutate(dna, fixed_root_gene, rate, amount):
        """
        Point mutation that preserves the fixed root gene.

        Args:
            dna: Genome to mutate
            fixed_root_gene: The fixed root gene
            rate: Mutation rate
            amount: Mutation amount

        Returns:
            Mutated genome with preserved root
        """
        # Perform standard point mutation
        mutated = genome.Genome.point_mutate(dna, rate, amount)

        # Restore fixed root gene
        if len(mutated) > 0:
            mutated[0] = copy.deepcopy(fixed_root_gene)

        return mutated

    @staticmethod
    def partial_shrink_mutate(dna, fixed_root_gene, rate):
        """
        Shrink mutation that never removes the root gene.

        Args:
            dna: Genome to mutate
            fixed_root_gene: The fixed root gene
            rate: Mutation rate

        Returns:
            Mutated genome
        """
        # Cannot shrink if only root gene exists
        if len(dna) <= 1:
            return copy.deepcopy(dna)

        # Perform standard shrink mutation
        mutated = genome.Genome.shrink_mutate(dna, rate)

        # Ensure root gene is still present and correct
        if len(mutated) > 0:
            mutated[0] = copy.deepcopy(fixed_root_gene)
        else:
            # Should never happen, but safeguard
            mutated = np.array([copy.deepcopy(fixed_root_gene)])

        return mutated

    @staticmethod
    def partial_grow_mutate(dna, fixed_root_gene, rate):
        """
        Grow mutation that preserves the root gene.

        Args:
            dna: Genome to mutate
            fixed_root_gene: The fixed root gene
            rate: Mutation rate

        Returns:
            Mutated genome
        """
        # Perform standard grow mutation
        mutated = genome.Genome.grow_mutate(dna, rate)

        # Restore fixed root gene
        if len(mutated) > 0:
            mutated[0] = copy.deepcopy(fixed_root_gene)

        return mutated


def run_partial_body_ga(pop_size=10, num_generations=10, gene_count=3, output_dir="partial_body_results"):
    """
    Run partial body evolution genetic algorithm.

    Args:
        pop_size: Population size
        num_generations: Number of generations
        gene_count: Number of initial genes per creature
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)

    # Initialize partial body population
    pop = PartialBodyPopulation(pop_size=pop_size, gene_count=gene_count)

    # Create simulation
    sim = MountainSimulation()

    print(f"Starting Partial Body GA")
    print(f"Population size: {pop_size}")
    print(f"Generations: {num_generations}")
    print(f"Initial gene count: {gene_count}")
    print(f"Fixed: Root link (torso)")
    print(f"Evolvable: All limb links and their motors")
    print()

    for generation in range(num_generations):
        # Evaluate all creatures
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=2400)

        # Calculate fitness
        fits = [get_mountain_fitness(cr) for cr in pop.creatures]
        links = [len(cr.get_expanded_links()) for cr in pop.creatures]
        gene_counts = [len(cr.dna) for cr in pop.creatures]

        # Print generation stats
        print(f"Gen {generation:4d} | "
              f"Best: {np.max(fits):6.3f} | "
              f"Mean: {np.mean(fits):6.3f} | "
              f"Std: {np.std(fits):6.3f} | "
              f"Links: {np.mean(links):.1f}/{np.max(links):.0f} | "
              f"Genes: {np.mean(gene_counts):.1f}/{np.max(gene_counts):.0f}")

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

            # Partial crossover (preserves root)
            dna = PartialBodyPopulation.partial_crossover(
                p1.dna, p2.dna, pop.fixed_root_gene
            )

            # Partial mutations (all preserve root)
            dna = PartialBodyPopulation.partial_point_mutate(
                dna, pop.fixed_root_gene, rate=0.1, amount=0.25
            )
            dna = PartialBodyPopulation.partial_shrink_mutate(
                dna, pop.fixed_root_gene, rate=0.25
            )
            dna = PartialBodyPopulation.partial_grow_mutate(
                dna, pop.fixed_root_gene, rate=0.1
            )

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
                filename = os.path.join(output_dir, f"partial_elite_gen_{generation:04d}.csv")
                genome.Genome.to_csv(cr.dna, filename)
                break

        # Update population
        pop.creatures = new_creatures

    # Save the fixed root gene for reference
    template_file = os.path.join(output_dir, "fixed_root_gene.csv")
    genome.Genome.to_csv([pop.fixed_root_gene], template_file)

    print()
    print("Partial Body GA complete!")
    print(f"Results saved to {output_dir}/")
    print(f"Fixed root gene saved as: {template_file}")


def main():
    """Parse command-line arguments and run partial body GA."""
    parser = argparse.ArgumentParser(
        description="Evolve limbs with fixed torso structure"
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
        help='Initial number of genes per creature (default: 3)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='partial_body_results',
        help='Directory to save results (default: partial_body_results)'
    )

    args = parser.parse_args()

    run_partial_body_ga(
        pop_size=args.pop_size,
        num_generations=args.generations,
        gene_count=args.gene_count,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
