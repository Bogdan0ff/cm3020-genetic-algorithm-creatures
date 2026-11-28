#!/usr/bin/env python3
"""
Experiment Runner for Mountain GA

Runs multiple GA experiments with varying hyperparameters and logs all results
for comparison. Each experiment runs independently with its own set of parameters
and saves results to a dedicated subdirectory.

Usage:
    python experiment_runner.py
"""

import os
import csv
import time
import numpy as np
import pybullet as p

# Import the existing modules
import population
import creature
import genome
from mountain_ga import MountainSimulation, get_mountain_fitness


def run_ga_experiment(pop_size, num_generations, mutation_rate, gene_count, output_dir):
    """
    Run a single GA experiment with specified parameters.

    Args:
        pop_size: Population size
        num_generations: Number of generations to evolve
        mutation_rate: Probability of point mutation per gene
        gene_count: Initial number of genes per creature
        output_dir: Directory to save results

    Returns:
        dict: Experiment statistics including per-generation data
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Initialize population
    pop = population.Population(pop_size=pop_size, gene_count=gene_count)

    # Create simulation (DIRECT mode for headless operation)
    sim = MountainSimulation()

    # Track statistics for each generation
    generation_stats = []
    best_fitness_overall = 0
    generation_of_best = 0

    for generation in range(num_generations):
        # Evaluate all creatures
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=2400)

        # Calculate fitness
        fits = [get_mountain_fitness(cr) for cr in pop.creatures]
        links = [len(cr.get_expanded_links()) for cr in pop.creatures]

        # Record generation statistics
        gen_best = np.max(fits)
        gen_mean = np.mean(fits)
        gen_worst = np.min(fits)
        gen_std = np.std(fits)
        gen_mean_links = np.mean(links)
        gen_max_links = np.max(links)

        generation_stats.append({
            'generation': generation,
            'best_fitness': gen_best,
            'mean_fitness': gen_mean,
            'worst_fitness': gen_worst,
            'std_fitness': gen_std,
            'mean_links': gen_mean_links,
            'max_links': gen_max_links
        })

        # Track overall best
        if gen_best > best_fitness_overall:
            best_fitness_overall = gen_best
            generation_of_best = generation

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
            dna = genome.Genome.point_mutate(dna, rate=mutation_rate, amount=0.25)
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

    # Save per-generation statistics to CSV
    stats_file = os.path.join(output_dir, 'generation_stats.csv')
    with open(stats_file, 'w', newline='') as f:
        if generation_stats:
            writer = csv.DictWriter(f, fieldnames=generation_stats[0].keys())
            writer.writeheader()
            writer.writerows(generation_stats)

    return {
        'generation_stats': generation_stats,
        'best_fitness': best_fitness_overall,
        'generation_of_best': generation_of_best
    }


def main():
    """
    Run a set of predefined experiments with varying hyperparameters.
    """
    # Define experiment configurations
    experiments = [
        {
            'id': 'exp_001',
            'pop_size': 5,
            'num_generations': 10,
            'mutation_rate': 0.1,
            'gene_count': 3,
            'description': 'Baseline: small pop, low mutation'
        },
        {
            'id': 'exp_002',
            'pop_size': 10,
            'num_generations': 10,
            'mutation_rate': 0.1,
            'gene_count': 3,
            'description': 'Medium pop, low mutation'
        },
        {
            'id': 'exp_003',
            'pop_size': 5,
            'num_generations': 10,
            'mutation_rate': 0.3,
            'gene_count': 3,
            'description': 'Small pop, high mutation'
        },
        {
            'id': 'exp_004',
            'pop_size': 5,
            'num_generations': 10,
            'mutation_rate': 0.1,
            'gene_count': 5,
            'description': 'Small pop, more genes'
        },
    ]

    # Create results directory
    results_base = 'results'
    os.makedirs(results_base, exist_ok=True)

    # Run each experiment
    experiment_summary = []
    total_experiments = len(experiments)

    print("="*60)
    print("MOUNTAIN GA EXPERIMENT RUNNER")
    print("="*60)
    print()

    for i, exp in enumerate(experiments, 1):
        print(f"Running experiment {i}/{total_experiments}: {exp['id']}")
        print(f"  Description: {exp['description']}")
        print(f"  Parameters: pop={exp['pop_size']}, gen={exp['num_generations']}, "
              f"mut={exp['mutation_rate']}, genes={exp['gene_count']}")
        print()

        # Create experiment directory
        exp_dir = os.path.join(results_base, exp['id'])

        # Run the experiment
        start_time = time.time()
        results = run_ga_experiment(
            pop_size=exp['pop_size'],
            num_generations=exp['num_generations'],
            mutation_rate=exp['mutation_rate'],
            gene_count=exp['gene_count'],
            output_dir=exp_dir
        )
        elapsed_time = time.time() - start_time

        # Record summary
        experiment_summary.append({
            'experiment_id': exp['id'],
            'description': exp['description'],
            'pop_size': exp['pop_size'],
            'num_generations': exp['num_generations'],
            'mutation_rate': exp['mutation_rate'],
            'gene_count': exp['gene_count'],
            'best_fitness_achieved': results['best_fitness'],
            'generation_of_best': results['generation_of_best'],
            'elapsed_time_seconds': elapsed_time
        })

        print(f"  Completed in {elapsed_time:.1f}s")
        print(f"  Best fitness: {results['best_fitness']:.3f} "
              f"(generation {results['generation_of_best']})")
        print()

    # Save experiment summary
    summary_file = os.path.join(results_base, 'experiment_summary.csv')
    with open(summary_file, 'w', newline='') as f:
        if experiment_summary:
            writer = csv.DictWriter(f, fieldnames=experiment_summary[0].keys())
            writer.writeheader()
            writer.writerows(experiment_summary)

    print("="*60)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*60)
    print(f"Summary saved to: {summary_file}")
    print()
    print("Experiment Results Summary:")
    print("-"*60)
    for exp_data in experiment_summary:
        print(f"{exp_data['experiment_id']}: "
              f"Best fitness = {exp_data['best_fitness_achieved']:.3f} "
              f"(gen {exp_data['generation_of_best']})")
    print()


if __name__ == '__main__':
    main()
