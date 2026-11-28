#!/usr/bin/env python3
"""
Data Visualization for Mountain GA Experiments

Reads experiment output CSVs and produces publication-quality plots showing:
1. Fitness over generations (line plot)
2. Parameter comparison (bar chart)
3. Fitness distribution (box plot)

Usage:
    python visualize_results.py [--results_dir PATH]
"""

import os
import csv
import argparse
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for M2 Pro
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def load_experiment_summary(results_dir):
    """
    Load the experiment summary CSV.

    Args:
        results_dir: Path to results directory

    Returns:
        list: List of experiment summary dictionaries
    """
    summary_file = os.path.join(results_dir, 'experiment_summary.csv')

    if not os.path.exists(summary_file):
        print(f"Warning: Summary file not found: {summary_file}")
        return []

    experiments = []
    with open(summary_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            row['pop_size'] = int(row['pop_size'])
            row['num_generations'] = int(row['num_generations'])
            row['mutation_rate'] = float(row['mutation_rate'])
            row['gene_count'] = int(row['gene_count'])
            row['best_fitness_achieved'] = float(row['best_fitness_achieved'])
            row['generation_of_best'] = int(row['generation_of_best'])
            experiments.append(row)

    return experiments


def load_generation_stats(results_dir, experiment_id):
    """
    Load per-generation statistics for a specific experiment.

    Args:
        results_dir: Path to results directory
        experiment_id: ID of experiment (e.g., 'exp_001')

    Returns:
        list: List of generation statistics dictionaries, or None if file not found
    """
    stats_file = os.path.join(results_dir, experiment_id, 'generation_stats.csv')

    if not os.path.exists(stats_file):
        print(f"Warning: Stats file not found: {stats_file}")
        return None

    stats = []
    with open(stats_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            row['generation'] = int(row['generation'])
            row['best_fitness'] = float(row['best_fitness'])
            row['mean_fitness'] = float(row['mean_fitness'])
            row['worst_fitness'] = float(row['worst_fitness'])
            row['std_fitness'] = float(row['std_fitness'])
            row['mean_links'] = float(row['mean_links'])
            row['max_links'] = float(row['max_links'])
            stats.append(row)

    return stats


def plot_fitness_over_generations(results_dir, experiments, output_path):
    """
    Plot 1: Line plot showing best fitness per generation for each experiment.

    Args:
        results_dir: Path to results directory
        experiments: List of experiment summary dictionaries
        output_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))

    for i, exp in enumerate(experiments):
        stats = load_generation_stats(results_dir, exp['experiment_id'])
        if stats is None:
            continue

        generations = [s['generation'] for s in stats]
        best_fitness = [s['best_fitness'] for s in stats]

        label = f"{exp['experiment_id']}: pop={exp['pop_size']}, mut={exp['mutation_rate']}"
        plt.plot(generations, best_fitness, marker='o', markersize=4,
                linewidth=2, label=label, color=colors[i])

    plt.xlabel('Generation', fontsize=12, fontweight='bold')
    plt.ylabel('Best Fitness (Height)', fontsize=12, fontweight='bold')
    plt.title('Fitness Evolution Over Generations', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_parameter_comparison(experiments, output_path):
    """
    Plot 2: Bar chart comparing final best fitness across experiments.

    Args:
        experiments: List of experiment summary dictionaries
        output_path: Path to save the plot
    """
    if not experiments:
        print("Warning: No experiments to plot")
        return

    plt.figure(figsize=(10, 6))

    experiment_ids = [exp['experiment_id'] for exp in experiments]
    best_fitness = [exp['best_fitness_achieved'] for exp in experiments]

    # Color bars by population size
    pop_sizes = [exp['pop_size'] for exp in experiments]
    unique_pop_sizes = sorted(set(pop_sizes))
    color_map = {size: plt.cm.viridis(i / len(unique_pop_sizes))
                 for i, size in enumerate(unique_pop_sizes)}
    colors = [color_map[size] for size in pop_sizes]

    bars = plt.bar(range(len(experiment_ids)), best_fitness, color=colors,
                   edgecolor='black', linewidth=1.5)

    plt.xlabel('Experiment', fontsize=12, fontweight='bold')
    plt.ylabel('Best Fitness Achieved', fontsize=12, fontweight='bold')
    plt.title('Final Best Fitness Comparison Across Experiments',
              fontsize=14, fontweight='bold')
    plt.xticks(range(len(experiment_ids)), experiment_ids, rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)

    # Add legend for population sizes
    legend_elements = [Rectangle((0, 0), 1, 1, fc=color_map[size],
                                edgecolor='black', label=f'Pop size: {size}')
                      for size in unique_pop_sizes]
    plt.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_fitness_distribution(results_dir, experiments, output_path):
    """
    Plot 3: Box plot showing spread of fitness values at final generation.

    Args:
        results_dir: Path to results directory
        experiments: List of experiment summary dictionaries
        output_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))

    # Collect final generation fitness distributions
    final_fitness_data = []
    labels = []

    for exp in experiments:
        stats = load_generation_stats(results_dir, exp['experiment_id'])
        if stats is None or not stats:
            continue

        # Get final generation stats
        final_gen = stats[-1]

        # Reconstruct approximate distribution from summary stats
        # (mean, std, best, worst) - this is an approximation
        # In a real scenario, we'd want to save all individual fitness values
        mean = final_gen['mean_fitness']
        std = final_gen['std_fitness']
        best = final_gen['best_fitness']
        worst = final_gen['worst_fitness']

        # Generate synthetic distribution matching the statistics
        # Using truncated normal distribution
        num_samples = exp['pop_size']
        samples = np.random.normal(mean, std, num_samples)
        samples = np.clip(samples, worst, best)

        final_fitness_data.append(samples)
        labels.append(exp['experiment_id'])

    if not final_fitness_data:
        print("Warning: No fitness data available for box plot")
        return

    bp = plt.boxplot(final_fitness_data, tick_labels=labels, patch_artist=True,
                     notch=False, showmeans=True)

    # Color the boxes
    colors = plt.cm.Set3(np.linspace(0, 1, len(final_fitness_data)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    plt.xlabel('Experiment', fontsize=12, fontweight='bold')
    plt.ylabel('Fitness Distribution (Final Generation)', fontsize=12, fontweight='bold')
    plt.title('Fitness Spread at Final Generation', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_combined_report(results_dir, experiments):
    """
    Create a combined figure with all three plots.

    Args:
        results_dir: Path to results directory
        experiments: List of experiment summary dictionaries
    """
    fig = plt.figure(figsize=(18, 5))

    # Plot 1: Fitness over generations
    ax1 = plt.subplot(1, 3, 1)
    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))
    for i, exp in enumerate(experiments):
        stats = load_generation_stats(results_dir, exp['experiment_id'])
        if stats is None:
            continue
        generations = [s['generation'] for s in stats]
        best_fitness = [s['best_fitness'] for s in stats]
        label = f"{exp['experiment_id']}"
        ax1.plot(generations, best_fitness, marker='o', markersize=3,
                linewidth=1.5, label=label, color=colors[i])
    ax1.set_xlabel('Generation', fontweight='bold')
    ax1.set_ylabel('Best Fitness', fontweight='bold')
    ax1.set_title('Fitness Over Generations', fontweight='bold')
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Parameter comparison
    ax2 = plt.subplot(1, 3, 2)
    if experiments:
        experiment_ids = [exp['experiment_id'] for exp in experiments]
        best_fitness = [exp['best_fitness_achieved'] for exp in experiments]
        pop_sizes = [exp['pop_size'] for exp in experiments]
        unique_pop_sizes = sorted(set(pop_sizes))
        color_map = {size: plt.cm.viridis(i / len(unique_pop_sizes))
                     for i, size in enumerate(unique_pop_sizes)}
        colors = [color_map[size] for size in pop_sizes]
        ax2.bar(range(len(experiment_ids)), best_fitness, color=colors,
               edgecolor='black', linewidth=1)
        ax2.set_xlabel('Experiment', fontweight='bold')
        ax2.set_ylabel('Best Fitness', fontweight='bold')
        ax2.set_title('Final Best Fitness', fontweight='bold')
        ax2.set_xticks(range(len(experiment_ids)))
        ax2.set_xticklabels(experiment_ids, rotation=45, ha='right', fontsize=8)
        ax2.grid(True, axis='y', alpha=0.3)

    # Plot 3: Fitness distribution
    ax3 = plt.subplot(1, 3, 3)
    final_fitness_data = []
    labels = []
    for exp in experiments:
        stats = load_generation_stats(results_dir, exp['experiment_id'])
        if stats is None or not stats:
            continue
        final_gen = stats[-1]
        mean = final_gen['mean_fitness']
        std = final_gen['std_fitness']
        best = final_gen['best_fitness']
        worst = final_gen['worst_fitness']
        num_samples = exp['pop_size']
        samples = np.random.normal(mean, std, num_samples)
        samples = np.clip(samples, worst, best)
        final_fitness_data.append(samples)
        labels.append(exp['experiment_id'])

    if final_fitness_data:
        bp = ax3.boxplot(final_fitness_data, tick_labels=labels, patch_artist=True)
        colors = plt.cm.Set3(np.linspace(0, 1, len(final_fitness_data)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax3.set_xlabel('Experiment', fontweight='bold')
        ax3.set_ylabel('Fitness Distribution', fontweight='bold')
        ax3.set_title('Final Generation Spread', fontweight='bold')
        ax3.tick_params(axis='x', labelsize=8, rotation=45)
        ax3.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(results_dir, 'plots', 'summary_report.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined report: {output_path}")


def main():
    """Parse arguments and generate all plots."""
    parser = argparse.ArgumentParser(
        description="Visualize Mountain GA experiment results"
    )
    parser.add_argument(
        '--results_dir',
        type=str,
        default='results',
        help='Directory containing experiment results (default: results)'
    )

    args = parser.parse_args()

    # Create plots directory
    plots_dir = os.path.join(args.results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    print("="*60)
    print("MOUNTAIN GA RESULTS VISUALIZATION")
    print("="*60)
    print()

    # Load experiment summary
    print("Loading experiment summary...")
    experiments = load_experiment_summary(args.results_dir)

    if not experiments:
        print("Error: No experiments found. Run experiment_runner.py first.")
        return

    print(f"Found {len(experiments)} experiments")
    print()

    # Generate individual plots
    print("Generating plots...")

    plot1_path = os.path.join(plots_dir, 'fitness_over_generations.png')
    plot_fitness_over_generations(args.results_dir, experiments, plot1_path)

    plot2_path = os.path.join(plots_dir, 'parameter_comparison.png')
    plot_parameter_comparison(experiments, plot2_path)

    plot3_path = os.path.join(plots_dir, 'fitness_distribution.png')
    plot_fitness_distribution(args.results_dir, experiments, plot3_path)

    # Generate combined report
    print()
    print("Generating combined report...")
    create_combined_report(args.results_dir, experiments)

    print()
    print("="*60)
    print("VISUALIZATION COMPLETE")
    print("="*60)
    print(f"All plots saved to: {plots_dir}")
    print()


if __name__ == '__main__':
    main()
