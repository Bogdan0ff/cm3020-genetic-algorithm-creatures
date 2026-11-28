#!/usr/bin/env python3
"""
One batch of waypoint-based GA evolution.

build_population: constructs the initial creature list, seeding from a champion
                  genome (if available) to accumulate progress across batches.

run_waypoint_batch: runs num_generations of standard GA (crossover + mutation +
                    elitism) using get_waypoint_fitness and safe_select_parent,
                    writes per-generation elite CSVs, and returns a summary dict
                    for the driver to decide whether to update champion.csv.

The driver (evolve_driver.py) owns champion.csv — this module never writes to it.
"""

import os

import numpy as np

import creature
import genome
import population
import waypoint_config as cfg
import waypoint_sim

# I_JPAR is gene column 6 (matches genome.py).  genome_to_links computes
# parent_ind = int(gene[I_JPAR] * len(parent_names)).  If the value is exactly
# 1.0 (possible after np.clip or random initialisation) the index equals
# len(parent_names) and triggers an AssertionError.  We clamp every DNA array
# that passes through this module to prevent that, without touching genome.py.
_I_JPAR = 6


def _fix_parent_genes(dna):
    """Clamp I_JPAR column to [0, 0.9999] so parent_ind never reaches len(parents)."""
    arr = np.array(dna, dtype=float)
    if arr.ndim == 2 and arr.shape[1] > _I_JPAR:
        arr[:, _I_JPAR] = np.clip(arr[:, _I_JPAR], 0.0, 0.9999)
    return arr


# ----------------------------------------------------------------------- seeding

def build_population(pop_size, gene_count, champion_path,
                     seed_fraction=0.4, seed_noise=0.1):
    """
    Build a mixed population: champion-seeded copies + fresh random creatures.

    champion_path : path to existing champion genome CSV (may not exist yet)
    seed_fraction : fraction of pop to seed from champion when available
    seed_noise    : Gaussian noise std-dev added to seeded copies (0 = exact copy)
    """
    creatures = []
    champion_dna = None

    if champion_path and os.path.exists(champion_path):
        try:
            champion_dna = genome.Genome.from_csv(champion_path)
        except Exception:
            champion_dna = None

    if champion_dna is not None:
        dna_arr = _fix_parent_genes(champion_dna)
        n_seeded = max(1, round(pop_size * seed_fraction))

        # Slot 0: exact copy — ensures the champion's progress is never lost
        cr = creature.Creature(gene_count=1)
        cr.update_dna(dna_arr.copy())
        creatures.append(cr)

        # Remaining seeded slots: Gaussian-noised copies for local exploration
        for _ in range(n_seeded - 1):
            noisy = dna_arr + np.random.normal(0.0, seed_noise, dna_arr.shape)
            noisy = _fix_parent_genes(np.clip(noisy, 0.0, 1.0))
            cr = creature.Creature(gene_count=1)
            cr.update_dna(noisy)
            creatures.append(cr)

    # Fill the rest with fresh random creatures for diversity.
    # Also clamp parent genes here so random init never produces I_JPAR==1.0.
    while len(creatures) < pop_size:
        cr = creature.Creature(gene_count=gene_count)
        cr.update_dna(_fix_parent_genes(cr.dna))
        creatures.append(cr)

    return creatures


# ------------------------------------------------------------------- batch run

def run_waypoint_batch(
    batch_id,
    pop_size,
    num_generations,
    gene_count,
    mutation_rate,
    shrink_rate,
    grow_rate,
    motor_force,
    seed_fraction,
    seed_noise,
    champion_path,
    output_dir,
):
    """
    Run one batch of num_generations.

    Returns:
        dict with keys:
          best_fitness          (float)
          best_waypoints_reached (int, 0-2)
          best_closest_dist     (float)
          best_genome           (DNA array or None)
    """
    os.makedirs(output_dir, exist_ok=True)

    creatures = build_population(pop_size, gene_count, champion_path,
                                 seed_fraction, seed_noise)
    sim = waypoint_sim.WaypointSimulation(motor_force=motor_force)

    batch_best_fit = -1.0
    batch_best_wp = 0
    batch_best_dist = float('inf')
    batch_best_dna = None

    for generation in range(num_generations):
        # Evaluate all creatures
        for cr in creatures:
            sim.run_creature(cr)

        fits = [waypoint_sim.get_waypoint_fitness(cr) for cr in creatures]
        wps = [getattr(cr, 'num_waypoints_reached', 0) for cr in creatures]
        dists = [getattr(cr, 'closest_dist_to_next', float('inf')) for cr in creatures]

        best_idx = int(np.argmax(fits))
        gen_best_fit = fits[best_idx]
        gen_best_wp = wps[best_idx]
        gen_best_dist = dists[best_idx]

        # Track batch-level best by (waypoints, then fitness)
        if (gen_best_wp > batch_best_wp or
                (gen_best_wp == batch_best_wp and gen_best_fit > batch_best_fit)):
            batch_best_wp = gen_best_wp
            batch_best_fit = gen_best_fit
            batch_best_dist = gen_best_dist
            batch_best_dna = np.array(creatures[best_idx].dna)

        mean_fit = float(np.mean(fits))
        print(f"  B{batch_id:04d} G{generation:04d} | "
              f"force={motor_force:4.0f} | "
              f"best={gen_best_fit:7.3f}(WP{gen_best_wp}) | "
              f"mean={mean_fit:7.3f} | "
              f"distNext={gen_best_dist:6.2f}")

        # Save generation elite
        elite_path = os.path.join(output_dir, f"elite_gen_{generation:04d}.csv")
        genome.Genome.to_csv(creatures[best_idx].dna, elite_path)

        # Build next generation
        fit_map = population.Population.get_fitness_map(fits)
        new_creatures = []
        for _ in range(pop_size):
            i1 = waypoint_sim.safe_select_parent(fit_map)
            i2 = waypoint_sim.safe_select_parent(fit_map)
            dna = genome.Genome.crossover(creatures[i1].dna, creatures[i2].dna)
            dna = genome.Genome.point_mutate(dna, rate=mutation_rate, amount=0.25)
            dna = genome.Genome.shrink_mutate(dna, rate=shrink_rate)
            dna = genome.Genome.grow_mutate(dna, rate=grow_rate)
            dna = _fix_parent_genes(dna)  # prevent I_JPAR==1.0 → parent_ind OOB
            cr = creature.Creature(1)
            cr.update_dna(dna)
            new_creatures.append(cr)

        # Elitism: slot 0 always gets the best of this generation
        elite = creature.Creature(1)
        elite.update_dna(np.array(creatures[best_idx].dna))
        new_creatures[0] = elite

        creatures = new_creatures

    return {
        "best_fitness": batch_best_fit,
        "best_waypoints_reached": batch_best_wp,
        "best_closest_dist": batch_best_dist,
        "best_genome": batch_best_dna,
    }
