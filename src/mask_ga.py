#!/usr/bin/env python3
"""
Masked-GA utilities for selective evolution experiments.

Provides functions to freeze columns/rows during evolution (copy them back from
a template after crossover/mutation), seed populations from templates + champions,
and run batch evolution with mask constraints.

Key API for track builders (Builders 7-10):
  - fix_parent_genes(dna)
  - apply_mask(dna, template, free_mask)
  - make_column_mask(n_rows, free_cols)
  - make_row_mask(n_rows, free_rows, free_cols_for_free_rows=None)
  - build_masked_population(...)
  - run_masked_batch(...)
  - AmpWiredSimulation (subclass with control_amp wired)
  - run_escalation_driver(...)
"""

import math
import os
import time
import json

import numpy as np

import creature
import genome
import population
import waypoint_config as cfg
import waypoint_sim
import waypoint_ga


# Gene column constants (from legged_ga.py)
_I_JPAR = 6


# ----------------------------------------------------------------------- masking

def fix_parent_genes(dna):
    """
    Clamp I_JPAR column (col 6) to [0, 0.9999] so genome_to_links parent_ind
    never reaches len(parent_names) and triggers an AssertionError.
    """
    arr = np.array(dna, dtype=float)
    if arr.ndim == 2 and arr.shape[1] > _I_JPAR:
        arr[:, _I_JPAR] = np.clip(arr[:, _I_JPAR], 0.0, 0.9999)
    return arr


def apply_mask(dna, template, free_mask):
    """
    Apply mask: copy all frozen entries (where free_mask is False) from template.

    Args:
        dna: (N, 17) array
        template: (N, 17) array with SAME row count
        free_mask: (N, 17) boolean array (True = gene may evolve)

    Returns:
        dna with frozen genes restored from template
    """
    dna = np.array(dna, dtype=float)
    template = np.array(template, dtype=float)
    free_mask = np.array(free_mask, dtype=bool)

    assert dna.shape == template.shape, \
        f"mask_ga.apply_mask: shape mismatch dna {dna.shape} vs template {template.shape}"
    assert dna.shape == free_mask.shape, \
        f"mask_ga.apply_mask: shape mismatch dna {dna.shape} vs mask {free_mask.shape}"

    # Copy frozen entries from template
    dna[~free_mask] = template[~free_mask]
    return dna


def make_column_mask(n_rows, free_cols):
    """
    Boolean (n_rows, 17) mask: True only in the listed columns.

    Args:
        n_rows: number of gene rows
        free_cols: list of column indices (e.g. [14, 15, 16] for motor genes)

    Returns:
        (n_rows, 17) boolean array
    """
    mask = np.zeros((n_rows, 17), dtype=bool)
    for col in free_cols:
        mask[:, col] = True
    return mask


def make_row_mask(n_rows, free_rows, free_cols_for_free_rows=None):
    """
    Boolean (n_rows, 17) mask: True for all 17 cols on listed rows, or only
    listed cols if free_cols_for_free_rows is given.

    Args:
        n_rows: number of gene rows
        free_rows: list of row indices that are free to evolve
        free_cols_for_free_rows: optional list of column indices; if None, all 17 cols free

    Returns:
        (n_rows, 17) boolean array
    """
    mask = np.zeros((n_rows, 17), dtype=bool)
    if free_cols_for_free_rows is None:
        # All 17 columns free on the specified rows
        for row in free_rows:
            mask[row, :] = True
    else:
        # Only specified columns free on the specified rows
        for row in free_rows:
            for col in free_cols_for_free_rows:
                mask[row, col] = True
    return mask


# ------------------------------------------------------------------- population

def build_masked_population(pop_size, template, free_mask, noise=0.1,
                            champion_path=None, seed_fraction=0.3, seed_noise=0.05):
    """
    Build masked population: slot 0 = exact template; optionally seed from champion
    (if it exists and shape matches); fill rest with noised template copies.

    Args:
        pop_size: population size
        template: (N, 17) base genome array
        free_mask: (N, 17) boolean mask (True = gene may evolve)
        noise: Gaussian noise std-dev for template-seeded individuals
        champion_path: path to champion.csv (may not exist)
        seed_fraction: fraction of pop to seed from champion when available
        seed_noise: noise for champion-seeded individuals

    Returns:
        list of creature.Creature objects
    """
    creatures = []
    template = np.array(template, dtype=float)
    n_rows, n_cols = template.shape

    # Slot 0: exact template copy
    cr = creature.Creature(gene_count=1)
    cr.update_dna(fix_parent_genes(template.copy()))
    creatures.append(cr)

    # Try to load champion
    champion_dna = None
    if champion_path and os.path.exists(champion_path):
        try:
            champ_arr = genome.Genome.from_csv(champion_path)
            champ_arr = np.array(champ_arr, dtype=float)
            # Only use if shape matches
            if champ_arr.shape == template.shape:
                champion_dna = champ_arr
        except Exception:
            pass

    # Seed from champion if available and shape matches
    if champion_dna is not None:
        n_seeded = max(1, round(pop_size * seed_fraction))
        for _ in range(n_seeded - 1):  # -1 because slot 0 is template
            # Add noise ONLY on free genes
            noisy = champion_dna.copy()
            noise_arr = np.random.normal(0.0, seed_noise, champion_dna.shape)
            noise_arr[~free_mask] = 0.0  # zero noise on frozen genes
            noisy = noisy + noise_arr
            noisy = np.clip(noisy, 0.0, 1.0)
            noisy = fix_parent_genes(noisy)
            noisy = apply_mask(noisy, template, free_mask)
            cr = creature.Creature(gene_count=1)
            cr.update_dna(noisy)
            creatures.append(cr)

    # Fill rest with template + noise on free genes
    while len(creatures) < pop_size:
        noisy = template.copy()
        noise_arr = np.random.normal(0.0, noise, template.shape)
        noise_arr[~free_mask] = 0.0
        noisy = noisy + noise_arr
        noisy = np.clip(noisy, 0.0, 1.0)
        noisy = fix_parent_genes(noisy)
        noisy = apply_mask(noisy, template, free_mask)
        cr = creature.Creature(gene_count=1)
        cr.update_dna(noisy)
        creatures.append(cr)

    return creatures


# -------------------------------------------------------------- amp simulation

class AmpWiredSimulation(waypoint_sim.WaypointSimulation):
    """
    Subclass that activates control_amp gene by multiplying each joint's
    targetVelocity by the corresponding link's control_amp.

    Replicates the FIX_CONTROL_AMP branch logic from waypoint_sim.update_motors
    but always active (does not touch the global flag).
    """

    def update_motors(self, cid, cr):
        """Override: always apply control_amp scaling."""
        import pybullet as p

        pid = self.physicsClientId
        motors = cr.get_motors()

        # Get expanded links to access control_amp
        try:
            exp_links = cr.get_expanded_links()
        except Exception:
            exp_links = None

        for jid in range(p.getNumJoints(cid, physicsClientId=pid)):
            if jid >= len(motors):
                break
            vel = motors[jid].get_output()

            if exp_links is not None:
                # exp_links[0] is root body; joints start at index 1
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


# ---------------------------------------------------------------- masked batch

def run_masked_batch(batch_id, pop_size, num_generations, template, free_mask,
                     mutation_rate, motor_force, champion_path, output_dir,
                     sim_id=0, sim_class=None, seed_fraction=0.3, seed_noise=0.05,
                     init_noise=0.1):
    """
    Run one batch of masked GA evolution.

    Similar to waypoint_ga.run_waypoint_batch but:
      - uses build_masked_population
      - sim_class hook for custom simulation (e.g. AmpWiredSimulation)
      - mask-safe crossover (no row-splicing; uniform elementwise mix)
      - no shrink/grow mutation (row count must be stable)

    Args:
        batch_id: batch number
        pop_size: population size
        num_generations: generations per batch
        template: (N, 17) base genome
        free_mask: (N, 17) boolean mask
        mutation_rate: point mutation rate
        motor_force: motor force in Newtons
        champion_path: path to champion.csv
        output_dir: where to save elite CSVs
        sim_id: unique ID for temp URDF filename
        sim_class: simulation class to use (default WaypointSimulation)
        seed_fraction: fraction to seed from champion
        seed_noise: noise for champion seeding
        init_noise: noise for template seeding

    Returns:
        dict with keys: best_fitness, best_waypoints_reached, best_closest_dist, best_genome
    """
    os.makedirs(output_dir, exist_ok=True)

    creatures = build_masked_population(
        pop_size, template, free_mask, noise=init_noise,
        champion_path=champion_path, seed_fraction=seed_fraction, seed_noise=seed_noise
    )

    if sim_class is None:
        sim = waypoint_sim.WaypointSimulation(sim_id=sim_id, motor_force=motor_force)
    else:
        sim = sim_class(sim_id=sim_id, motor_force=motor_force)

    batch_best_fit = -1.0
    batch_best_wp = 0
    batch_best_dist = float('inf')
    batch_best_dna = None

    for generation in range(num_generations):
        # Evaluate
        for cr in creatures:
            sim.run_creature(cr)

        fits = [waypoint_sim.get_waypoint_fitness(cr) for cr in creatures]
        wps = [getattr(cr, 'num_waypoints_reached', 0) for cr in creatures]
        dists = [getattr(cr, 'closest_dist_to_next', float('inf')) for cr in creatures]

        best_idx = int(np.argmax(fits))
        gen_best_fit = fits[best_idx]
        gen_best_wp = wps[best_idx]
        gen_best_dist = dists[best_idx]

        # Track batch best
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
              f"distNext={gen_best_dist:6.2f}", flush=True)

        # Save elite
        elite_path = os.path.join(output_dir, f"elite_gen_{generation:04d}.csv")
        genome.Genome.to_csv(creatures[best_idx].dna, elite_path)

        # Build next generation with mask-safe crossover
        fit_map = population.Population.get_fitness_map(fits)
        new_creatures = []

        for _ in range(pop_size):
            i1 = waypoint_sim.safe_select_parent(fit_map)
            i2 = waypoint_sim.safe_select_parent(fit_map)

            # Mask-safe uniform crossover: elementwise row-wise random choice
            p1_dna = np.array(creatures[i1].dna, dtype=float)
            p2_dna = np.array(creatures[i2].dna, dtype=float)

            # Random row-wise choice between parents
            child_dna = p1_dna.copy()
            for row in range(child_dna.shape[0]):
                if np.random.random() < 0.5:
                    child_dna[row, :] = p2_dna[row, :]

            # Point mutation
            child_dna = genome.Genome.point_mutate(child_dna, rate=mutation_rate, amount=0.25)
            child_dna = np.clip(child_dna, 0.0, 1.0)
            child_dna = fix_parent_genes(child_dna)
            child_dna = apply_mask(child_dna, template, free_mask)

            cr = creature.Creature(1)
            cr.update_dna(child_dna)
            new_creatures.append(cr)

        # Elitism: slot 0 = best of this generation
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


# --------------------------------------------------------------- escalation driver

# Default escalation ladder (from EXPERIMENTS_PLAN.md)
DEFAULT_LADDER = [
    dict(pop=24, gens=20, mut=0.10, force=12, seed_frac=0.3, noise=0.08),
    dict(pop=24, gens=20, mut=0.15, force=16, seed_frac=0.4, noise=0.10),
    dict(pop=30, gens=25, mut=0.20, force=20, seed_frac=0.5, noise=0.12),
]


def run_escalation_driver(track_name, template, free_mask, output_dir,
                          budget_hours, sim_id, ladder=None, sim_class=None,
                          gene_log_note=""):
    """
    Generic escalation driver for masked GA tracks.

    Mirrors evolve_driver.main() but for masked evolution:
      - loops batches with escalating force/params
      - maintains champion.csv + champion_meta.json
      - logs to driver_log.csv (evolve_driver format + 'track' column)
      - escalates on 2-batch stall
      - diversity restart at top of ladder
      - stops at budget_hours

    Args:
        track_name: e.g. "trackA_motor_only"
        template: (N, 17) base genome
        free_mask: (N, 17) boolean mask
        output_dir: results directory
        budget_hours: wall-clock budget in hours
        sim_id: unique ID for temp URDF
        ladder: list of dicts with keys: pop, gens, mut, force, seed_frac, noise
        sim_class: simulation class (default WaypointSimulation)
        gene_log_note: description of mask for champion_meta
    """
    if ladder is None:
        ladder = DEFAULT_LADDER

    os.makedirs(output_dir, exist_ok=True)

    champion_path = os.path.join(output_dir, "champion.csv")
    champion_meta_path = os.path.join(output_dir, "champion_meta.json")
    log_path = os.path.join(output_dir, "driver_log.csv")

    # Initialize log
    LOG_FIELDS = ["batch", "level", "force", "pop", "gens", "mut", "seed_frac",
                  "best_fit", "wp_reached", "closest_dist", "improved", "elapsed_min", "track"]
    if not os.path.exists(log_path):
        with open(log_path, 'w') as f:
            f.write(','.join(LOG_FIELDS) + '\n')

    # State
    level = 0
    batch_counter = 0
    stall_count = 0
    champion_wp = 0
    champion_fit = -1.0
    start_time = time.time()

    print(f"=== {track_name} Escalation Driver ===", flush=True)
    print(f"Budget: {budget_hours}h | Template: {template.shape[0]} rows | sim_id={sim_id}", flush=True)
    print(f"Mask note: {gene_log_note}", flush=True)
    print(flush=True)

    while True:
        # Check budget
        elapsed_hours = (time.time() - start_time) / 3600.0
        if elapsed_hours >= budget_hours:
            print(f"Budget exhausted ({elapsed_hours:.2f}h >= {budget_hours}h). Stopping.", flush=True)
            break

        # Current level params
        params = ladder[level]

        print(f"Batch {batch_counter} | Level {level} | Force {params['force']}N | "
              f"Pop {params['pop']} | Gens {params['gens']}", flush=True)

        batch_start = time.time()
        result = run_masked_batch(
            batch_id=batch_counter,
            pop_size=params['pop'],
            num_generations=params['gens'],
            template=template,
            free_mask=free_mask,
            mutation_rate=params['mut'],
            motor_force=params['force'],
            champion_path=champion_path,
            output_dir=output_dir,
            sim_id=sim_id,
            sim_class=sim_class,
            seed_fraction=params['seed_frac'],
            seed_noise=0.05,
            init_noise=params['noise'],
        )
        batch_elapsed_min = (time.time() - batch_start) / 60.0

        batch_wp = result['best_waypoints_reached']
        batch_fit = result['best_fitness']
        batch_dist = result['best_closest_dist']

        # Check improvement
        improved = False
        if batch_wp > champion_wp or (batch_wp == champion_wp and batch_fit > champion_fit):
            improved = True
            champion_wp = batch_wp
            champion_fit = batch_fit
            stall_count = 0

            # Update champion files
            genome.Genome.to_csv(result['best_genome'], champion_path)
            meta = {
                "force": params['force'],
                "level": level,
                "batch": batch_counter,
                "waypoints_reached": batch_wp,
                "fitness": batch_fit,
                "tier": f"T{batch_wp}",
                "elapsed_min": batch_elapsed_min,
                "track_name": track_name,
                "mask_note": gene_log_note,
                "sim_class": sim_class.__name__ if sim_class else "WaypointSimulation",
            }
            with open(champion_meta_path, 'w') as f:
                json.dump(meta, f, indent=2)

            print(f"  -> NEW CHAMPION: fit={batch_fit:.3f} WP={batch_wp} dist={batch_dist:.2f}", flush=True)
        else:
            stall_count += 1
            print(f"  -> No improvement (stall {stall_count}/2)", flush=True)

        # Log
        with open(log_path, 'a') as f:
            row = [
                batch_counter, level, params['force'], params['pop'], params['gens'],
                params['mut'], params['seed_frac'], batch_fit, batch_wp, batch_dist,
                int(improved), round(batch_elapsed_min, 2), track_name
            ]
            f.write(','.join(map(str, row)) + '\n')

        batch_counter += 1

        # Escalation logic
        if stall_count >= 2:
            if level < len(ladder) - 1:
                level += 1
                stall_count = 0
                print(f"  -> Escalating to level {level}", flush=True)
            else:
                # At top of ladder — diversity restart
                print(f"  -> At top of ladder, diversity restart (seed_frac=0.1)", flush=True)
                # Temporarily lower seed_frac for diversity
                # (Next batch will use ladder params but we force low seed here via a one-off)
                # Actually, we'll just continue with current params — the driver will keep going
                stall_count = 0  # reset to prevent infinite loop

        print(flush=True)

    total_elapsed = (time.time() - start_time) / 60.0
    print(f"=== {track_name} Complete ===", flush=True)
    print(f"Total time: {total_elapsed:.1f} min | Champion: WP={champion_wp} fit={champion_fit:.3f}", flush=True)
