#!/usr/bin/env python3
"""
Legged Mountain GA

Seeds the population with a hand-crafted quadruped template so evolution
starts from a creature that can actually walk, rather than a random blob.

Template body plan (6 genes):
  Gene 0 — root body:  thick horizontal cylinder, no joint motion
  Gene 1 — front legs: 2 copies (recurrence=1), X-axis joints, max amplitude
  Gene 2 — back legs:  2 copies, same but opposite phase offset
  Gene 3 — lower leg:  foot segment hanging below each upper leg
  Gene 4 — spine ext:  optional forward body extension for balance
  Gene 5 — tail:       rear stabiliser

Each creature in the initial population is a noisy copy of this template,
giving evolution a legged starting point while still allowing diversity.

Usage:
    python3 legged_ga.py --pop_size 20 --generations 50 --output_dir results/legged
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


# ---------------------------------------------------------------------------
# Gene spec index constants (matches genome.Genome.get_gene_spec() order)
# ---------------------------------------------------------------------------
I_SHAPE  = 0
I_LEN    = 1
I_RAD    = 2
I_RECUR  = 3
I_MASS   = 4
I_JTYPE  = 5
I_JPAR   = 6
I_JAXIS  = 7
I_RPY1   = 8   # scaled by 2*pi; multiplied by sibling_ind inside expandLinks
I_RPY2   = 9
I_RPY3   = 10
I_XYZ1   = 11
I_XYZ2   = 12
I_XYZ3   = 13
I_WFORM  = 14  # <0.5 = pulse, >=0.5 = sine
I_AMP    = 15  # scaled by 0.25 → max motor velocity = 0.25
I_FREQ   = 16


def _gene(length, radius, recur, parent, axis,
          rpy1, rpy2, rpy3, xyz1, xyz2, xyz3,
          waveform, amp, freq, mass=0.5):
    """Build a single gene array from human-readable parameters (all 0-1)."""
    g = np.zeros(17)
    g[I_SHAPE] = 0.5
    g[I_LEN]   = length    # scaled ×2  → actual length = length*2
    g[I_RAD]   = radius    # scaled ×1
    g[I_RECUR] = recur     # scaled ×3  → recurrences = recur*3
    g[I_MASS]  = mass
    g[I_JTYPE] = 0.9       # always revolute
    g[I_JPAR]  = parent    # scaled × num_parents → parent index
    g[I_JAXIS] = axis      # 0-0.33=X, 0.34-0.66=Y, 0.67-1.0=Z
    g[I_RPY1]  = rpy1      # scaled ×2pi, then ×sibling_ind
    g[I_RPY2]  = rpy2
    g[I_RPY3]  = rpy3
    g[I_XYZ1]  = xyz1
    g[I_XYZ2]  = xyz2
    g[I_XYZ3]  = xyz3
    g[I_WFORM] = waveform  # 0.9 = sine
    g[I_AMP]   = amp       # 1.0 → 0.25 motor velocity (maximum)
    g[I_FREQ]  = freq
    return g


# ---------------------------------------------------------------------------
# Quadruped template
# ---------------------------------------------------------------------------
# rpy1 is multiplied by sibling_ind (1, 2, 3 …) inside expandLinks, so the
# two copies of the same leg gene land at different angular positions around
# the body — effectively creating bilateral symmetry.
#
# Strategy:
#  - Upper legs attach at body sides (xyz offset), swing on X-axis (forward/back)
#  - Lower legs hang down from upper legs, adding reach and ground contact
#  - High amplitude (1.0 → 0.25 m/s) and moderate frequency for strong motion
# ---------------------------------------------------------------------------

QUADRUPED_TEMPLATE = np.array([
    # Gene 0 — body (root link): wide, flat, heavy; no useful joint (it's the root)
    _gene(length=0.30, radius=0.30, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.0,
          waveform=0.9, amp=0.0, freq=0.1,
          mass=0.9),

    # Gene 1 — front upper legs: 2 copies (recur=0.34→1+1=2), attach to root,
    #   X-axis revolute, offset sideways (xyz1=0.45) and slightly forward (xyz2=0.2),
    #   rpy1=0.15 → 0.15*2pi≈0.94 rad per sibling → legs splay at ~54° and ~108°
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.0,
          xyz1=0.45, xyz2=0.20, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 2 — back upper legs: 2 copies, same geometry but backward (xyz2=-0.2),
    #   rpy1=0.15 so they splay symmetrically; phase offset via rpy3=0.5 (anti-phase)
    _gene(length=0.20, radius=0.07, recur=0.34,
          parent=0.0, axis=0.1,
          rpy1=0.15, rpy2=0.0, rpy3=0.5,
          xyz1=0.45, xyz2=-0.20, xyz3=0.0,
          waveform=0.9, amp=1.0, freq=0.55),

    # Gene 3 — lower leg / foot: hangs below each upper leg (xyz3=-0.3 downward),
    #   no recurrence (one lower per upper), Y-axis joint for ankle flex
    _gene(length=0.22, radius=0.05, recur=0.0,
          parent=0.0, axis=0.4,
          rpy1=0.08, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.0, xyz3=0.30,
          waveform=0.9, amp=1.0, freq=0.70),

    # Gene 4 — forward spine: extends body length slightly for stability
    _gene(length=0.20, radius=0.15, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=0.35, xyz3=0.0,
          waveform=0.9, amp=0.3, freq=0.3),

    # Gene 5 — tail / rear stabiliser
    _gene(length=0.18, radius=0.10, recur=0.0,
          parent=0.0, axis=0.1,
          rpy1=0.0, rpy2=0.0, rpy3=0.0,
          xyz1=0.0, xyz2=-0.35, xyz3=0.0,
          waveform=0.9, amp=0.2, freq=0.3),
])


def make_seeded_population(pop_size, noise=0.15):
    """
    Create a population of SensoryCreature-like Creature objects seeded from
    the quadruped template. Each individual is a noisy copy of the template.
    """
    creatures = []
    for _ in range(pop_size):
        cr = creature.Creature(gene_count=1)
        # Start from template, add Gaussian noise, clip to [0, 1]
        noisy = QUADRUPED_TEMPLATE + np.random.normal(0, noise, QUADRUPED_TEMPLATE.shape)
        noisy = np.clip(noisy, 0.0, 1.0)
        cr.update_dna(noisy)
        creatures.append(cr)
    return creatures


def run_legged_ga(pop_size=20, num_generations=50, output_dir="results/legged",
                  seed_noise=0.15):
    os.makedirs(output_dir, exist_ok=True)

    creatures = make_seeded_population(pop_size, noise=seed_noise)
    sim = mountain_ga.MountainSimulation()

    print(f"Legged GA  |  pop={pop_size}  gens={num_generations}  "
          f"template=quadruped ({len(QUADRUPED_TEMPLATE)} genes)")
    print()

    for generation in range(num_generations):
        for cr in creatures:
            sim.run_creature(cr, iterations=2400)

        fits = [mountain_ga.get_mountain_fitness(cr) for cr in creatures]
        links = [len(cr.get_expanded_links()) for cr in creatures]

        print(f"Gen {generation:4d} | "
              f"Best: {max(fits):6.3f} | "
              f"Mean: {np.mean(fits):6.3f} | "
              f"Std:  {np.std(fits):6.3f} | "
              f"Links: {np.mean(links):.1f}")

        fit_map = population.Population.get_fitness_map(fits)
        new_creatures = []

        for _ in range(pop_size):
            p1 = creatures[population.Population.select_parent(fit_map)]
            p2 = creatures[population.Population.select_parent(fit_map)]
            dna = genome.Genome.crossover(p1.dna, p2.dna)
            dna = genome.Genome.point_mutate(dna, rate=0.1, amount=0.25)
            dna = genome.Genome.shrink_mutate(dna, rate=0.1)   # lower shrink to keep legs
            dna = genome.Genome.grow_mutate(dna, rate=0.1)
            child = creature.Creature(1)
            child.update_dna(dna)
            new_creatures.append(child)

        # Elitism: preserve best
        best_fit = max(fits)
        for cr in creatures:
            if mountain_ga.get_mountain_fitness(cr) == best_fit:
                elite = creature.Creature(1)
                elite.update_dna(cr.dna)
                new_creatures[0] = elite
                genome.Genome.to_csv(
                    cr.dna,
                    os.path.join(output_dir, f"elite_gen_{generation:04d}.csv")
                )
                break

        creatures = new_creatures

    print(f"\nDone. Elites saved to {output_dir}/")
    print(f"Visualise best: python3 mountain_viewer.py "
          f"{output_dir}/elite_gen_{num_generations-1:04d}.csv")


def main():
    parser = argparse.ArgumentParser(
        description="Evolve legged creatures to climb a mountain (seeded from quadruped template)"
    )
    parser.add_argument("--pop_size",   type=int,   default=20)
    parser.add_argument("--generations",type=int,   default=50)
    parser.add_argument("--output_dir", type=str,   default="results/legged")
    parser.add_argument("--noise",      type=float, default=0.15,
                        help="Gaussian noise applied to template for initial diversity (default 0.15)")
    args = parser.parse_args()
    run_legged_ga(
        pop_size=args.pop_size,
        num_generations=args.generations,
        output_dir=args.output_dir,
        seed_noise=args.noise,
    )


if __name__ == "__main__":
    main()
