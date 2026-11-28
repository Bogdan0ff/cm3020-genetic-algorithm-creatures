#!/usr/bin/env python3
"""
Landscape Variation GA

Runs the mountain climbing GA on one of four terrain variants:
  default  - original gaussian_pyramid terrain
  steep    - tall narrow peak (sigma=1.8, height=9)
  gradual  - wide gentle slope (sigma=5.5, height=3.5)
  rough    - moderate height with noise bumps (sigma=3.0, noise_factor=2.5)

Usage:
    python landscape_ga.py --landscape steep --pop_size 10 --generations 10
"""

import argparse
import os
import sys

import mountain_ga

LANDSCAPE_URDFS = {
    "default": "gaussian_pyramid.urdf",
    "steep":   "mountain_steep.urdf",
    "gradual": "mountain_gradual.urdf",
    "rough":   "mountain_rough.urdf",
}


class LandscapeSimulation(mountain_ga.MountainSimulation):
    """MountainSimulation that loads a configurable terrain URDF."""

    def __init__(self, landscape="default", sim_id=0):
        super().__init__(sim_id)
        if landscape not in LANDSCAPE_URDFS:
            raise ValueError(f"Unknown landscape '{landscape}'. Choose from: {list(LANDSCAPE_URDFS)}")
        self.landscape_urdf = LANDSCAPE_URDFS[landscape]

    def _load_mountain(self, pid):
        import pybullet as p
        shapes_path = os.path.join(os.path.dirname(__file__), "shapes")
        p.setAdditionalSearchPath(shapes_path, physicsClientId=pid)
        mountain_id = p.loadURDF(
            self.landscape_urdf,
            [0, 0, -1],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=1,
            physicsClientId=pid,
        )
        return mountain_id


def run_landscape_ga(landscape="default", pop_size=10, num_generations=10,
                     gene_count=3, output_dir=None):
    import numpy as np
    import population
    import genome
    import creature

    if output_dir is None:
        output_dir = os.path.join("results", f"landscape_{landscape}")
    os.makedirs(output_dir, exist_ok=True)

    pop = population.Population(pop_size=pop_size, gene_count=gene_count)
    sim = LandscapeSimulation(landscape=landscape)

    print(f"Landscape GA: terrain='{landscape}', pop={pop_size}, gens={num_generations}")

    for generation in range(num_generations):
        for cr in pop.creatures:
            sim.run_creature(cr, iterations=2400)

        fits = [mountain_ga.get_mountain_fitness(cr) for cr in pop.creatures]
        print(f"Gen {generation:4d} | Best: {np.max(fits):6.3f} | Mean: {np.mean(fits):6.3f}")

        fit_map = population.Population.get_fitness_map(fits)
        new_creatures = []
        for _ in range(len(pop.creatures)):
            p1 = pop.creatures[population.Population.select_parent(fit_map)]
            p2 = pop.creatures[population.Population.select_parent(fit_map)]
            dna = genome.Genome.crossover(p1.dna, p2.dna)
            dna = genome.Genome.point_mutate(dna, rate=0.1, amount=0.25)
            dna = genome.Genome.shrink_mutate(dna, rate=0.25)
            dna = genome.Genome.grow_mutate(dna, rate=0.1)
            cr = creature.Creature(1)
            cr.update_dna(dna)
            new_creatures.append(cr)

        max_fit = np.max(fits)
        for cr in pop.creatures:
            if mountain_ga.get_mountain_fitness(cr) == max_fit:
                elite = creature.Creature(1)
                elite.update_dna(cr.dna)
                new_creatures[0] = elite
                genome.Genome.to_csv(cr.dna, os.path.join(output_dir, f"elite_gen_{generation:04d}.csv"))
                break

        pop.creatures = new_creatures

    print(f"\nDone. Results in {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Mountain GA with selectable terrain")
    parser.add_argument("--landscape", choices=list(LANDSCAPE_URDFS), default="default")
    parser.add_argument("--pop_size", type=int, default=10)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--gene_count", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()
    run_landscape_ga(
        landscape=args.landscape,
        pop_size=args.pop_size,
        num_generations=args.generations,
        gene_count=args.gene_count,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
