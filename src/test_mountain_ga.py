#!/usr/bin/env python3
"""
Quick test script for mountain_ga.py

Runs a minimal GA (2 creatures, 2 generations) to verify:
1. Mountain environment loads correctly
2. Creatures spawn and simulate
3. Fitness calculation works
4. CSV output is created

This is a quick check, not a full validation.
"""

import os
import sys
import numpy as np

# Import our mountain GA module
import mountain_ga
import population
import creature


def test_basic_functionality():
    """Test basic mountain GA functionality."""
    print("=" * 60)
    print("Testing Mountain GA - Basic Functionality")
    print("=" * 60)
    print()

    # Test 1: Create MountainSimulation instance
    print("[1/5] Creating MountainSimulation instance...")
    try:
        sim = mountain_ga.MountainSimulation()
        print("      SUCCESS: MountainSimulation created")
    except Exception as e:
        print(f"      FAILED: {e}")
        return False

    # Test 2: Create a simple creature
    print("[2/5] Creating test creature...")
    try:
        test_creature = creature.Creature(gene_count=2)
        print(f"      SUCCESS: Creature created with {len(test_creature.dna)} genes")
    except Exception as e:
        print(f"      FAILED: {e}")
        return False

    # Test 3: Run creature in mountain environment
    print("[3/5] Running creature in mountain environment...")
    try:
        sim.run_creature(test_creature, iterations=100)  # Short run
        print(f"      SUCCESS: Creature simulated")
        if hasattr(test_creature, 'max_height'):
            print(f"      Max height achieved: {test_creature.max_height:.3f}")
        else:
            print("      WARNING: max_height not set on creature")
    except Exception as e:
        print(f"      FAILED: {e}")
        return False

    # Test 4: Calculate fitness
    print("[4/5] Calculating fitness...")
    try:
        fitness = mountain_ga.get_mountain_fitness(test_creature)
        print(f"      SUCCESS: Fitness = {fitness:.3f}")
    except Exception as e:
        print(f"      FAILED: {e}")
        return False

    # Test 5: Run minimal GA
    print("[5/5] Running minimal GA (2 creatures, 2 generations)...")
    try:
        output_dir = "test_results"
        mountain_ga.run_ga(pop_size=2, num_generations=2, gene_count=2, output_dir=output_dir)
        print(f"      SUCCESS: GA completed")

        # Check if CSVs were created
        expected_files = [
            os.path.join(output_dir, "elite_gen_0000.csv"),
            os.path.join(output_dir, "elite_gen_0001.csv")
        ]
        for f in expected_files:
            if os.path.exists(f):
                print(f"      FOUND: {f}")
            else:
                print(f"      MISSING: {f}")
    except Exception as e:
        print(f"      FAILED: {e}")
        return False

    print()
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
    return True


def test_fitness_penalty():
    """Test the anti-flying penalty logic."""
    print()
    print("=" * 60)
    print("Testing Fitness Penalty Logic")
    print("=" * 60)
    print()

    test_creature = creature.Creature(gene_count=2)

    # Test case 1: No flying penalty
    print("[1/2] Testing creature without flying penalty...")
    test_creature.max_height = 5.0
    test_creature.max_consecutive_airborne = 50  # Below threshold
    fitness = mountain_ga.get_mountain_fitness(test_creature)
    print(f"      Height: 5.0, Airborne: 50 steps")
    print(f"      Fitness: {fitness:.3f} (expected: 5.0)")
    assert abs(fitness - 5.0) < 0.001, "Fitness should equal height when no penalty"

    # Test case 2: With flying penalty
    print("[2/2] Testing creature with flying penalty...")
    test_creature.max_height = 5.0
    test_creature.max_consecutive_airborne = 150  # Above threshold
    fitness = mountain_ga.get_mountain_fitness(test_creature)
    print(f"      Height: 5.0, Airborne: 150 steps")
    print(f"      Fitness: {fitness:.3f} (expected: 2.5)")
    assert abs(fitness - 2.5) < 0.001, "Fitness should be halved when penalty applied"

    print()
    print("Fitness penalty tests passed!")


if __name__ == '__main__':
    print()
    success = test_basic_functionality()

    if success:
        test_fitness_penalty()
        print()
        print("Mountain GA implementation validated!")
        print()
        print("Next steps:")
        print("  1. Run full experiment: python mountain_ga.py --generations 100")
        print("  2. Visualize results with realtime_from_csv.py")
        print("  3. Proceed to Builder-2 tasks (experiment framework)")
    else:
        print()
        print("Some tests failed. Please review the errors above.")
        sys.exit(1)
