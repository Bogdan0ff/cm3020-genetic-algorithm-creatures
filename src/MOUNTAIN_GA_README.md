# Mountain GA - Mountain Climbing Genetic Algorithm

## Overview

`mountain_ga.py` is the main entry point for evolving creatures to climb a mountain terrain using genetic algorithms and PyBullet physics simulation.

## Features

- **Mountain Environment**: Loads Gaussian pyramid terrain from `shapes/gaussian_pyramid.urdf`
- **Height-Based Fitness**: Creatures are rewarded for achieving maximum Z-coordinate (altitude)
- **Anti-Flying Penalty**: Creatures that lose ground contact for >100 consecutive steps get 0.5× fitness multiplier
- **Elitism**: Best creature from each generation is preserved and saved to CSV
- **Configurable Parameters**: Population size, generation count, gene count, output directory

## Requirements

- Python 3.x
- PyBullet
- NumPy
- All starter code modules (genome, creature, population, simulation)

## Usage

### Basic Usage

Run with default settings (10 creatures, 10 generations):

```bash
python mountain_ga.py
```

### Custom Parameters

```bash
python mountain_ga.py --pop_size 20 --generations 100 --gene_count 5 --output_dir my_results
```

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--pop_size` | int | 10 | Population size |
| `--generations` | int | 10 | Number of generations to evolve |
| `--gene_count` | int | 3 | Initial gene count per creature |
| `--output_dir` | str | results | Directory to save elite creature genomes |

## Output

The script outputs:

1. **Console output**: Generation-by-generation statistics
   - Generation number
   - Best fitness (height achieved)
   - Mean fitness
   - Standard deviation
   - Average and max link counts

2. **CSV files**: Elite creature genome saved each generation
   - Format: `elite_gen_NNNN.csv`
   - Location: `<output_dir>/`
   - Can be visualized with `realtime_from_csv.py` or `offline_from_csv.py`

### Example Console Output

```
Starting GA with pop_size=10, generations=10
Gene count=3

Gen    0 | Best:  3.245 | Mean:  1.823 | Std:  0.521 | Links: 4.2/7
Gen    1 | Best:  4.102 | Mean:  2.341 | Std:  0.689 | Links: 5.1/9
Gen    2 | Best:  5.678 | Mean:  3.012 | Std:  0.834 | Links: 5.8/11
...

GA complete!
Elite creatures saved to results/
```

## How It Works

### 1. Mountain Environment

The simulation environment consists of:
- **Arena**: 20x20 unit enclosed space with walls
- **Mountain**: Gaussian pyramid loaded from URDF at position (0, 0, -1)
- **Spawn point**: Creatures spawn at (0, 0, 10) and fall onto the mountain

### 2. Fitness Function

```python
fitness = max_height_achieved
if consecutive_airborne_steps > 100:
    fitness *= 0.5  # Anti-flying penalty
```

- **Primary metric**: Maximum Z-coordinate reached during 2400-step simulation (10 seconds)
- **Ground contact check**: Uses PyBullet `getContactPoints()` to detect contact
- **Penalty threshold**: 100 consecutive steps airborne (~0.4 seconds)

### 3. Genetic Algorithm

The GA follows this loop:

1. **Initialize**: Create random population
2. **Evaluate**: Run each creature in mountain environment, calculate fitness
3. **Select**: Use fitness-proportionate (roulette wheel) selection to choose parents
4. **Crossover**: Combine parent genomes at random crossover points
5. **Mutate**: Apply point mutation (10%), shrink mutation (25%), grow mutation (10%)
6. **Elitism**: Preserve best creature in next generation
7. **Repeat**: Go to step 2

### 4. Genome Encoding

Each creature is encoded as a genome of genes, where each gene (17 values) specifies:
- Link shape, length, radius, mass
- Joint type, parent, axis, origin (position and rotation)
- Motor waveform, amplitude, frequency

Creatures can have variable numbers of links (genes) due to grow/shrink mutations.

## Testing

A test script is provided to verify the implementation:

```bash
python test_mountain_ga.py
```

This runs a minimal GA (2 creatures, 2 generations) and checks:
- Mountain environment loads correctly
- Creatures simulate without errors
- Fitness calculation works
- CSV output is created
- Anti-flying penalty logic is correct

## Viewing Results

To visualize an evolved creature:

```bash
python realtime_from_csv.py results/elite_gen_0099.csv
```

This loads the creature genome and displays it climbing the mountain in PyBullet GUI mode.

## Architecture

### MountainSimulation Class

Extends `simulation.Simulation` to load mountain environment:

```python
class MountainSimulation(simulation.Simulation):
    def run_creature(self, cr, iterations=2400):
        # Setup mountain environment
        # Run physics simulation
        # Track max height and ground contact
```

### Key Functions

- `get_mountain_fitness(cr)`: Calculate fitness from creature's performance
- `run_ga(...)`: Main GA loop
- `main()`: Command-line interface

## Platform Notes

- **Headless mode**: Uses `p.DIRECT` (no GUI) for fast training
- **Apple Silicon**: Tested on M2 Pro, single-threaded only (no ThreadedSim)
- **File caching**: Disabled to prevent URDF caching issues

## Troubleshooting

### "Cannot find gaussian_pyramid.urdf"

Ensure you're running the script from the `src/` directory, or that `shapes/` is in the correct location relative to the script.

### Creatures don't improve

Try:
- Increase population size: `--pop_size 20`
- Increase generations: `--generations 100`
- Adjust mutation rates in the code
- Check if creatures are just falling off the mountain (visualize with `realtime_from_csv.py`)

### PyBullet crashes

- Make sure you're using PyBullet in DIRECT mode (no GUI)
- Close any other PyBullet connections
- Restart Python interpreter

## Next Steps

After running `mountain_ga.py`, proceed to:
1. **Experiment framework** (Builder-2): Run systematic experiments with different parameters
2. **Visualization** (Builder-2): Generate graphs of fitness over generations
3. **Advanced encoding** (Builder-3): Experiment with fixed-body evolution, partial evolution, etc.

## References

- Based on starter code from CM3020 Artificial Intelligence coursework
- Reference implementation: `test_ga_no_threads.py`
- Mountain environment: `cw-envt.py`
