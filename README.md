# Genetic algorithm for evolving PyBullet creatures (CM3020 Artificial Intelligence)

University of London (BSc Computer Science, Machine Learning and AI) coursework for module CM3020. It is submitted, assessed work published as a portfolio piece. If you are a current student, please do not copy it.

The task: extend a provided PyBullet genetic algorithm so that creatures evolve to climb a mountain, then run and analyse experiments.

## What is in this repository

Only the files I wrote for the coursework, in `src/`:

- Mountain, waypoint and sensory simulations and GA drivers: `mountain_ga.py`, `waypoint_sim.py`, `waypoint_ga.py`, `waypoint_config.py`, `sensory_ga.py`, `landscape_ga.py`, `legged_ga.py`, `motor_ga.py`, `partial_body_ga.py`, `mask_ga.py`
- Creature shape extensions: `creature_shapes.py`, `shapes_demo_ga.py`
- Experiment tooling: `experiment_runner.py`, `evolve_driver.py`, `track_a_motor_only.py` to `track_d_hybrid.py`, `visualize_results.py`, `verify_champion.py`, `generate_landscapes.py`, viewers
- Tests for my own modules: `test_mountain_ga.py`, `test_creature_shapes.py`
- Landscape meshes I generated (`src/shapes/`) and a small set of result files and plots (`src/results/`)

## Not my work, and not included

The module provided the base codebase: `starter.py`, `genome.py`, `creature.py`, `population.py`, `simulation.py`, `cw-envt.py`, `prepare_shapes.py`, `motor_test.py`, `offline_from_csv.py`, `realtime_from_csv.py`, the provided `test_*.py` files for them, and the Gaussian pyramid mountain mesh. The genome encoding (17 values per link) is also from the starter code. These are University of London module material, so I have not redistributed them. **The code here will not run on its own**: copy the provided starter files and `shapes/gaussian_pyramid.*` from the module into `src/` first.

## Stack

Python 3, PyBullet, NumPy, Matplotlib.

## How to run (after adding the starter files)

```bash
pip install pybullet numpy matplotlib
cd src
python mountain_ga.py --pop_size 10 --generations 10
```

See `src/MOUNTAIN_GA_README.md` and `src/ADVANCED_GA_README.md` for options. Outputs are written to `src/results/`.

## Results and honest caveats

- The staged waypoint fitness (three ordered checkpoints with proximity shaping and an airborne penalty) was designed to stop creatures from "flying". Four encoding tracks were compared (motor-only, selective legs, body templates, hybrid).
- The best champions (fitness 215.0, tracks B and C) reached **2 of the 3 waypoints** (see `waypoints_reached` in `src/results/waypoint_track*/champion_meta.json`). My own `verify_champion.py` flagged them as low-contact leaps or hops, not walking. So these are not clean climbs and I do not claim that creatures reliably traverse the mountain.
- The four basic hyperparameter runs (`src/results/experiment_summary.csv`) are tiny (population 5 to 10, 10 generations) and all ended near fitness 5.0, so differences between them are noise-level.
- Each track was run once; there are no repeats or statistics, so the comparison between encodings is indicative only.
- No reinforcement learning or deep learning is used.
- Much of the code was written with AI coding assistants; the `*_README.md` files still mention that. I reviewed the work.
