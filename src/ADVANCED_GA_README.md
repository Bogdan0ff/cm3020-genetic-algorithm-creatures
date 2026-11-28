# Advanced Genetic Algorithm Variants

This directory contains three advanced GA variants for the mountain-climbing creature evolution project, implementing different evolution strategies.

## Overview

| Script | Description | What Evolves | What's Fixed |
|--------|-------------|--------------|--------------|
| `motor_ga.py` | Motor-only evolution | Motor parameters only | Entire body structure |
| `partial_body_ga.py` | Partial body evolution | All limbs + motors | Root link (torso) |
| `shapes_demo_ga.py` | Alternative shapes | Everything including shape | Nothing |

## Gene Structure Reference

Each link has 17 genes (indices 0-16):

```
Body genes (0-13):
  0:  link-shape        - Shape type (cylinder/box/sphere)
  1:  link-length       - Length of link
  2:  link-radius       - Radius/size of link
  3:  link-recurrence   - Number of times to repeat this link
  4:  link-mass         - Mass multiplier
  5:  joint-type        - Type of joint
  6:  joint-parent      - Which parent link to attach to
  7:  joint-axis-xyz    - Joint rotation axis
  8:  joint-origin-rpy-1 - Joint orientation (roll)
  9:  joint-origin-rpy-2 - Joint orientation (pitch)
  10: joint-origin-rpy-3 - Joint orientation (yaw)
  11: joint-origin-xyz-1 - Joint position (x)
  12: joint-origin-xyz-2 - Joint position (y)
  13: joint-origin-xyz-3 - Joint position (z)

Motor genes (14-16):
  14: control-waveform  - Motor waveform type (pulse/sine)
  15: control-amp       - Motor amplitude
  16: control-freq      - Motor frequency
```

---

## 1. Motor-Only Evolution (`motor_ga.py`)

### Concept
All creatures share the same fixed body structure, only motor control parameters evolve.

### What This Tests
- Can optimal motor control compensate for suboptimal body structure?
- How important is body morphology vs. motor control?
- Convergence speed when search space is reduced

### Usage
```bash
python motor_ga.py --pop_size 10 --generations 20 --gene_count 3
```

### Parameters
- `--pop_size`: Population size (default: 10)
- `--generations`: Number of generations (default: 10)
- `--gene_count`: Number of links in fixed body (default: 3)
- `--output_dir`: Output directory (default: motor_results)

### Output Files
- `motor_elite_gen_XXXX.csv`: Elite creature genome per generation
- `fixed_body_template.csv`: The shared body structure

### Key Features
- Fixed body genome generated at initialization
- Custom `motor_only_crossover()` - only exchanges motor genes
- Custom `motor_only_point_mutate()` - only mutates motor genes (14-16)
- No shrink/grow mutations (structure is fixed)

---

## 2. Partial Body Evolution (`partial_body_ga.py`)

### Concept
Root link (torso) is fixed, all limbs and their motors evolve freely.

### What This Tests
- Does a consistent core structure improve stability?
- How much morphological diversity can emerge from fixed root?
- Evolution of limb attachment strategies

### Usage
```bash
python partial_body_ga.py --pop_size 10 --generations 20 --gene_count 4
```

### Parameters
- `--pop_size`: Population size (default: 10)
- `--generations`: Number of generations (default: 10)
- `--gene_count`: Initial number of genes (default: 3, must be >= 1)
- `--output_dir`: Output directory (default: partial_body_results)

### Output Files
- `partial_elite_gen_XXXX.csv`: Elite creature genome per generation
- `fixed_root_gene.csv`: The shared root link

### Key Features
- Root gene (index 0) is frozen
- All limb genes (index 1+) evolve normally
- Custom operators: `partial_crossover()`, `partial_point_mutate()`, 
  `partial_shrink_mutate()`, `partial_grow_mutate()`
- Shrink mutation cannot remove root (minimum 1 gene)
- Grow mutation can add limbs

---

## 3. Alternative Shapes Demo (`shapes_demo_ga.py`)

### Concept
Evolution with three different link geometries: cylinders, boxes, and spheres.

### What This Tests
- Does evolution favor certain shapes for climbing?
- How do different geometries affect fitness?
- Shape distribution dynamics over generations

### Shape Encoding
The `link-shape` gene (index 0) determines geometry:
- `0.00 - 0.33`: Cylinder (original default)
- `0.34 - 0.66`: Box
- `0.67 - 1.00`: Sphere

### Usage
```bash
python shapes_demo_ga.py --pop_size 10 --generations 20 --gene_count 3
```

### Parameters
- `--pop_size`: Population size (default: 10)
- `--generations`: Number of generations (default: 10)
- `--gene_count`: Initial genes per creature (default: 3)
- `--output_dir`: Output directory (default: shapes_results)

### Output Files
- `shapes_elite_gen_XXXX.csv`: Elite creature genome per generation
- `shapes_elite_gen_XXXX.urdf`: Elite creature URDF for inspection

### Key Features
- Uses `CreatureWithShapes` from `creature_shapes.py`
- Reports shape distribution per generation (C/B/S counts)
- Full evolution: body + motors + shapes
- Standard GA operators (crossover, point/shrink/grow mutations)

### URDF Geometry Details

**Cylinder:**
```xml
<cylinder radius="r" length="l"/>
```

**Box:**
```xml
<box size="x y z"/>
<!-- where x=y=2*radius, z=length -->
```

**Sphere:**
```xml
<sphere radius="r"/>
<!-- length parameter ignored -->
```

---

## Testing

### Test Shape Functionality
```bash
python test_creature_shapes.py
```

This runs a comprehensive test suite verifying:
- Valid URDF generation for all three shapes
- Mixed shapes in single creature
- Shape-specific attributes (radius, length, size)
- XML validity

---

## Experiment Suggestions

### Comparing Approaches
Run all three variants with identical settings:

```bash
# Standard evolution (baseline)
python mountain_ga.py --pop_size 10 --generations 50 --gene_count 3

# Motor-only evolution
python motor_ga.py --pop_size 10 --generations 50 --gene_count 3

# Partial body evolution
python partial_body_ga.py --pop_size 10 --generations 50 --gene_count 3

# Shapes evolution
python shapes_demo_ga.py --pop_size 10 --generations 50 --gene_count 3
```

### Questions to Investigate

1. **Convergence speed**: Which approach finds good solutions fastest?
2. **Final fitness**: Which achieves highest peak fitness?
3. **Stability**: Which produces most consistent results across runs?
4. **Shape preferences**: In shapes_demo_ga, does evolution favor certain geometries?
5. **Fixed body performance**: Can motor_ga match partial_body_ga or full evolution?

---

## Implementation Notes

### Motor-Only Evolution
- Fixed body is generated once at population initialization
- All creatures in all generations share this body
- Only genes 14, 15, 16 are subject to genetic operators
- Body genes (0-13) are copied from template without modification

### Partial Body Evolution
- Root gene is generated once at population initialization
- Every crossover/mutation operation restores the root gene
- Limb genes can grow/shrink, so creature complexity can vary
- Root gene acts as anchor point for all limb attachments

### Alternative Shapes
- Shape type is encoded in gene index 0 (link-shape)
- Evolution can modify shape type through standard mutation
- Shape-specific mass calculations for physical accuracy
- Both visual and collision geometry match shape type
- Created as extension module (`creature_shapes.py`) to preserve existing code

---

## Troubleshooting

### "Parent ind too high" error
This means a joint-parent gene references a non-existent parent link. This is a genetic defect that should be rare but can occur. The creature will be skipped.

### Simulation crashes
Ensure you're using PyBullet DIRECT mode (headless). The scripts default to this.

### Low fitness scores
Mountain climbing is hard! Early generations may have very low fitness (e.g., 0-2). This is normal. Fitness should gradually increase over generations.

### Shape distribution not changing (shapes_demo_ga)
Shape gene mutation rate may be too low. The shape gene (index 0) mutates at the standard rate (10%). If you want faster shape exploration, you could modify the mutation rate.

---

## File Dependencies

```
motor_ga.py
├── population.py
├── creature.py
├── genome.py
├── simulation.py
└── mountain_ga.py (for MountainSimulation, get_mountain_fitness)

partial_body_ga.py
├── population.py
├── creature.py
├── genome.py
├── simulation.py
└── mountain_ga.py

shapes_demo_ga.py
├── population.py
├── genome.py
├── simulation.py
├── mountain_ga.py
└── creature_shapes.py
    ├── creature.py
    └── genome.py

test_creature_shapes.py
├── creature_shapes.py
└── genome.py
```

---

## Performance Notes (M2 Pro MacBook)

- All scripts run in single-threaded mode (PyBullet DIRECT)
- Typical performance: ~2-5 seconds per generation with pop_size=10
- No GPU acceleration available (PyBullet CPU-only on macOS)
- Simulation time scales linearly with population size

---

## Future Extensions

Potential enhancements:
1. **Hybrid approaches**: Fix body, evolve motors, then unfreeze body
2. **Gradual unfreezing**: Start with fixed structure, gradually allow more freedom
3. **Shape-specific mutations**: Different mutation rates per shape type
4. **Sensory feedback**: Motors respond to environment (see Task 9)
5. **Multi-objective**: Optimize for both height and efficiency

---

## Citation

These implementations are part of CM3020 Artificial Intelligence coursework, University of London.

Original starter code structure from course materials.
Advanced GA variants implemented by Builder-3 agent, June 2026.
