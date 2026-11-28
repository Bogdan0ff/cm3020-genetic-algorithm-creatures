#!/usr/bin/env python3
"""
Landscape Generator for Mountain Climbing GA

Generates three distinct terrain variants beyond the default Gaussian pyramid:
1. steep - tall narrow peak
2. gradual - wide gentle slope
3. rough - moderate height with added noise/bumps

Each variant is saved as OBJ + URDF in src/shapes/ directory.

Usage:
    python generate_landscapes.py
"""

import os
import math
import numpy as np


def pnoise2(x, y):
    """Simple sine-based smooth noise replacement (no external deps)."""
    return (math.sin(x * 1.3 + y * 0.7) * 0.5 +
            math.sin(x * 0.7 - y * 1.3) * 0.3 +
            math.sin((x + y) * 2.1) * 0.2)


def gaussian2(x, y, sigma, height):
    """Return the height of the shape at position (x, y) using a Gaussian function."""
    return height * math.exp(-((x**2 + y**2) / (2 * sigma**2)))


def generate_gaussian_pyramid4(filename, size=10, resolution=0.5, sigma=3, height=5, noise_scale=0.5, noise_factor=1.0):
    """
    Generate a mountain terrain mesh with Gaussian height profile and optional Perlin noise.

    Args:
        filename: Output OBJ file path
        size: Terrain size in XY plane (extends from -size/2 to +size/2)
        resolution: Grid spacing (smaller = more vertices)
        sigma: Gaussian spread parameter (smaller = steeper peak)
        height: Maximum height at center peak
        noise_scale: Perlin noise frequency
        noise_factor: Perlin noise amplitude
    """
    vertices = []
    faces = []

    # Generate vertices using the Gaussian function for the top surface of the pyramid
    for i in range(int(size / resolution)):
        for j in range(int(size / resolution)):
            x = -size/2 + i * resolution
            y = -size/2 + j * resolution
            z = gaussian2(x, y, sigma, height)

            # Add Perlin noise to the z-coordinate
            z += pnoise2(x * noise_scale, y * noise_scale) * noise_factor

            vertices.append([x, y, z])

    # Generate vertices for the bottom surface (flat base) of the pyramid
    for i in range(int(size / resolution)):
        for j in range(int(size / resolution)):
            x = -size/2 + i * resolution
            y = -size/2 + j * resolution
            z = 0
            vertices.append([x, y, z])

    # Generate faces for the top surface
    for i in range(int(size / resolution) - 1):
        for j in range(int(size / resolution) - 1):
            bottom_left = i * int(size / resolution) + j
            bottom_right = i * int(size / resolution) + j + 1
            top_left = (i + 1) * int(size / resolution) + j
            top_right = (i + 1) * int(size / resolution) + j + 1

            faces.append([bottom_left, bottom_right, top_left])
            faces.append([top_left, bottom_right, top_right])

    # Generate faces for the bottom surface
    base_offset = int(size / resolution) * int(size / resolution)
    for i in range(int(size / resolution) - 1):
        for j in range(int(size / resolution) - 1):
            bottom_left_base = base_offset + i * int(size / resolution) + j
            bottom_right_base = base_offset + i * int(size / resolution) + j + 1
            top_left_base = base_offset + (i + 1) * int(size / resolution) + j
            top_right_base = base_offset + (i + 1) * int(size / resolution) + j + 1

            faces.append([bottom_left_base, top_left_base, bottom_right_base])
            faces.append([top_left_base, top_right_base, bottom_right_base])

    # Generate faces for the sides
    for i in range(int(size / resolution) - 1):
        for j in range(int(size / resolution)):
            top = i * int(size / resolution) + j
            bottom = base_offset + i * int(size / resolution) + j
            top_next = (i + 1) * int(size / resolution) + j
            bottom_next = base_offset + (i + 1) * int(size / resolution) + j

            faces.append([top, bottom, top_next])
            faces.append([top_next, bottom, bottom_next])

    # Write to OBJ file
    with open(filename, 'w') as f:
        for vertex in vertices:
            f.write(f"v {vertex[0]} {vertex[1]} {vertex[2]}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def write_urdf(obj_filename, urdf_filename, terrain_name):
    """
    Generate a URDF file that references the OBJ mesh.

    Args:
        obj_filename: Path to the OBJ mesh file
        urdf_filename: Output URDF file path
        terrain_name: Name for the terrain body
    """
    urdf_content = f"""<?xml version="1.0"?>
<robot name="{terrain_name}">
  <link name="base_link">
    <contact>
      <lateral_friction value="1.0"/>
      <rolling_friction value="0.0"/>
      <contact_cfm value="0.0"/>
      <contact_erp value="1.0"/>
    </contact>
    <inertial>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <mass value="0.0"/>
      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>
    </inertial>
    <visual>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <geometry>
        <mesh filename="{os.path.basename(obj_filename)}" scale="1 1 1"/>
      </geometry>
      <material name="green">
        <color rgba="0.1 0.8 0.1 1"/>
      </material>
    </visual>
    <collision>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <geometry>
        <mesh filename="{os.path.basename(obj_filename)}" scale="1 1 1"/>
      </geometry>
    </collision>
  </link>
</robot>
"""
    with open(urdf_filename, 'w') as f:
        f.write(urdf_content)


def generate_all_landscapes():
    """Generate all three landscape variants."""
    # Get the shapes directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    shapes_dir = os.path.join(script_dir, 'shapes')

    # Ensure shapes directory exists
    os.makedirs(shapes_dir, exist_ok=True)

    print("Generating landscape variants...")
    print()

    # 1. STEEP: Tall narrow peak
    print("Generating 'steep' landscape (tall narrow peak)...")
    steep_obj = os.path.join(shapes_dir, 'mountain_steep.obj')
    steep_urdf = os.path.join(shapes_dir, 'mountain_steep.urdf')
    generate_gaussian_pyramid4(
        filename=steep_obj,
        size=10,
        resolution=0.5,
        sigma=1.8,           # Small sigma = narrow peak
        height=9,            # Tall
        noise_scale=0.3,
        noise_factor=0.3     # Minimal noise for clean steep slopes
    )
    write_urdf(steep_obj, steep_urdf, "mountain_steep")
    print(f"  - Created {steep_obj}")
    print(f"  - Created {steep_urdf}")
    print()

    # 2. GRADUAL: Wide gentle slope
    print("Generating 'gradual' landscape (wide gentle slope)...")
    gradual_obj = os.path.join(shapes_dir, 'mountain_gradual.obj')
    gradual_urdf = os.path.join(shapes_dir, 'mountain_gradual.urdf')
    generate_gaussian_pyramid4(
        filename=gradual_obj,
        size=10,
        resolution=0.5,
        sigma=5.5,           # Large sigma = wide spread
        height=3.5,          # Lower height
        noise_scale=0.2,
        noise_factor=0.1     # Very minimal noise for smooth slope
    )
    write_urdf(gradual_obj, gradual_urdf, "mountain_gradual")
    print(f"  - Created {gradual_obj}")
    print(f"  - Created {gradual_urdf}")
    print()

    # 3. ROUGH: Moderate height with bumps
    print("Generating 'rough' landscape (moderate height with bumps)...")
    rough_obj = os.path.join(shapes_dir, 'mountain_rough.obj')
    rough_urdf = os.path.join(shapes_dir, 'mountain_rough.urdf')
    generate_gaussian_pyramid4(
        filename=rough_obj,
        size=10,
        resolution=0.5,
        sigma=3.0,           # Moderate sigma
        height=5.0,          # Moderate height
        noise_scale=0.8,
        noise_factor=2.5     # High noise for rough terrain
    )
    write_urdf(rough_obj, rough_urdf, "mountain_rough")
    print(f"  - Created {rough_obj}")
    print(f"  - Created {rough_urdf}")
    print()

    print("All landscapes generated successfully!")
    print()
    print("Summary:")
    print("  - mountain_steep: Tall (9 units), narrow (sigma=1.8), clean slopes")
    print("  - mountain_gradual: Low (3.5 units), wide (sigma=5.5), smooth slopes")
    print("  - mountain_rough: Medium (5 units), bumpy (noise=2.5)")


if __name__ == '__main__':
    generate_all_landscapes()
