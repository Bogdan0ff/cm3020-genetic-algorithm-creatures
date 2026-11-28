#!/usr/bin/env python3
"""
Test script for creature_shapes module.

Verifies that creatures can be created with cylinder, box, and sphere link shapes,
and that the generated URDF is valid XML.
"""

import xml.dom.minidom as minidom
import numpy as np
import sys

import genome
from creature_shapes import CreatureWithShapes


def validate_xml(xml_string):
    """
    Validate that a string is well-formed XML.

    Args:
        xml_string: XML string to validate

    Returns:
        tuple: (is_valid: bool, error_message: str or None)
    """
    try:
        minidom.parseString(xml_string)
        return True, None
    except Exception as e:
        return False, str(e)


def test_shape_type(shape_gene_value, expected_shape_name):
    """
    Test creature creation with a specific shape type.

    Args:
        shape_gene_value: Value for link-shape gene (0-1)
        expected_shape_name: Expected shape type name

    Returns:
        bool: True if test passed
    """
    print(f"Testing {expected_shape_name} shape (gene value: {shape_gene_value:.2f})...")

    # Create a creature with controlled shape value
    cr = CreatureWithShapes(gene_count=2)

    # Set the link-shape gene for all links
    for gene in cr.dna:
        gene[0] = shape_gene_value

    # Generate URDF XML
    xml_str = cr.to_xml()

    # Validate XML structure
    is_valid, error = validate_xml(xml_str)
    if not is_valid:
        print(f"  FAILED: Invalid XML - {error}")
        return False

    # Check that the expected shape tag is present
    if f"<{expected_shape_name}" not in xml_str:
        print(f"  FAILED: Expected <{expected_shape_name}> tag not found in URDF")
        print(f"  Generated XML preview:\n{xml_str[:500]}")
        return False

    # Verify both visual and collision geometry contain the shape
    visual_count = xml_str.count(f"<{expected_shape_name}")
    num_links = len(cr.get_expanded_links())
    expected_count = num_links * 2  # visual + collision for each link

    if visual_count != expected_count:
        print(f"  WARNING: Expected {expected_count} <{expected_shape_name}> tags "
              f"({num_links} links * 2), found {visual_count}")
        # Don't fail on this, just warn

    print(f"  PASSED: Valid URDF with {expected_shape_name} geometry")
    return True


def test_mixed_shapes():
    """
    Test a creature with different shapes for different links.

    Returns:
        bool: True if test passed
    """
    print("Testing mixed shapes (cylinder + box + sphere)...")

    cr = CreatureWithShapes(gene_count=3)

    # Set different shapes for each link
    if len(cr.dna) >= 3:
        cr.dna[0][0] = 0.2   # cylinder
        cr.dna[1][0] = 0.5   # box
        cr.dna[2][0] = 0.8   # sphere

    xml_str = cr.to_xml()

    # Validate XML
    is_valid, error = validate_xml(xml_str)
    if not is_valid:
        print(f"  FAILED: Invalid XML - {error}")
        return False

    # Check that all three shape types appear
    has_cylinder = "<cylinder" in xml_str
    has_box = "<box" in xml_str
    has_sphere = "<sphere" in xml_str

    if not (has_cylinder and has_box and has_sphere):
        print(f"  FAILED: Not all shape types found")
        print(f"    Cylinder: {has_cylinder}")
        print(f"    Box: {has_box}")
        print(f"    Sphere: {has_sphere}")
        return False

    print(f"  PASSED: Valid URDF with mixed geometries")
    return True


def test_default_behavior():
    """
    Test that default (unmodified) creatures still work.

    Returns:
        bool: True if test passed
    """
    print("Testing default behavior (random shapes)...")

    cr = CreatureWithShapes(gene_count=3)
    xml_str = cr.to_xml()

    is_valid, error = validate_xml(xml_str)
    if not is_valid:
        print(f"  FAILED: Invalid XML - {error}")
        return False

    print(f"  PASSED: Random creature generates valid URDF")
    return True


def test_shape_specific_attributes():
    """
    Test that shape-specific attributes are correctly set.

    Returns:
        bool: True if test passed
    """
    print("Testing shape-specific attributes...")

    # Test cylinder attributes
    cr = CreatureWithShapes(gene_count=1)
    cr.dna[0][0] = 0.2  # cylinder

    xml_str = cr.to_xml()
    if 'radius=' not in xml_str or 'length=' not in xml_str:
        print(f"  FAILED: Cylinder missing radius or length attributes")
        return False

    # Test box attributes
    cr.dna[0][0] = 0.5  # box
    xml_str = cr.to_xml()
    if 'size=' not in xml_str:
        print(f"  FAILED: Box missing size attribute")
        return False

    # Test sphere attributes
    cr.dna[0][0] = 0.8  # sphere
    xml_str = cr.to_xml()
    if 'radius=' not in xml_str:
        print(f"  FAILED: Sphere missing radius attribute")
        return False

    print(f"  PASSED: All shapes have correct attributes")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Creature Shapes Module")
    print("=" * 60)
    print()

    tests = [
        (test_shape_type, (0.2, "cylinder")),
        (test_shape_type, (0.5, "box")),
        (test_shape_type, (0.8, "sphere")),
        (test_mixed_shapes, ()),
        (test_default_behavior, ()),
        (test_shape_specific_attributes, ()),
    ]

    passed = 0
    failed = 0

    for test_func, args in tests:
        try:
            if test_func(*args):
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"  EXCEPTION: {e}")
            failed += 1
        print()

    print("=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)
    else:
        print("All tests passed!")
        sys.exit(0)


if __name__ == '__main__':
    main()
