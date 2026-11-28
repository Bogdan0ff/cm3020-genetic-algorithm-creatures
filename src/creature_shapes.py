"""
Extended Creature module with support for multiple link shapes.

This module extends the base creature.py functionality to support:
- Cylinders (original default)
- Boxes
- Spheres

The link-shape gene (index 0) controls the shape type:
- 0.00 - 0.33: Cylinder
- 0.34 - 0.66: Box
- 0.67 - 1.00: Sphere
"""

import genome
from creature import Creature, Motor, MotorType
from xml.dom.minidom import getDOMImplementation
import numpy as np


class URDFLinkWithShapes(genome.URDFLink):
    """
    Extended URDFLink that supports multiple geometry types.
    Inherits from genome.URDFLink and overrides URDF generation methods.
    """

    def _get_shape_type(self):
        """
        Determine shape type from link-shape gene value.

        Returns:
            str: 'cylinder', 'box', or 'sphere'
        """
        if self.link_shape <= 0.33:
            return 'cylinder'
        elif self.link_shape <= 0.66:
            return 'box'
        else:
            return 'sphere'

    def _create_geometry_element(self, adom):
        """
        Create geometry element based on shape type.

        Args:
            adom: XML document object

        Returns:
            geometry element with appropriate shape
        """
        geom_tag = adom.createElement("geometry")
        shape_type = self._get_shape_type()

        if shape_type == 'cylinder':
            shape_tag = adom.createElement("cylinder")
            shape_tag.setAttribute("length", str(self.link_length))
            shape_tag.setAttribute("radius", str(self.link_radius))

        elif shape_type == 'box':
            shape_tag = adom.createElement("box")
            # Box size derived from cylinder dimensions
            # width and depth = 2 * radius, height = length
            x = self.link_radius * 2
            y = self.link_radius * 2
            z = self.link_length
            shape_tag.setAttribute("size", f"{x} {y} {z}")

        elif shape_type == 'sphere':
            shape_tag = adom.createElement("sphere")
            # Sphere radius = link_radius
            # (link_length is ignored for spheres)
            shape_tag.setAttribute("radius", str(self.link_radius))

        geom_tag.appendChild(shape_tag)
        return geom_tag

    def _calculate_mass(self):
        """
        Calculate mass based on shape type and dimensions.

        Returns:
            float: mass value
        """
        shape_type = self._get_shape_type()

        if shape_type == 'cylinder':
            # pi * r^2 * h
            return np.pi * (self.link_radius ** 2) * self.link_length

        elif shape_type == 'box':
            # width * depth * height
            return (2 * self.link_radius) * (2 * self.link_radius) * self.link_length

        elif shape_type == 'sphere':
            # (4/3) * pi * r^3
            return (4.0 / 3.0) * np.pi * (self.link_radius ** 3)

    def to_link_element(self, adom):
        """
        Override to create link element with appropriate shape geometry.

        Args:
            adom: XML document object

        Returns:
            link XML element
        """
        link_tag = adom.createElement("link")
        link_tag.setAttribute("name", self.name)

        # Visual geometry
        vis_tag = adom.createElement("visual")
        vis_geom = self._create_geometry_element(adom)
        vis_tag.appendChild(vis_geom)

        # Collision geometry (same as visual)
        coll_tag = adom.createElement("collision")
        coll_geom = self._create_geometry_element(adom)
        coll_tag.appendChild(coll_geom)

        # Inertial properties
        inertial_tag = adom.createElement("inertial")
        mass_tag = adom.createElement("mass")
        mass = self._calculate_mass()
        mass_tag.setAttribute("value", str(mass))

        inertia_tag = adom.createElement("inertia")
        inertia_tag.setAttribute("ixx", "0.03")
        inertia_tag.setAttribute("iyy", "0.03")
        inertia_tag.setAttribute("izz", "0.03")
        inertia_tag.setAttribute("ixy", "0")
        inertia_tag.setAttribute("ixz", "0")
        inertia_tag.setAttribute("iyx", "0")

        inertial_tag.appendChild(mass_tag)
        inertial_tag.appendChild(inertia_tag)

        # Assemble link element
        link_tag.appendChild(vis_tag)
        link_tag.appendChild(coll_tag)
        link_tag.appendChild(inertial_tag)

        return link_tag


def genome_to_links_with_shapes(gdicts):
    """
    Convert genome dictionaries to URDFLinkWithShapes objects.

    This is a modified version of genome.Genome.genome_to_links() that
    creates URDFLinkWithShapes instead of URDFLink objects.

    Args:
        gdicts: List of gene dictionaries

    Returns:
        List of URDFLinkWithShapes objects
    """
    links = []
    link_ind = 0
    parent_names = [str(link_ind)]

    for gdict in gdicts:
        link_name = str(link_ind)
        parent_ind = gdict["joint-parent"] * len(parent_names)
        assert parent_ind < len(parent_names), \
            f"creature_shapes.py: parent ind too high: {parent_ind} got: {parent_names}"
        parent_name = parent_names[int(parent_ind)]

        recur = gdict["link-recurrence"]

        # Create URDFLinkWithShapes instead of URDFLink
        link = URDFLinkWithShapes(
            name=link_name,
            parent_name=parent_name,
            recur=recur + 1,
            link_length=gdict["link-length"],
            link_radius=gdict["link-radius"],
            link_mass=gdict["link-mass"],
            joint_type=gdict["joint-type"],
            joint_parent=gdict["joint-parent"],
            joint_axis_xyz=gdict["joint-axis-xyz"],
            joint_origin_rpy_1=gdict["joint-origin-rpy-1"],
            joint_origin_rpy_2=gdict["joint-origin-rpy-2"],
            joint_origin_rpy_3=gdict["joint-origin-rpy-3"],
            joint_origin_xyz_1=gdict["joint-origin-xyz-1"],
            joint_origin_xyz_2=gdict["joint-origin-xyz-2"],
            joint_origin_xyz_3=gdict["joint-origin-xyz-3"],
            control_waveform=gdict["control-waveform"],
            control_amp=gdict["control-amp"],
            control_freq=gdict["control-freq"]
        )

        # Store link-shape value for shape type determination
        link.link_shape = gdict["link-shape"]

        links.append(link)

        if link_ind != 0:
            parent_names.append(link_name)

        link_ind += 1

    # Fix the first link so it links to nothing
    links[0].parent_name = "None"

    return links


class CreatureWithShapes(Creature):
    """
    Extended Creature class that uses URDFLinkWithShapes for multi-shape support.
    """

    def get_flat_links(self):
        """
        Override to create links with shape support.
        """
        if self.flat_links is None:
            gdicts = genome.Genome.get_genome_dicts(self.dna, self.spec)
            self.flat_links = genome_to_links_with_shapes(gdicts)
        return self.flat_links

    def get_expanded_links(self):
        """
        Override to use shape-aware flat links.
        """
        self.get_flat_links()
        if self.exp_links is not None:
            return self.exp_links

        exp_links = [self.flat_links[0]]
        genome.Genome.expandLinks(
            self.flat_links[0],
            self.flat_links[0].name,
            self.flat_links,
            exp_links
        )
        self.exp_links = exp_links
        return self.exp_links
