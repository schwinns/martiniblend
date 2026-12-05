"""Fast NumPy-to-Blender attribute bridge for MartiniTopology."""

from __future__ import annotations

import numpy as np

from .parser import MartiniTopology


def build_martini_mesh(
    name: str,
    coords_nm: np.ndarray,
    topology: MartiniTopology,
    world_scale: float = 0.1,
):
    """Create a Blender Mesh populated with Martini 3 bead and edge attributes.

    Args:
        name: Name of the Blender Mesh datablock.
        coords_nm: Bead coordinates of shape (N, 3) in nanometers (e.g., from MDAnalysis
            positions * 0.1). Must match topology.n_beads.
        topology: Parsed MartiniTopology instance.
        world_scale: Scale factor from nm to Blender meters (0.1 matches MolecularNodes'
            0.01 m/Angstrom convention).
    """
    import bpy  # Deferred import keeps parser.py usable outside Blender

    coords = np.asarray(coords_nm, dtype=np.float32)
    if coords.shape != (topology.n_beads, 3):
        raise ValueError(
            f"Coordinate count {coords.shape} does not match topology ({topology.n_beads}, 3)."
        )

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(topology.n_beads)
    mesh.vertices.foreach_set("co", (coords * world_scale).ravel())

    if topology.n_edges > 0:
        mesh.edges.add(topology.n_edges)
        mesh.edges.foreach_set("vertices", topology.edge_indices.ravel())

    # Point-domain attributes (beads)
    _set_attr(mesh, "bead_class_id", "INT", "POINT", topology.bead_class_ids)
    _set_attr(mesh, "bead_size_id", "INT", "POINT", topology.bead_size_ids)
    _set_attr(mesh, "bead_radius", "FLOAT", "POINT", topology.bead_radii * world_scale)
    _set_attr(mesh, "bead_charge", "FLOAT", "POINT", topology.bead_charges)
    _set_attr(mesh, "is_vsite", "BOOLEAN", "POINT", topology.is_vsite)
    _set_attr(mesh, "mol_id", "INT", "POINT", topology.mol_ids)
    _set_attr(mesh, "res_id", "INT", "POINT", topology.res_ids)

    # Edge-domain attributes (bonds, constraints, elastic, Go, vsites)
    if topology.n_edges > 0:
        _set_attr(mesh, "edge_type", "INT", "EDGE", topology.edge_types)
        _set_attr(mesh, "edge_flags", "INT", "EDGE", topology.edge_flags)
        _set_attr(mesh, "edge_r0", "FLOAT", "EDGE", topology.edge_r0 * world_scale)
        _set_attr(mesh, "edge_k", "FLOAT", "EDGE", topology.edge_k)
        _set_attr(mesh, "edge_epsilon", "FLOAT", "EDGE", topology.edge_epsilon)

    mesh.update()
    return mesh


def _set_attr(mesh, name: str, data_type: str, domain: str, values: np.ndarray) -> None:
    attr = mesh.attributes.get(name) or mesh.attributes.new(
        name=name, type=data_type, domain=domain
    )
    attr.data.foreach_set("value", np.ascontiguousarray(values))