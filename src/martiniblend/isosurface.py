# src/martiniblend/isosurface.py
from __future__ import annotations

import bpy
import numpy as np

from .engine import SESSION, ensure_mesh_slice_modifier, sync_geometry_nodes
from .martini import ANGSTROM_TO_BLENDER


def compute_sphere_isosurface(
    positions: np.ndarray,
    radii: np.ndarray,
    voxel_size: float = 1.5,
    probe_radius: float = 0.0,
    smooth_sigma: float = 0.0,
    padding: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Marching Cubes on the union-of-spheres SDF (coordinates & radii in Angstroms)."""
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise RuntimeError(
            "scikit-image is required for isosurfaces. "
            "Install it with: conda install -n martiniblend -c conda-forge scikit-image"
        ) from exc

    if len(positions) == 0:
        raise ValueError("Atom selection returned 0 atoms.")

    positions = np.asarray(positions, dtype=np.float32)
    eff_radii = np.asarray(radii, dtype=np.float32) + float(probe_radius)
    max_r = float(np.max(eff_radii))

    pad = max_r + float(padding) + 2.0 * float(voxel_size)
    origin = positions.min(axis=0) - pad
    max_corner = positions.max(axis=0) + pad
    shape = np.ceil((max_corner - origin) / voxel_size).astype(int) + 1

    background = np.float32(max_r + 4.0 * voxel_size)
    sdf = np.full(tuple(shape), background, dtype=np.float32)

    # Local-bounding-box evaluation per Martini sphere
    for pos, r in zip(positions, eff_radii):
        r_cut = float(r) + 3.0 * float(voxel_size)
        lo = np.maximum(np.floor((pos - r_cut - origin) / voxel_size).astype(int), 0)
        hi = np.minimum(np.ceil((pos + r_cut - origin) / voxel_size).astype(int) + 1, shape)

        gx = origin[0] + np.arange(lo[0], hi[0], dtype=np.float32) * voxel_size
        gy = origin[1] + np.arange(lo[1], hi[1], dtype=np.float32) * voxel_size
        gz = origin[2] + np.arange(lo[2], hi[2], dtype=np.float32) * voxel_size

        dx = gx[:, None, None] - pos[0]
        dy = gy[None, :, None] - pos[1]
        dz = gz[None, None, :] - pos[2]
        dist = np.sqrt(dx * dx + dy * dy + dz * dz) - r

        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        np.minimum(sdf[sl], dist, out=sdf[sl])

    if smooth_sigma > 0.0:
        from scipy.ndimage import gaussian_filter

        sdf = gaussian_filter(sdf, sigma=float(smooth_sigma))

    if sdf.min() >= 0.0 or sdf.max() <= 0.0:
        raise ValueError("Zero level-set is outside the computed SDF range.")

    verts, faces, _, _ = marching_cubes(
        sdf,
        level=0.0,
        spacing=(voxel_size, voxel_size, voxel_size),
    )
    verts = verts.astype(np.float32) + origin
    return verts, faces


def _get_bead_radii_and_colors(u, ag) -> tuple[np.ndarray, np.ndarray]:
    """Read current Martini radii (in Angstroms) and RGBA colors for the selected atoms."""
    n = len(u.atoms)
    bead_obj = bpy.data.objects.get(SESSION["object_name"])

    if bead_obj is not None and "bead_radius" in bead_obj.data.attributes:
        all_radii = np.empty(n, dtype=np.float32)
        bead_obj.data.attributes["bead_radius"].data.foreach_get("value", all_radii)
        radii_angstrom = all_radii[ag.indices] / float(ANGSTROM_TO_BLENDER)
    else:
        radii_angstrom = SESSION["base_radii"][ag.indices] / float(ANGSTROM_TO_BLENDER)

    if bead_obj is not None and "bead_color" in bead_obj.data.attributes:
        all_colors = np.empty(n * 4, dtype=np.float32)
        bead_obj.data.attributes["bead_color"].data.foreach_get("color", all_colors)
        colors = all_colors.reshape((-1, 4))[ag.indices]
    else:
        colors = SESSION["base_colors"][ag.indices]

    return radii_angstrom, colors


def _assign_vertex_colors(mesh: bpy.types.Mesh, verts_angstrom: np.ndarray, atom_pos_angstrom: np.ndarray, atom_colors: np.ndarray) -> None:
    """Populate `bead_color` on the isosurface mesh so Martini_Default renders it in Martini colors."""
    n_verts = len(verts_angstrom)
    if n_verts == 0:
        return

    try:
        from scipy.spatial import cKDTree

        _, nearest = cKDTree(atom_pos_angstrom).query(verts_angstrom, workers=-1)
        vert_colors = atom_colors[nearest].astype(np.float32)
    except ImportError:
        mean_color = np.mean(atom_colors, axis=0).astype(np.float32)
        vert_colors = np.tile(mean_color, (n_verts, 1))

    attr = mesh.attributes.get("bead_color") or mesh.attributes.new(
        name="bead_color", type="FLOAT_COLOR", domain="POINT"
    )
    attr.data.foreach_set("color", vert_colors.ravel())


def create_or_update_isosurface(
    scene: bpy.types.Scene,
    selection: str,
    name: str = "MartiniIsosurface",
    voxel_size: float = 1.5,
    probe_radius: float = 0.0,
    smooth_sigma: float = 0.0,
) -> bpy.types.Object:
    """Create or update a Marching Cubes isosurface object for an MDAnalysis selection."""
    u = SESSION.get("universe")
    if u is None:
        raise RuntimeError("No MDAnalysis Universe loaded in SESSION.")

    ag = u.select_atoms(selection)
    if len(ag) == 0:
        raise ValueError(f"Selection '{selection}' matched 0 atoms.")

    positions_angstrom = ag.positions.astype(np.float32, copy=True)
    radii_angstrom, atom_colors = _get_bead_radii_and_colors(u, ag)

    verts_angstrom, faces = compute_sphere_isosurface(
        positions=positions_angstrom,
        radii=radii_angstrom,
        voxel_size=voxel_size,
        probe_radius=probe_radius,
        smooth_sigma=smooth_sigma,
    )
    verts_blender = verts_angstrom * float(ANGSTROM_TO_BLENDER)

    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        mesh = bpy.data.meshes.new(name)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        mat = bpy.data.materials.get("Martini_Default")
        if mat is not None:
            obj.data.materials.append(mat)
    else:
        mesh = obj.data
        mesh.clear_geometry()

    mesh.from_pydata(verts_blender.tolist(), [], faces.tolist())
    _assign_vertex_colors(mesh, verts_angstrom, positions_angstrom, atom_colors)
    mesh.update()

    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    obj["martiniblend_type"] = "isosurface"
    obj["martiniblend_selection"] = selection
    obj["martiniblend_voxel_size"] = float(voxel_size)
    obj["martiniblend_probe_radius"] = float(probe_radius)
    obj["martiniblend_smooth_sigma"] = float(smooth_sigma)

    ensure_mesh_slice_modifier(obj)
    sync_geometry_nodes(scene)
    return obj


def refresh_tracked_isosurfaces(scene: bpy.types.Scene) -> None:
    """Recompute all MartiniBlend isosurfaces for the current trajectory frame."""
    s = scene.martini_settings
    for obj in list(scene.objects):
        if obj.get("martiniblend_type") != "isosurface":
            continue
        try:
            create_or_update_isosurface(
                scene=scene,
                selection=obj.get("martiniblend_selection", s.iso_selection),
                name=obj.name,
                voxel_size=obj.get("martiniblend_voxel_size", s.iso_voxel_size),
                probe_radius=obj.get("martiniblend_probe_radius", s.iso_probe_radius),
                smooth_sigma=obj.get("martiniblend_smooth_sigma", s.iso_smooth_sigma),
            )
        except Exception as exc:
            print(f"[MartiniBlend] Failed to update isosurface '{obj.name}': {exc}")