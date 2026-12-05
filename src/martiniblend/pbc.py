# src/martiniblend/pbc.py
from __future__ import annotations

import bpy
import numpy as np
from MDAnalysis.exceptions import NoDataError

from .engine import SESSION
from .isosurface import refresh_tracked_isosurfaces
from .render_modes import detect_coordinate_transform

# Cache raw (unmodified) positions for the current trajectory frame so toggling
# Wrap / Unwrap / None on the same frame never compounds in-place transforms.
_RAW_FRAME_CACHE: dict[str, object] = {
    "universe_id": None,
    "frame_idx": None,
    "positions": None,
}
_WARNED_NO_BONDS = False


def _get_raw_frame_positions(u, frame_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
    traj = u.trajectory
    clamped = max(0, min(int(frame_idx), len(traj) - 1))
    ts = traj[clamped]

    if (
        _RAW_FRAME_CACHE["universe_id"] != id(u)
        or _RAW_FRAME_CACHE["frame_idx"] != clamped
        or _RAW_FRAME_CACHE["positions"] is None
    ):
        _RAW_FRAME_CACHE["universe_id"] = id(u)
        _RAW_FRAME_CACHE["frame_idx"] = clamped
        _RAW_FRAME_CACHE["positions"] = u.atoms.positions.copy()

    raw_pos = _RAW_FRAME_CACHE["positions"].copy()
    dims = ts.dimensions.copy() if ts.dimensions is not None else None
    return raw_pos, dims


def apply_pbc_to_current_frame(scene: bpy.types.Scene) -> None:
    """Apply per-frame PBC wrap/unwrap (or restore raw coordinates) to the bead mesh."""
    global _WARNED_NO_BONDS

    u = SESSION.get("universe")
    obj = bpy.data.objects.get(SESSION.get("object_name", ""))
    if u is None or obj is None or obj.type != "MESH":
        return

    s = scene.martini_settings
    step = max(1, int(s.traj_step))
    frame_idx = (scene.frame_current - scene.frame_start) * step

    if len(obj.data.vertices) == len(u.atoms):
        scale, offset = detect_coordinate_transform(obj, u)
        raw_pos, dims = _get_raw_frame_positions(u, frame_idx)
        u.atoms.positions = raw_pos

        has_box = dims is not None and np.all(dims[:3] > 0.0)
        if has_box and s.pbc_mode == "WRAP":
            u.atoms.wrap(compound=s.pbc_compound, box=dims, inplace=True)
        elif has_box and s.pbc_mode == "UNWRAP":
            try:
                u.atoms.unwrap(compound=s.pbc_compound, reference="cog", inplace=True)
            except NoDataError:
                if not _WARNED_NO_BONDS:
                    print(
                        "[martiniblend] PBC Unwrap skipped: topology has no bonds "
                        "(load a .tpr or supply --top for bond-based unwrapping)."
                    )
                    _WARNED_NO_BONDS = True

        # Only overwrite vertices when PBC is active or restoring after a cached change
        if s.pbc_mode != "NONE" or SESSION.get("_pbc_was_active", False):
            bl_coords = u.atoms.positions.astype(np.float32) * float(scale) + offset
            obj.data.vertices.foreach_set("co", bl_coords.ravel())
            obj.data.update()
            SESSION["_pbc_was_active"] = s.pbc_mode != "NONE"

    if s.iso_update_per_frame:
        refresh_tracked_isosurfaces(scene)


def _on_frame_change_post(scene: bpy.types.Scene, depsgraph=None) -> None:
    apply_pbc_to_current_frame(scene)


def register_pbc_handler() -> None:
    if _on_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame_change_post)


def unregister_pbc_handler() -> None:
    if _on_frame_change_post in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame_change_post)