# src/martiniblend/martini.py
from __future__ import annotations
import re
from pathlib import Path
import numpy as np

ANGSTROM_TO_BLENDER = 0.01

# Van der Waals radii (in Angstroms) from Martini 3 LJ sigma / 2
SIZE_RADII_ANGSTROM = {
    "R": 2.35,  # 0.47 nm diameter
    "S": 2.05,  # 0.41 nm diameter
    "T": 1.70,  # 0.34 nm diameter
    "V": 0.60,  # Virtual sites
}

# Default RGBA palette by Martini 3 chemical class (linear-friendly values)
CLASS_COLORS_RGBA = {
    "Q+": (0.12, 0.38, 0.90, 1.0),  # Positively charged
    "Q-": (0.88, 0.16, 0.16, 1.0),  # Negatively charged
    "Q":  (0.45, 0.80, 0.20, 1.0),  # Generic charged
    "D":  (0.65, 0.15, 0.85, 1.0),  # Divalent ions
    "P":  (0.10, 0.65, 0.85, 1.0),  # Polar
    "N":  (0.20, 0.72, 0.45, 1.0),  # Intermediate / Neutral
    "C":  (0.85, 0.75, 0.30, 1.0),  # Apolar / Hydrophobic
    "X":  (0.80, 0.45, 0.15, 1.0),  # Halo-compounds
    "W":  (0.55, 0.82, 0.98, 0.35), # Water
    "UNK": (0.60, 0.60, 0.60, 1.0),
}

_BEAD_RE = re.compile(r"^(S|T)?(Q|D|P|N|C|X|W)")


def classify_bead(bead_type: str, charge: float = 0.0) -> tuple[float, tuple[float, float, float, float]]:
    """Return (radius_in_blender_units, rgba) for a Martini bead type."""
    bt = bead_type.strip().upper()
    if bt.startswith("VS") or bt.startswith("GO"):
        return SIZE_RADII_ANGSTROM["V"] * ANGSTROM_TO_BLENDER, (0.3, 0.3, 0.3, 1.0)

    match = _BEAD_RE.match(bt)
    if not match:
        return SIZE_RADII_ANGSTROM["R"] * ANGSTROM_TO_BLENDER, CLASS_COLORS_RGBA["UNK"]

    size_prefix, chem_class = match.group(1) or "R", match.group(2)
    radius = SIZE_RADII_ANGSTROM[size_prefix] * ANGSTROM_TO_BLENDER

    if chem_class == "Q":
        if charge > 0.1 or "P" in bt[1:]:
            color = CLASS_COLORS_RGBA["Q+"]
        elif charge < -0.1 or "N" in bt[1:]:
            color = CLASS_COLORS_RGBA["Q-"]
        else:
            color = CLASS_COLORS_RGBA["Q"]
    else:
        color = CLASS_COLORS_RGBA.get(chem_class, CLASS_COLORS_RGBA["UNK"])

    return radius, color


def extract_martini_attributes(universe, top_file: str | Path | None = None):
    """Extract per-bead radii, RGBA colors, and bond index pairs from MDAnalysis + optional .top."""
    n_atoms = len(universe.atoms)
    radii = np.full(n_atoms, SIZE_RADII_ANGSTROM["R"] * ANGSTROM_TO_BLENDER, dtype=np.float32)
    colors = np.zeros((n_atoms, 4), dtype=np.float32)

    # Prefer MDAnalysis atom types (populated automatically by .tpr files)
    types = list(universe.atoms.types) if hasattr(universe.atoms, "types") else list(universe.atoms.names)
    charges = universe.atoms.charges if hasattr(universe.atoms, "charges") else np.zeros(n_atoms)

    # Optional: parse GROMACS .top/.itp via vermouth when only .gro/.xtc is supplied
    bonds: list[tuple[int, int]] = []
    if top_file is not None:
        try:
            import vermouth
            from vermouth.gmx.itp_read import read_itp
            # Implement full .top #include expansion here to overwrite `types` and collect
            # [bonds], [constraints], and elastic network pairs (as MartiniGlass does).
        except ImportError:
            pass

    if not bonds and hasattr(universe, "bonds") and len(universe.bonds) > 0:
        bonds = [(int(b.indices[0]), int(b.indices[1])) for b in universe.bonds]

    for i in range(n_atoms):
        radii[i], colors[i] = classify_bead(str(types[i]), float(charges[i]))

    return radii, colors, bonds