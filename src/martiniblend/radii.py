# src/martiniblend/radii.py
from __future__ import annotations

import re
import numpy as np

# Effective sphere radii in Angstroms (r_min = 2^(1/6) * sigma / 2)
MARTINI3_RADII_ANGSTROM = {
    "R": 2.64,  # Regular bead (sigma = 0.47 nm)
    "S": 2.30,  # Small bead   (sigma = 0.41 nm)
    "T": 1.91,  # Tiny bead    (sigma = 0.34 nm)
}

MARTINI2_RADII_ANGSTROM = {
    "R": 2.64,  # Regular bead (sigma = 0.47 nm)
    "S": 2.41,  # Small bead   (sigma = 0.43 nm)
    "T": 2.41,
}

_TINY_RE = re.compile(r"^T(C|P|N|Q|X|W|D)\d?")
_SMALL_RE = re.compile(r"^S(C|P|N|Q|X|W|D)\d?")


def classify_bead_size(label: str) -> str:
    """Return 'T', 'S', or 'R' from a Martini bead type or name."""
    token = label.strip().upper()
    if _TINY_RE.match(token) or token in {"TW", "TN", "TQ"}:
        return "T"
    if _SMALL_RE.match(token) or token in {"SW", "SN", "SQ"}:
        return "S"
    return "R"


def get_martini_radii(
    atom_group,
    scale: float = 1.0,
    force_field: str = "martini3",
) -> np.ndarray:
    """Return per-bead radii for an MDAnalysis AtomGroup."""
    table = (
        MARTINI3_RADII_ANGSTROM
        if force_field.lower() == "martini3"
        else MARTINI2_RADII_ANGSTROM
    )
    labels = atom_group.types if hasattr(atom_group, "types") else atom_group.names

    radii = np.empty(len(atom_group), dtype=np.float32)
    for i, label in enumerate(labels):
        radii[i] = table[classify_bead_size(str(label))] * scale
    return radii