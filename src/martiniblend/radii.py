# src/martiniblend/radii.py
from __future__ import annotations

import re
import numpy as np

# Effective Martini bead radii in Angstroms (vdW contact radius r_min / 2 = 2^(1/6) * sigma / 2)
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

# Explicit Martini bead type patterns (e.g. TC5, TN6a, SP1, SQ3p, TW, SW, P4, C1)
_TINY_TYPE_RE = re.compile(r"^T(C|N|P|Q|X|D|W)\d*[A-Z0-9]*$")
_SMALL_TYPE_RE = re.compile(r"^S(C|N|P|Q|X|D|W)\d*[A-Z0-9]*$")
_REG_TYPE_RE = re.compile(r"^(C|N|P|Q|X|D|W)\d+[A-Z0-9]*$")

# Explicit S/T bead names used when no .tpr/.top bead types are present
# (excludes generic protein side-chain names SC1..SC4 so they are not misclassified)
_TINY_NAME_RE = re.compile(r"^T(C|N|P|Q|X|D|W)\d*[A-Z0-9]*$")
_SMALL_NAME_RE = re.compile(r"^S(N|P|Q|X|D|W)\d*[A-Z0-9]*$")


def classify_bead_type(label: str) -> str:
    """Classify a Martini bead type string into 'T', 'S', or 'R'."""
    token = label.strip().upper()
    if _TINY_TYPE_RE.match(token):
        return "T"
    if _SMALL_TYPE_RE.match(token):
        return "S"
    return "R"


def _has_martini_types(types) -> bool:
    """Return True if MDAnalysis atom types look like Martini bead types (e.g. from .tpr)."""
    for t in types:
        token = str(t).strip().upper()
        if _TINY_TYPE_RE.match(token) or _SMALL_TYPE_RE.match(token) or _REG_TYPE_RE.match(token):
            return True
    return False


def classify_universe_bead_sizes(
    universe,
    fallback_radii: np.ndarray | None = None,
) -> np.ndarray:
    """Return an array of size codes ('R', 'S', 'T') for every bead in the Universe."""
    ag = universe.atoms
    n = len(ag)
    classes = np.full(n, "R", dtype="<U1")

    # 1. Prefer real Martini bead types (e.g. loaded from a .tpr)
    types = getattr(ag, "types", None)
    if types is not None and len(types) == n and _has_martini_types(types):
        for i, label in enumerate(types):
            classes[i] = classify_bead_type(str(label))
        return classes

    # 2. Otherwise preserve R/S/T distinctions parsed from --top (.top/.itp) by extract_martini_attributes
    if fallback_radii is not None and len(fallback_radii) == n:
        r = np.asarray(fallback_radii, dtype=np.float32)
        max_r = float(np.max(r)) if n > 0 else 0.0
        if max_r > 0.0 and (float(np.max(r) - np.min(r)) / max_r) > 0.05:
            ratios = r / max_r
            classes[ratios <= 0.94] = "S"
            classes[ratios <= 0.78] = "T"
            return classes

    # 3. Fallback to explicit S/T bead names (e.g. .gro without .top)
    names = getattr(ag, "names", None)
    if names is not None and len(names) == n:
        for i, label in enumerate(names):
            token = str(label).strip().upper()
            if _TINY_NAME_RE.match(token):
                classes[i] = "T"
            elif _SMALL_NAME_RE.match(token):
                classes[i] = "S"
    return classes


def radii_from_size_classes(
    size_classes: np.ndarray,
    scale: float = 1.0,
    force_field: str = "martini3",
) -> np.ndarray:
    """Map an array of ('R', 'S', 'T') codes to scaled Martini bead radii."""
    table = (
        MARTINI3_RADII_ANGSTROM
        if force_field.lower() == "martini3"
        else MARTINI2_RADII_ANGSTROM
    )
    out = np.full(len(size_classes), table["R"] * scale, dtype=np.float32)
    out[size_classes == "S"] = table["S"] * scale
    out[size_classes == "T"] = table["T"] * scale
    return out