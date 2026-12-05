"""Vermouth-based GROMACS .top/.itp parser for Martini 3 topologies."""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from vermouth.forcefield import ForceField
from vermouth.gmx.itp_read import read_itp
from vermouth.molecule import Block

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & Martini 3 Constants
# ---------------------------------------------------------------------------


class BeadClass(IntEnum):
    POLAR = 0        # P1-P6
    INTERMEDIATE = 1 # N1-N6
    APOLAR = 2       # C1-C6
    HALO = 3         # X1-X4
    CHARGED = 4      # Q1-Q5
    DIVALENT = 5     # D, CA, MG
    WATER = 6        # W, SW, TW, WN
    VIRTUAL = 7      # Virtual sites / Go dummies
    OTHER = 8


class BeadSize(IntEnum):
    REGULAR = 0  # R (4-to-1)
    SMALL = 1    # S (3-to-1)
    TINY = 2     # T (2-to-1)
    VIRTUAL = 3  # Zero-volume virtual site


class EdgeType(IntEnum):
    COVALENT = 0
    CONSTRAINT = 1
    ELASTIC = 2
    GO = 3
    VSITE = 4


class EdgeFlags(IntFlag):
    NONE = 0
    COVALENT = 1 << 0
    CONSTRAINT = 1 << 1
    ELASTIC = 1 << 2
    GO = 1 << 3
    VSITE = 1 << 4


_EDGE_TYPE_TO_FLAG: Dict[EdgeType, EdgeFlags] = {
    EdgeType.COVALENT: EdgeFlags.COVALENT,
    EdgeType.CONSTRAINT: EdgeFlags.CONSTRAINT,
    EdgeType.ELASTIC: EdgeFlags.ELASTIC,
    EdgeType.GO: EdgeFlags.GO,
    EdgeType.VSITE: EdgeFlags.VSITE,
}

# Canonical Martini 3 Lennard-Jones sigma (nm) per bead size
MARTINI3_SIGMA_NM: Dict[BeadSize, float] = {
    BeadSize.REGULAR: 0.47,
    BeadSize.SMALL: 0.41,
    BeadSize.TINY: 0.34,
    BeadSize.VIRTUAL: 0.0,
}

_TWO_TO_ONE_SIXTH = 2.0 ** (1.0 / 6.0)

# Regex for canonical Martini 3 chemical bead types (e.g., SP2a, TC5h, Q4p, P1, W)
_M3_BEAD_RE = re.compile(
    r"^(?P<size>[ST])?(?P<cls>[PNCXQDW])(?P<level>[1-6])?(?P<mod>[a-z0-9]{0,3})$"
)

_CHAR_TO_BEAD_CLASS: Dict[str, BeadClass] = {
    "P": BeadClass.POLAR,
    "N": BeadClass.INTERMEDIATE,
    "C": BeadClass.APOLAR,
    "X": BeadClass.HALO,
    "Q": BeadClass.CHARGED,
    "D": BeadClass.DIVALENT,
    "W": BeadClass.WATER,
}

_DIVALENT_ION_TYPES: Set[str] = {"D", "TD", "SD", "CA", "MG", "ZN", "FE"}
_MONOVALENT_ION_TYPES: Set[str] = {"NA", "CL", "K", "LI", "BR", "ION"}
_WATER_TYPES: Set[str] = {"W", "SW", "TW", "WN", "WF", "PW"}

# GROMACS sections that belong outside a [ moleculetype ] block
_GLOBAL_SECTIONS: Set[str] = {
    "defaults",
    "atomtypes",
    "bondtypes",
    "pairtypes",
    "angletypes",
    "dihedraltypes",
    "constrainttypes",
    "nonbond_params",
    "implicit_genborn_params",
    "system",
    "molecules",
}

_VSITE_SECTIONS: Set[str] = {
    "virtual_sites1",
    "virtual_sites2",
    "virtual_sites3",
    "virtual_sites4",
    "virtual_sitesn",
    "dummies2",
    "dummies3",
    "dummies4",
}

_SECTION_RE = re.compile(r"^\[\s*([^\]]+?)\s*\]$")
_INCLUDE_RE = re.compile(r'^#include\s+"([^"]+)"')


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtomTypeSpec:
    name: str
    mass: float
    charge: float
    ptype: str  # "A" (atom), "V"/"D" (virtual/dummy), "S" (shell)
    sigma_nm: float
    epsilon_kj: float


@dataclass(frozen=True)
class NonbondParam:
    type_i: str
    type_j: str
    funct: int
    sigma_nm: float
    epsilon_kj: float


@dataclass
class MoleculeTopology:
    """Parsed local topology for a single GROMACS [ moleculetype ]."""

    name: str
    n_beads: int
    atom_names: List[str]
    atom_types: List[str]
    res_names: List[str]
    res_ids: np.ndarray            # (N,) int32
    bead_class_ids: np.ndarray     # (N,) int32
    bead_size_ids: np.ndarray      # (N,) int32
    bead_radii: np.ndarray         # (N,) float32 (nm)
    bead_charges: np.ndarray       # (N,) float32 (e)
    is_vsite: np.ndarray           # (N,) bool
    edge_indices: np.ndarray       # (E, 2) int32, deduplicated u < v
    edge_types: np.ndarray         # (E,) int32 (EdgeType)
    edge_flags: np.ndarray         # (E,) int32 (EdgeFlags bitmask)
    edge_r0: np.ndarray            # (E,) float32 (nm)
    edge_k: np.ndarray             # (E,) float32 (kJ mol^-1 nm^-2)
    edge_epsilon: np.ndarray       # (E,) float32 (kJ mol^-1)


@dataclass
class MartiniTopology:
    """System-wide flat topology aligned 1-to-1 with GROMACS [ molecules ]."""

    system_name: str
    n_beads: int
    n_edges: int
    molecule_counts: List[Tuple[str, int]]
    atom_names: List[str]
    atom_types: List[str]
    res_names: List[str]
    mol_names: List[str]
    mol_ids: np.ndarray            # (N,) int32
    res_ids: np.ndarray            # (N,) int32
    bead_class_ids: np.ndarray     # (N,) int32
    bead_size_ids: np.ndarray      # (N,) int32
    bead_radii: np.ndarray         # (N,) float32 (nm)
    bead_charges: np.ndarray       # (N,) float32 (e)
    is_vsite: np.ndarray           # (N,) bool
    edge_indices: np.ndarray       # (E, 2) int32
    edge_types: np.ndarray         # (E,) int32
    edge_flags: np.ndarray         # (E,) int32
    edge_r0: np.ndarray            # (E,) float32 (nm)
    edge_k: np.ndarray             # (E,) float32 (kJ mol^-1 nm^-2)
    edge_epsilon: np.ndarray       # (E,) float32 (kJ mol^-1)
    force_field: ForceField = field(repr=False)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _lj_from_comb_rule(comb_rule: int, v1: float, v2: float) -> Tuple[float, float]:
    """Convert GROMACS (v1, v2) to (sigma_nm, epsilon_kj) using comb-rule."""
    if comb_rule in (2, 3):
        return v1, v2
    # comb_rule == 1: v1 = C6 (kJ mol^-1 nm^6), v2 = C12 (kJ mol^-1 nm^12)
    if v1 > 0.0 and v2 > 0.0:
        sigma = (v2 / v1) ** (1.0 / 6.0)
        epsilon = (v1 * v1) / (4.0 * v2)
        return sigma, epsilon
    return 0.0, 0.0


def classify_martini3_bead(
    atype: str,
    atomtype_spec: Optional[AtomTypeSpec] = None,
    mass: Optional[float] = None,
    is_vsite_node: bool = False,
    radius_mode: str = "sigma_half",
) -> Tuple[BeadClass, BeadSize, float, bool]:
    """Classify a Martini 3 bead type into (class, size, radius_nm, is_vsite).

    Args:
        atype: GROMACS atom type string (e.g. 'SP2a', 'TC5', 'Q5n', 'Protein_1').
        atomtype_spec: Optional parsed entry from [ atomtypes ].
        mass: Optional bead mass from [ atoms ].
        is_vsite_node: True if the bead appears as a site in [ virtual_sites* ].
        radius_mode: 'sigma_half' (sigma / 2) or 'rmin_half' (2^(1/6) * sigma / 2).
    """
    eff_mass = mass if mass is not None else (atomtype_spec.mass if atomtype_spec else None)
    vsite_flag = (
        is_vsite_node
        or (atomtype_spec is not None and atomtype_spec.ptype.upper() in ("V", "D"))
        or (eff_mass is not None and eff_mass == 0.0)
    )
    if vsite_flag:
        return BeadClass.VIRTUAL, BeadSize.VIRTUAL, 0.0, True

    upper = atype.upper()
    if upper in _WATER_TYPES:
        size = (
            BeadSize.SMALL
            if upper.startswith("S")
            else BeadSize.TINY if upper.startswith("T") else BeadSize.REGULAR
        )
        sigma = _resolve_sigma(size, atomtype_spec)
        return BeadClass.WATER, size, _sigma_to_radius(sigma, radius_mode), False

    if upper in _DIVALENT_ION_TYPES:
        size = (
            BeadSize.SMALL
            if upper.startswith("S")
            else BeadSize.TINY if upper.startswith("T") else BeadSize.REGULAR
        )
        sigma = _resolve_sigma(size, atomtype_spec)
        return BeadClass.DIVALENT, size, _sigma_to_radius(sigma, radius_mode), False

    if upper in _MONOVALENT_ION_TYPES:
        sigma = _resolve_sigma(BeadSize.TINY, atomtype_spec)
        return BeadClass.CHARGED, BeadSize.TINY, _sigma_to_radius(sigma, radius_mode), False

    match = _M3_BEAD_RE.match(atype)
    if match:
        size_char = match.group("size")
        cls_char = match.group("cls")
        size = (
            BeadSize.SMALL
            if size_char == "S"
            else BeadSize.TINY if size_char == "T" else BeadSize.REGULAR
        )
        bclass = _CHAR_TO_BEAD_CLASS.get(cls_char, BeadClass.OTHER)
        sigma = _resolve_sigma(size, atomtype_spec)
        return bclass, size, _sigma_to_radius(sigma, radius_mode), False

    # Fallback for custom/Go bead names that are real beads (e.g. OLIVES or custom CG)
    sigma = _resolve_sigma(BeadSize.REGULAR, atomtype_spec)
    return BeadClass.OTHER, BeadSize.REGULAR, _sigma_to_radius(sigma, radius_mode), False


def _resolve_sigma(size: BeadSize, spec: Optional[AtomTypeSpec]) -> float:
    if spec is not None and spec.sigma_nm > 0.0:
        return spec.sigma_nm
    return MARTINI3_SIGMA_NM[size]


def _sigma_to_radius(sigma_nm: float, radius_mode: str) -> float:
    if radius_mode == "rmin_half":
        return 0.5 * _TWO_TO_ONE_SIXTH * sigma_nm
    return 0.5 * sigma_nm


# ---------------------------------------------------------------------------
# GROMACS Preprocessor (Handles #include, #define, #ifdef, Side-Channel Tags)
# ---------------------------------------------------------------------------


@dataclass
class _PreprocessedData:
    comb_rule: int = 2
    system_name: str = "MartiniSystem"
    atomtypes: Dict[str, AtomTypeSpec] = field(default_factory=dict)
    nonbond_params: List[NonbondParam] = field(default_factory=list)
    molecules: List[Tuple[str, int]] = field(default_factory=list)
    # Ordered list of (moltype_name, list_of_itp_lines) for vermouth.read_itp
    molecule_blocks_lines: List[Tuple[str, List[str]]] = field(default_factory=list)
    # Side-channel metadata keyed by moltype_name:
    # bond_tags[(i_1based, j_1based)] -> set of tags ("elastic", "go", "disulfide")
    bond_tags: Dict[str, Dict[Tuple[int, int], Set[str]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(set))
    )
    # vsite_hosts[moltype][vsite_1based] -> list of constructing 1-based atom indices
    vsite_hosts: Dict[str, Dict[int, List[int]]] = field(
        default_factory=lambda: defaultdict(dict)
    )


class _GmxPreprocessor:
    """Flattens GROMACS .top/.itp trees and isolates molecule blocks for vermouth."""

    def __init__(
        self,
        defines: Optional[Iterable[str]] = None,
        include_dirs: Optional[Iterable[Path]] = None,
    ) -> None:
        self.defines: Set[str] = set(defines or ())
        self.include_dirs: List[Path] = [Path(p).resolve() for p in (include_dirs or ())]
        self.data = _PreprocessedData()
        self._current_section: Optional[str] = None
        self._current_moltype: Optional[str] = None
        self._current_mol_lines: Optional[List[str]] = None
        self._active_ifdef_stack: List[Tuple[str, bool]] = []  # (symbol, is_active)

    def parse_file(self, filepath: Path) -> _PreprocessedData:
        self._process_file(Path(filepath).resolve())
        self._flush_current_molecule()
        return self.data

    def _resolve_include(self, target: str, parent_dir: Path) -> Path:
        candidates = [parent_dir / target, *[d / target for d in self.include_dirs]]
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
        raise FileNotFoundError(
            f"Could not resolve GROMACS #include '{target}' from '{parent_dir}' "
            f"or include_dirs={self.include_dirs}"
        )

    def _is_branch_active(self) -> bool:
        return all(active for _, active in self._active_ifdef_stack)

    def _in_elastic_ifdef(self) -> bool:
        return any(
            active and any(tok in sym.upper() for tok in ("RUBBER", "ELASTIC", "EN_"))
            for sym, active in self._active_ifdef_stack
        )

    def _in_go_ifdef(self) -> bool:
        return any(
            active and "GO" in sym.upper()
            for sym, active in self._active_ifdef_stack
        )

    def _flush_current_molecule(self) -> None:
        if self._current_moltype is not None and self._current_mol_lines:
            self.data.molecule_blocks_lines.append(
                (self._current_moltype, self._current_mol_lines)
            )
        self._current_moltype = None
        self._current_mol_lines = None

    def _process_file(self, filepath: Path) -> None:
        parent_dir = filepath.parent
        local_depth = len(self._active_ifdef_stack)

        with filepath.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue

                # Preprocessor directives
                if stripped.startswith("#"):
                    self._handle_directive(stripped, parent_dir)
                    continue

                if not self._is_branch_active():
                    continue

                # Split inline comment while keeping it for keyword inspection
                if ";" in stripped:
                    code_part, comment_part = stripped.split(";", 1)
                    code_part = code_part.strip()
                    comment_part = comment_part.strip()
                else:
                    code_part, comment_part = stripped, ""

                if not code_part:
                    continue

                sec_match = _SECTION_RE.match(code_part)
                if sec_match:
                    sec_name = sec_match.group(1).strip().lower()
                    self._handle_section_header(sec_name)
                    continue

                self._handle_data_line(code_part, comment_part)

        # Guard against unclosed #ifdef inside an included file
        del self._active_ifdef_stack[local_depth:]

    def _handle_directive(self, line: str, parent_dir: Path) -> None:
        parts = line.split()
        directive = parts[0].lower()

        if directive == "#ifdef" and len(parts) >= 2:
            sym = parts[1]
            self._active_ifdef_stack.append((sym, sym in self.defines))
            return
        if directive == "#ifndef" and len(parts) >= 2:
            sym = parts[1]
            self._active_ifdef_stack.append((sym, sym not in self.defines))
            return
        if directive == "#else":
            if self._active_ifdef_stack:
                sym, was_active = self._active_ifdef_stack[-1]
                self._active_ifdef_stack[-1] = (sym, not was_active)
            return
        if directive == "#endif":
            if self._active_ifdef_stack:
                self._active_ifdef_stack.pop()
            return

        if not self._is_branch_active():
            return

        if directive == "#define" and len(parts) >= 2:
            self.defines.add(parts[1])
        elif directive == "#undef" and len(parts) >= 2:
            self.defines.discard(parts[1])
        elif directive == "#include":
            inc_match = _INCLUDE_RE.match(line)
            if inc_match:
                inc_path = self._resolve_include(inc_match.group(1), parent_dir)
                self._process_file(inc_path)

    def _handle_section_header(self, sec_name: str) -> None:
        if sec_name == "moleculetype":
            self._flush_current_molecule()
            self._current_section = "moleculetype"
            self._current_mol_lines = ["[ moleculetype ]"]
            return

        if sec_name in _GLOBAL_SECTIONS:
            self._flush_current_molecule()
            self._current_section = sec_name
            return

        self._current_section = sec_name
        if self._current_mol_lines is not None:
            self._current_mol_lines.append(f"[ {sec_name} ]")

    def _handle_data_line(self, code: str, comment: str) -> None:
        sec = self._current_section
        if sec is None:
            return

        tokens = code.split()
        if not tokens:
            return

        # --- Global / force-field sections ---
        if sec == "defaults":
            if len(tokens) >= 2:
                self.data.comb_rule = int(tokens[1])
            return

        if sec == "atomtypes":
            self._parse_atomtype_line(tokens)
            return

        if sec == "nonbond_params":
            self._parse_nonbond_param_line(tokens)
            return

        if sec == "system":
            self.data.system_name = code
            return

        if sec == "molecules":
            if len(tokens) >= 2:
                self.data.molecules.append((tokens[0], int(tokens[1])))
            return

        if sec in _GLOBAL_SECTIONS:
            return

        # --- Molecule-scoped sections (forwarded to vermouth.read_itp) ---
        if self._current_mol_lines is None:
            return

        if sec == "moleculetype":
            self._current_moltype = tokens[0]
            self._current_mol_lines.append(code)
            return

        # Record side-channel annotations before passing clean lines to vermouth
        if sec == "bonds" and self._current_moltype and len(tokens) >= 2:
            self._record_bond_tags(tokens, comment)
        elif sec in _VSITE_SECTIONS and self._current_moltype:
            self._record_vsite(sec, tokens)

        self._current_mol_lines.append(code)

    def _parse_atomtype_line(self, tokens: List[str]) -> None:
        # GROMACS [ atomtypes ] supports 6 or 7+ columns (with optional atomic number)
        # Format A (6 cols): name  mass  charge  ptype  V  W
        # Format B (7 cols): name  at.num  mass  charge  ptype  V  W
        # Format C (7 cols): name  bond_type  mass  charge  ptype  V  W
        if len(tokens) < 6:
            return
        name = tokens[0]
        ptype_idx = None
        for idx in (3, 4):
            if idx < len(tokens) and tokens[idx].upper() in ("A", "V", "D", "S"):
                ptype_idx = idx
                break
        if ptype_idx is None or ptype_idx + 2 >= len(tokens):
            return
        try:
            mass = float(tokens[ptype_idx - 2])
            charge = float(tokens[ptype_idx - 1])
            ptype = tokens[ptype_idx].upper()
            v1 = float(tokens[ptype_idx + 1])
            v2 = float(tokens[ptype_idx + 2])
        except ValueError:
            return
        sigma, eps = _lj_from_comb_rule(self.data.comb_rule, v1, v2)
        self.data.atomtypes[name] = AtomTypeSpec(
            name=name,
            mass=mass,
            charge=charge,
            ptype=ptype,
            sigma_nm=sigma,
            epsilon_kj=eps,
        )

    def _parse_nonbond_param_line(self, tokens: List[str]) -> None:
        # Format: i_type  j_type  funct  V(sigma/C6)  W(eps/C12)
        if len(tokens) < 5:
            return
        try:
            funct = int(tokens[2])
            v1 = float(tokens[3])
            v2 = float(tokens[4])
        except ValueError:
            return
        sigma, eps = _lj_from_comb_rule(self.data.comb_rule, v1, v2)
        self.data.nonbond_params.append(
            NonbondParam(
                type_i=tokens[0],
                type_j=tokens[1],
                funct=funct,
                sigma_nm=sigma,
                epsilon_kj=eps,
            )
        )

    def _record_bond_tags(self, tokens: List[str], comment: str) -> None:
        try:
            i, j = int(tokens[0]), int(tokens[1])
        except ValueError:
            return
        pair = (min(i, j), max(i, j))
        tags = self.data.bond_tags[self._current_moltype][pair]
        comment_low = comment.lower()

        if self._in_elastic_ifdef() or "rubber" in comment_low or "elastic" in comment_low:
            tags.add("elastic")
        if self._in_go_ifdef() or "go_bond" in comment_low or "go-bond" in comment_low:
            tags.add("go")
        if "disulfide" in comment_low or "cys" in comment_low:
            tags.add("disulfide")

    def _record_vsite(self, section: str, tokens: List[str]) -> None:
        mol = self._current_moltype
        assert mol is not None
        try:
            site_idx = int(tokens[0])
        except ValueError:
            return

        hosts: List[int] = []
        if section == "virtual_sitesn":
            # Format: site  funct  from_1 [from_2 ...]
            # For funct == 3 (FAD/weights), tokens alternate (atom, weight); take ints.
            funct = int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 1
            raw_args = tokens[2:]
            if funct == 3:
                raw_args = raw_args[0::2]
            for tok in raw_args:
                if tok.isdigit():
                    hosts.append(int(tok))
        elif section == "virtual_sites1":
            if len(tokens) >= 2 and tokens[1].isdigit():
                hosts.append(int(tokens[1]))
        elif section in ("virtual_sites2", "dummies2"):
            hosts = [int(t) for t in tokens[1:3] if t.isdigit()]
        elif section in ("virtual_sites3", "dummies3"):
            hosts = [int(t) for t in tokens[1:4] if t.isdigit()]
        elif section in ("virtual_sites4", "dummies4"):
            hosts = [int(t) for t in tokens[1:5] if t.isdigit()]

        if hosts:
            self.data.vsite_hosts[mol][site_idx] = hosts


# ---------------------------------------------------------------------------
# Edge Accumulator (Deduplication with Priority + Bitmask)
# ---------------------------------------------------------------------------


@dataclass
class _EdgeRecord:
    primary_type: EdgeType
    flags: EdgeFlags
    r0: float
    k: float
    epsilon: float


class _EdgeAccumulator:
    """Collects edges into unique (u < v) pairs with priority & bitmask flags."""

    def __init__(self) -> None:
        self._edges: Dict[Tuple[int, int], _EdgeRecord] = {}

    def add(
        self,
        u: int,
        v: int,
        etype: EdgeType,
        r0: float = 0.0,
        k: float = 0.0,
        epsilon: float = 0.0,
    ) -> None:
        if u == v:
            return
        pair = (u, v) if u < v else (v, u)
        flag = _EDGE_TYPE_TO_FLAG[etype]
        existing = self._edges.get(pair)

        if existing is None:
            self._edges[pair] = _EdgeRecord(
                primary_type=etype,
                flags=flag,
                r0=r0,
                k=k,
                epsilon=epsilon,
            )
            return

        existing.flags |= flag
        # Lower enum integer = higher structural priority (COVALENT > CONSTRAINT > ELASTIC > GO > VSITE)
        if etype < existing.primary_type:
            existing.primary_type = etype
            if r0 > 0.0:
                existing.r0 = r0
            if k > 0.0:
                existing.k = k
        if etype == EdgeType.GO and epsilon > existing.epsilon:
            existing.epsilon = epsilon
            if existing.r0 == 0.0 and r0 > 0.0:
                existing.r0 = r0

    def to_arrays(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self._edges)
        if n == 0:
            return (
                np.empty((0, 2), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        indices = np.empty((n, 2), dtype=np.int32)
        types = np.empty((n,), dtype=np.int32)
        flags = np.empty((n,), dtype=np.int32)
        r0 = np.empty((n,), dtype=np.float32)
        k = np.empty((n,), dtype=np.float32)
        eps = np.empty((n,), dtype=np.float32)

        for idx, ((u, v), rec) in enumerate(self._edges.items()):
            indices[idx, 0] = u
            indices[idx, 1] = v
            types[idx] = int(rec.primary_type)
            flags[idx] = int(rec.flags)
            r0[idx] = rec.r0
            k[idx] = rec.k
            eps[idx] = rec.epsilon

        return indices, types, flags, r0, k, eps


# ---------------------------------------------------------------------------
# Main Vermouth Topology Parser
# ---------------------------------------------------------------------------


class MartiniTopologyParser:
    """Parses GROMACS .top or .itp files using Vermouth into Martini 3 edge/bead arrays."""

    def __init__(
        self,
        defines: Optional[Iterable[str]] = ("GO_VIRT", "RUBBER_BANDS"),
        include_dirs: Optional[Iterable[Path]] = None,
        radius_mode: str = "sigma_half",
        map_go_to_host_beads: bool = True,
        include_vsite_edges: bool = False,
        elastic_bb_seq_sep: int = 3,
    ) -> None:
        """Configure the parser.

        Args:
            defines: Preprocessor macros enabled by default (enables Go & rubber bands).
            include_dirs: Extra search directories for GROMACS #include resolution.
            radius_mode: 'sigma_half' (sigma / 2) or 'rmin_half' (2^(1/6) * sigma / 2).
            map_go_to_host_beads: If True, Go contacts between virtual sites are routed
                directly onto their parent backbone beads (cleaner rendering in Blender).
            include_vsite_edges: If True, emits EDGE_VSITE links between virtual sites
                and their constructing beads (analogous to MartiniGlass default behavior).
            elastic_bb_seq_sep: Minimum residue sequence separation |res_i - res_j| used
                to detect Martini 3 funct=1 BB-BB elastic bonds if tags/funct=6 are absent.
        """
        self.defines = tuple(defines or ())
        self.include_dirs = tuple(include_dirs or ())
        self.radius_mode = radius_mode
        self.map_go_to_host_beads = map_go_to_host_beads
        self.include_vsite_edges = include_vsite_edges
        self.elastic_bb_seq_sep = elastic_bb_seq_sep

    def parse(self, topology_path: str | Path) -> MartiniTopology:
        """Parse a .top (full system) or standalone .itp (single molecule) file."""
        path = Path(topology_path).resolve()
        preproc = _GmxPreprocessor(
            defines=self.defines,
            include_dirs=[path.parent, *self.include_dirs],
        )
        raw = preproc.parse_file(path)

        # Feed each [ moleculetype ] block through vermouth.gmx.itp_read.read_itp
        ff = ForceField(name="martini3_parsed")
        for mol_name, mol_lines in raw.molecule_blocks_lines:
            read_itp(mol_lines, ff)

        # Build MoleculeTopology templates for every parsed Vermouth Block
        mol_templates: Dict[str, MoleculeTopology] = {}
        for mol_name, block in ff.blocks.items():
            mol_templates[mol_name] = self._extract_block_topology(
                mol_name=mol_name,
                block=block,
                raw=raw,
            )

        # Determine molecule instantiation list:
        # For .top files use [ molecules ]; for standalone .itp files instantiate 1x each block.
        if raw.molecules:
            mol_counts = raw.molecules
        else:
            mol_counts = [(name, 1) for name in mol_templates.keys()]

        return self._assemble_system(
            system_name=raw.system_name,
            mol_counts=mol_counts,
            mol_templates=mol_templates,
            force_field=ff,
        )

    def _extract_block_topology(
        self,
        mol_name: str,
        block: Block,
        raw: _PreprocessedData,
    ) -> MoleculeTopology:
        # Preserve exact [ atoms ] declaration order from Vermouth Block
        node_keys = list(block.nodes)
        n_beads = len(node_keys)
        node_to_local = {key: idx for idx, key in enumerate(node_keys)}

        vsite_hosts_1based = raw.vsite_hosts.get(mol_name, {})
        vsite_local_set = {s - 1 for s in vsite_hosts_1based if 1 <= s <= n_beads}

        atom_names: List[str] = []
        atom_types: List[str] = []
        res_names: List[str] = []
        res_ids = np.zeros(n_beads, dtype=np.int32)
        bead_class_ids = np.zeros(n_beads, dtype=np.int32)
        bead_size_ids = np.zeros(n_beads, dtype=np.int32)
        bead_radii = np.zeros(n_beads, dtype=np.float32)
        bead_charges = np.zeros(n_beads, dtype=np.float32)
        is_vsite = np.zeros(n_beads, dtype=bool)

        # Map custom/virtual atomtypes -> local bead indices for Go-Martini resolution
        atype_to_local_indices: Dict[str, List[int]] = defaultdict(list)

        for local_idx, node_key in enumerate(node_keys):
            attrs = block.nodes[node_key]
            atype = str(attrs.get("atype", "P1"))
            aname = str(attrs.get("atomname", f"B{local_idx + 1}"))
            rname = str(attrs.get("resname", mol_name[:4]))
            resid = int(attrs.get("resid", 1))
            charge = float(attrs.get("charge", 0.0))
            mass = float(attrs["mass"]) if "mass" in attrs and attrs["mass"] is not None else None

            spec = raw.atomtypes.get(atype)
            bclass, bsize, radius, vflag = classify_martini3_bead(
                atype=atype,
                atomtype_spec=spec,
                mass=mass,
                is_vsite_node=(local_idx in vsite_local_set),
                radius_mode=self.radius_mode,
            )

            atom_names.append(aname)
            atom_types.append(atype)
            res_names.append(rname)
            res_ids[local_idx] = resid
            bead_class_ids[local_idx] = int(bclass)
            bead_size_ids[local_idx] = int(bsize)
            bead_radii[local_idx] = radius
            bead_charges[local_idx] = charge
            is_vsite[local_idx] = vflag
            atype_to_local_indices[atype].append(local_idx)

        acc = _EdgeAccumulator()
        bond_tags = raw.bond_tags.get(mol_name, {})

        # 1. Extract [ bonds ] -> COVALENT vs ELASTIC vs GO
        for inter in block.interactions.get("bonds", []):
            if len(inter.atoms) < 2:
                continue
            u = node_to_local.get(inter.atoms[0])
            v = node_to_local.get(inter.atoms[1])
            if u is None or v is None:
                continue

            funct, r0, k = self._parse_bond_params(inter.parameters)
            pair_1based = (min(u, v) + 1, max(u, v) + 1)
            tags = bond_tags.get(pair_1based, set())
            meta = inter.meta or {}

            etype = self._classify_bond(
                u=u,
                v=v,
                funct=funct,
                meta=meta,
                tags=tags,
                atom_names=atom_names,
                res_names=res_names,
                res_ids=res_ids,
            )
            acc.add(u, v, etype=etype, r0=r0, k=k)

        # 2. Extract [ constraints ] -> CONSTRAINT
        for inter in block.interactions.get("constraints", []):
            if len(inter.atoms) < 2:
                continue
            u = node_to_local.get(inter.atoms[0])
            v = node_to_local.get(inter.atoms[1])
            if u is None or v is None:
                continue
            r0 = self._safe_float(inter.parameters, idx=1, default=0.0)
            acc.add(u, v, etype=EdgeType.CONSTRAINT, r0=r0, k=0.0)

        # 3. Extract Go-Martini contacts from [ nonbond_params ] (go_nbparams.itp)
        self._extract_go_nonbond_contacts(
            acc=acc,
            raw=raw,
            n_beads=n_beads,
            atype_to_local_indices=atype_to_local_indices,
            vsite_hosts_1based=vsite_hosts_1based,
            is_vsite=is_vsite,
        )

        # 4. Extract direct [ pairs ] Go contacts (e.g. OLIVES / pair-based LJ Go)
        for inter in block.interactions.get("pairs", []):
            if len(inter.atoms) < 2:
                continue
            u = node_to_local.get(inter.atoms[0])
            v = node_to_local.get(inter.atoms[1])
            if u is None or v is None:
                continue
            # Only treat [ pairs ] with explicit LJ parameters (v1, v2) as Go contacts
            if len(inter.parameters) >= 3:
                v1 = self._safe_float(inter.parameters, idx=1, default=0.0)
                v2 = self._safe_float(inter.parameters, idx=2, default=0.0)
                sigma, eps = _lj_from_comb_rule(raw.comb_rule, v1, v2)
                if eps > 0.0:
                    acc.add(u, v, etype=EdgeType.GO, r0=sigma, k=0.0, epsilon=eps)

        # 5. Optional virtual site construction edges
        if self.include_vsite_edges:
            for site_1based, hosts_1based in vsite_hosts_1based.items():
                u = site_1based - 1
                if not (0 <= u < n_beads):
                    continue
                for h_1based in hosts_1based:
                    v = h_1based - 1
                    if 0 <= v < n_beads:
                        acc.add(u, v, etype=EdgeType.VSITE)

        edge_indices, edge_types, edge_flags, edge_r0, edge_k, edge_eps = acc.to_arrays()
        return MoleculeTopology(
            name=mol_name,
            n_beads=n_beads,
            atom_names=atom_names,
            atom_types=atom_types,
            res_names=res_names,
            res_ids=res_ids,
            bead_class_ids=bead_class_ids,
            bead_size_ids=bead_size_ids,
            bead_radii=bead_radii,
            bead_charges=bead_charges,
            is_vsite=is_vsite,
            edge_indices=edge_indices,
            edge_types=edge_types,
            edge_flags=edge_flags,
            edge_r0=edge_r0,
            edge_k=edge_k,
            edge_epsilon=edge_eps,
        )

    def _classify_bond(
        self,
        u: int,
        v: int,
        funct: int,
        meta: dict,
        tags: Set[str],
        atom_names: List[str],
        res_names: List[str],
        res_ids: np.ndarray,
    ) -> EdgeType:
        # Explicit Go tag inside [ bonds ] (rare harmonic-Go variants)
        if "go" in tags:
            return EdgeType.GO

        # Explicit disulfide bridge stays covalent
        if "disulfide" in tags or (
            res_names[u] == "CYS"
            and res_names[v] == "CYS"
            and atom_names[u] == "SC1"
            and atom_names[v] == "SC1"
        ):
            return EdgeType.COVALENT

        # Martini 3 martinize2 standard elastic network uses GROMACS funct=6
        # (harmonic potential without non-bonded exclusion)
        if funct == 6:
            return EdgeType.ELASTIC

        # Explicit #ifdef RUBBER_BANDS or inline comment markers
        ifdef_meta = str(meta.get("ifdef", "")).upper()
        comment_meta = str(meta.get("comment", "")).lower()
        if (
            "elastic" in tags
            or "RUBBER" in ifdef_meta
            or "ELASTIC" in ifdef_meta
            or "rubber" in comment_meta
            or "elastic" in comment_meta
        ):
            return EdgeType.ELASTIC

        # Martini 3 fallback: funct=1 bond between distant backbone beads (|i - j| >= 3)
        if (
            funct == 1
            and atom_names[u] == "BB"
            and atom_names[v] == "BB"
            and abs(int(res_ids[u]) - int(res_ids[v])) >= self.elastic_bb_seq_sep
        ):
            return EdgeType.ELASTIC

        return EdgeType.COVALENT

    def _extract_go_nonbond_contacts(
        self,
        acc: _EdgeAccumulator,
        raw: _PreprocessedData,
        n_beads: int,
        atype_to_local_indices: Dict[str, List[int]],
        vsite_hosts_1based: Dict[int, List[int]],
        is_vsite: np.ndarray,
    ) -> None:
        # Identify candidate Go atomtypes belonging to this molecule:
        # either virtual site atomtypes or non-canonical custom bead types
        go_candidate_types: Set[str] = set()
        for atype, local_idxs in atype_to_local_indices.items():
            if any(is_vsite[idx] for idx in local_idxs):
                go_candidate_types.add(atype)
            elif not _M3_BEAD_RE.match(atype) and atype.upper() not in (
                _WATER_TYPES | _DIVALENT_ION_TYPES | _MONOVALENT_ION_TYPES
            ):
                go_candidate_types.add(atype)

        if not go_candidate_types:
            return

        for nb in raw.nonbond_params:
            if nb.epsilon_kj <= 0.0:
                continue
            if nb.type_i not in go_candidate_types or nb.type_j not in go_candidate_types:
                continue

            idxs_i = atype_to_local_indices.get(nb.type_i, ())
            idxs_j = atype_to_local_indices.get(nb.type_j, ())

            for u_raw in idxs_i:
                u = self._resolve_go_endpoint(u_raw, vsite_hosts_1based, n_beads)
                for v_raw in idxs_j:
                    v = self._resolve_go_endpoint(v_raw, vsite_hosts_1based, n_beads)
                    if u != v:
                        acc.add(
                            u,
                            v,
                            etype=EdgeType.GO,
                            r0=nb.sigma_nm,
                            k=0.0,
                            epsilon=nb.epsilon_kj,
                        )

    def _resolve_go_endpoint(
        self,
        local_idx: int,
        vsite_hosts_1based: Dict[int, List[int]],
        n_beads: int,
    ) -> int:
        if not self.map_go_to_host_beads:
            return local_idx
        hosts = vsite_hosts_1based.get(local_idx + 1)
        if hosts:
            host_local = hosts[0] - 1
            if 0 <= host_local < n_beads:
                return host_local
        return local_idx

    def _assemble_system(
        self,
        system_name: str,
        mol_counts: List[Tuple[str, int]],
        mol_templates: Dict[str, MoleculeTopology],
        force_field: ForceField,
    ) -> MartiniTopology:
        # Compute exact total sizes up front for single-allocation NumPy concatenation
        resolved_blocks: List[Tuple[MoleculeTopology, int]] = []
        total_beads = 0
        total_edges = 0

        for mol_name, count in mol_counts:
            if count <= 0:
                continue
            tmpl = mol_templates.get(mol_name)
            if tmpl is None:
                raise KeyError(
                    f"Molecule '{mol_name}' listed in [ molecules ] was not found "
                    f"in any included .itp file. Available: {sorted(mol_templates)}"
                )
            resolved_blocks.append((tmpl, count))
            total_beads += tmpl.n_beads * count
            total_edges += len(tmpl.edge_indices) * count

        atom_names: List[str] = []
        atom_types: List[str] = []
        res_names: List[str] = []
        mol_names: List[str] = []

        mol_ids = np.empty(total_beads, dtype=np.int32)
        res_ids = np.empty(total_beads, dtype=np.int32)
        bead_class_ids = np.empty(total_beads, dtype=np.int32)
        bead_size_ids = np.empty(total_beads, dtype=np.int32)
        bead_radii = np.empty(total_beads, dtype=np.float32)
        bead_charges = np.empty(total_beads, dtype=np.float32)
        is_vsite = np.empty(total_beads, dtype=bool)

        edge_indices = np.empty((total_edges, 2), dtype=np.int32)
        edge_types = np.empty(total_edges, dtype=np.int32)
        edge_flags = np.empty(total_edges, dtype=np.int32)
        edge_r0 = np.empty(total_edges, dtype=np.float32)
        edge_k = np.empty(total_edges, dtype=np.float32)
        edge_epsilon = np.empty(total_edges, dtype=np.float32)

        bead_cursor = 0
        edge_cursor = 0
        mol_instance_id = 0

        for tmpl, count in resolved_blocks:
            nb = tmpl.n_beads
            ne = len(tmpl.edge_indices)
            span_b = nb * count
            span_e = ne * count

            # Tile per-bead arrays across all copies of this molecule type
            res_ids[bead_cursor : bead_cursor + span_b] = np.tile(tmpl.res_ids, count)
            bead_class_ids[bead_cursor : bead_cursor + span_b] = np.tile(
                tmpl.bead_class_ids, count
            )
            bead_size_ids[bead_cursor : bead_cursor + span_b] = np.tile(
                tmpl.bead_size_ids, count
            )
            bead_radii[bead_cursor : bead_cursor + span_b] = np.tile(
                tmpl.bead_radii, count
            )
            bead_charges[bead_cursor : bead_cursor + span_b] = np.tile(
                tmpl.bead_charges, count
            )
            is_vsite[bead_cursor : bead_cursor + span_b] = np.tile(tmpl.is_vsite, count)
            mol_ids[bead_cursor : bead_cursor + span_b] = np.repeat(
                np.arange(mol_instance_id, mol_instance_id + count, dtype=np.int32),
                nb,
            )

            atom_names.extend(tmpl.atom_names * count)
            atom_types.extend(tmpl.atom_types * count)
            res_names.extend(tmpl.res_names * count)
            mol_names.extend([tmpl.name] * span_b)

            # Vectorized edge index offset tiling: (count, ne, 2) -> (count * ne, 2)
            if ne > 0:
                offsets = (
                    bead_cursor + np.arange(count, dtype=np.int32) * nb
                )[:, None, None]
                tiled_edges = (tmpl.edge_indices[None, :, :] + offsets).reshape(-1, 2)
                edge_indices[edge_cursor : edge_cursor + span_e] = tiled_edges
                edge_types[edge_cursor : edge_cursor + span_e] = np.tile(
                    tmpl.edge_types, count
                )
                edge_flags[edge_cursor : edge_cursor + span_e] = np.tile(
                    tmpl.edge_flags, count
                )
                edge_r0[edge_cursor : edge_cursor + span_e] = np.tile(
                    tmpl.edge_r0, count
                )
                edge_k[edge_cursor : edge_cursor + span_e] = np.tile(tmpl.edge_k, count)
                edge_epsilon[edge_cursor : edge_cursor + span_e] = np.tile(
                    tmpl.edge_epsilon, count
                )

            bead_cursor += span_b
            edge_cursor += span_e
            mol_instance_id += count

        return MartiniTopology(
            system_name=system_name,
            n_beads=total_beads,
            n_edges=total_edges,
            molecule_counts=mol_counts,
            atom_names=atom_names,
            atom_types=atom_types,
            res_names=res_names,
            mol_names=mol_names,
            mol_ids=mol_ids,
            res_ids=res_ids,
            bead_class_ids=bead_class_ids,
            bead_size_ids=bead_size_ids,
            bead_radii=bead_radii,
            bead_charges=bead_charges,
            is_vsite=is_vsite,
            edge_indices=edge_indices,
            edge_types=edge_types,
            edge_flags=edge_flags,
            edge_r0=edge_r0,
            edge_k=edge_k,
            edge_epsilon=edge_epsilon,
            force_field=force_field,
        )

    @staticmethod
    def _parse_bond_params(params: Sequence[str]) -> Tuple[int, float, float]:
        funct = 1
        if params:
            try:
                funct = int(params[0])
            except ValueError:
                funct = 1
        r0 = MartiniTopologyParser._safe_float(params, idx=1, default=0.0)
        k = MartiniTopologyParser._safe_float(params, idx=2, default=0.0)
        return funct, r0, k

    @staticmethod
    def _safe_float(params: Sequence[str], idx: int, default: float = 0.0) -> float:
        if idx >= len(params):
            return default
        try:
            val = float(params[idx])
            return val if math.isfinite(val) else default
        except ValueError:
            return default