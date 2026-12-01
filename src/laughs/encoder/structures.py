import re
import warnings
from functools import cmp_to_key
from typing import Optional, Tuple, List, Set, Dict, Any
from collections import Counter, deque
from dataclasses import dataclass, field

import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler

from .fragmenter import fragmentation
from .patterns import charge_token, get_fragment_type, template_charged_atoms
from .utils import (
    get_aromatic_atoms,
    get_atomic_numbers_sorted,
    get_connection_label_count,
    get_heavy_atom_count,
    prepare_mol,
    strip_suffix,
)


DEBUG_WARNINGS = False


def set_debug(debug: bool):
    global DEBUG_WARNINGS
    DEBUG_WARNINGS = bool(debug)


@dataclass
class BridgeInfo:
    """Information about a bridge connecting two bridgehead atoms."""
    endpoint1: int                  # bridgehead atom_idx (smaller locant)
    endpoint2: int                  # bridgehead atom_idx (larger locant)
    path_atoms: List[int]           # bridge path atom indices (excluding endpoints)
    endpoint1_locant: int = 0
    endpoint2_locant: int = 0
    path_locants: List[int] = field(default_factory=list)


@dataclass
class SpiroInfo:
    """Information about a spiro ring connected via a single shared atom."""
    spiro_center: int               # shared atom_idx (spiro center)
    ring_atoms: List[int]           # atoms in the spiro ring (excluding center, in order)
    spiro_center_locant: int = 0
    ring_locants: List[int] = field(default_factory=list)
    fused_ring_ids: List[int] = field(default_factory=list)  # ring IDs fused to this spiro ring
    bridged_ring_ids: List[int] = field(default_factory=list)  # ring IDs bridged to this spiro ring
    # True when this "spiro" ring actually shares additional atoms (beyond
    # the spiro center) with already-emitted rings. Such rings are not
    # genuine spiros — the writer emits them as one or more `bridged { ... }`
    # blocks (one per contiguous sub-path of new atoms between two
    # already-indexed bridgeheads), so the decoder rebuilds the correct
    # cycle using both the pre-emitted parent ring and the new bridge bond
    # closures.
    is_false_spiro: bool = False
    # Atoms in `ring_atoms` that were already indexed BEFORE this spiro
    # was detected (i.e. shared with previously-emitted rings). For a
    # false spiro these are the additional bridgeheads beyond the spiro
    # center; the writer uses them to split the spiro cycle into bridge
    # sub-paths.
    pre_indexed_extras: List[int] = field(default_factory=list)


class SingleRingNode:
    """
    Represents a single ring in a ring system.
    All ring properties are computed once at initialization from the molecule.
    """
    
    def __init__(self, ring_id: int, atom_indices: List[int], mol: Chem.Mol):
        """
        Initialize SingleRingNode with all properties computed upfront.
        
        Args:
            ring_id: Unique identifier for this ring
            atom_indices: List of atom indices in this ring (in ring order)
            mol: RDKit molecule object
        """
        self.ring_id = ring_id
        self.atom_indices = list(atom_indices)
        self.atoms = set(atom_indices)
        self.size = len(atom_indices)
        self.mol = mol  # Store mol reference for SMARTS matching
        
        # Compute and store all ring properties from mol
        self._compute_properties(mol)
        
        # Priority attributes (set by RingSystem)
        self.bridgehead_count: int = 0
        self.port_count: int = 0

        # Extended priority attributes (set by RingSystem._compute_priorities)
        self._ring_bridgehead_atoms: Set[int] = set()
        self.heavy_atom_count: int = self.size
        self._positional_atomic_numbers: tuple = ()
        self._external_fragment_priority: tuple = ()
        self._substituent_tree_priority: tuple = ()  # T8: child fragment tree priority

        # Pattern matching result (computed lazily but cached)
        self._matched_pattern: Optional[str] = None
        self._pattern_matched: bool = False

        # Captures the atom sequence used the last time this ring was emitted
        # via write(prefix="bridged"). The caller reads it right after to
        # know which bonds were actually described (so subsequent rings can
        # avoid re-describing them and prefer paths through still-missing bonds).
        self._last_emitted_atoms: Optional[List[int]] = None
    
    def _compute_properties(self, mol: Chem.Mol):
        """Compute all ring properties from the molecule."""
        
        # --- Atom properties ---
        self.atom_symbols: List[str] = []
        self.atom_atomic_numbers: List[int] = []
        
        for atom_idx in self.atom_indices:
            atom = mol.GetAtomWithIdx(atom_idx)
            self.atom_symbols.append(atom.GetSymbol())
            self.atom_atomic_numbers.append(atom.GetAtomicNum())
        
        # Element counts
        symbol_counts = Counter(self.atom_symbols)
        self.n_carbons = symbol_counts.get('C', 0)
        self.n_nitrogens = symbol_counts.get('N', 0)
        self.n_oxygens = symbol_counts.get('O', 0)
        self.n_sulfurs = symbol_counts.get('S', 0)
        
        # Sorted atomic numbers (for priority comparison)
        self.atomic_numbers_sorted = tuple(sorted(self.atom_atomic_numbers, reverse=True))
        
        # --- Bond properties ---
        # Find all bonds within the ring (mol is already kekulized by prepare_mol)
        self.ring_bonds: List[Tuple[int, int, str]] = []  # (atom1_idx, atom2_idx, bond_type)
        self.double_bond_count = 0
        self.triple_bond_count = 0

        for i, atom_idx in enumerate(self.atom_indices):
            # Check bond to next atom in ring (cyclic)
            next_idx = self.atom_indices[(i + 1) % self.size]
            bond = mol.GetBondBetweenAtoms(atom_idx, next_idx)

            if bond is not None:
                bond_type = bond.GetBondType()
                if bond_type == Chem.BondType.DOUBLE:
                    bond_type_str = 'double'
                    self.double_bond_count += 1
                elif bond_type == Chem.BondType.TRIPLE:
                    bond_type_str = 'triple'
                    self.triple_bond_count += 1
                else:
                    bond_type_str = 'single'

                self.ring_bonds.append((atom_idx, next_idx, bond_type_str))
        
        # Aromaticity: check using stored aromatic atoms (from before kekulization).
        # For conjugated fused systems, aromatic stabilization can include
        # exocyclic double bonds (e.g., ring-oxo motifs), so account for them
        # in a conservative way.
        aromatic_atoms = get_aromatic_atoms(mol)
        aromatic_atom_count = sum(1 for idx in self.atom_indices if idx in aromatic_atoms)

        exocyclic_double_count = 0
        dummy_double_count = 0
        for atom_idx in self.atom_indices:
            atom = mol.GetAtomWithIdx(atom_idx)
            for neighbor in atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx in self.atoms:
                    continue
                bond = mol.GetBondBetweenAtoms(atom_idx, n_idx)
                if bond and bond.GetBondType() == Chem.BondType.DOUBLE:
                    exocyclic_double_count += 1
                    if neighbor.GetAtomicNum() == 0:
                        dummy_double_count += 1

        # Named aromatic ring patterns must be fully aromatic at the atom level.
        # A looser threshold misclassifies partially aromatic fused systems such as
        # tetralin-like rings as benzene/pyrrole, which then erases saturated
        # bridge carbons during decoding.
        aromatic_by_atoms = (aromatic_atom_count == self.size)

        hetero_count = self.n_nitrogens + self.n_oxygens + self.n_sulfurs
        aromatic_by_conjugation = (
            self.size in (5, 6)
            and aromatic_atom_count >= 2
            and exocyclic_double_count >= 2
            and dummy_double_count >= 2
            and (aromatic_atom_count + dummy_double_count) >= max(self.size - 2, 3)
            and hetero_count >= 1
        )

        self.aromatic_by_atoms = aromatic_by_atoms
        self.aromatic_by_conjugation = aromatic_by_conjugation
        self.is_aromatic = aromatic_by_atoms or aromatic_by_conjugation
        # Display-only flag: use alternating aromatic bond notation ONLY for
        # conjugation-promoted aromaticity cases (fragmented fused systems).
        self._use_aromatic_alternating_display = False
        # A ring is "saturated" only when it has NO multiple bonds at all.
        # Counting only doubles would mis-classify e.g. cyclopropyne
        # ([C]1[C]#[C]1) as cyclopropane and silently lose the triple bond.
        self.is_saturated = (self.double_bond_count == 0 and self.triple_bond_count == 0)
        
        # --- Substituent properties (neighbors outside ring) ---
        self.substituent_info: Dict[int, List[Tuple[int, str]]] = {}  # atom_idx -> [(neighbor_idx, symbol)]
        
        for atom_idx in self.atom_indices:
            atom = mol.GetAtomWithIdx(atom_idx)
            substituents = []
            for neighbor in atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx not in self.atoms and neighbor.GetAtomicNum() != 0:
                    substituents.append((n_idx, neighbor.GetSymbol()))
            if substituents:
                self.substituent_info[atom_idx] = substituents
        
        # --- Port atoms (ring atoms with ANY non-ring neighbor, including dummies) ---
        # These are atoms connected to external fragments (parent or child).
        # Unlike substituent_info, this includes dummy atom connections.
        self.port_atoms: Set[int] = set()
        for atom_idx in self.atom_indices:
            atom = mol.GetAtomWithIdx(atom_idx)
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() not in self.atoms:
                    self.port_atoms.add(atom_idx)
                    break

        # --- Ring adjacency (for traversal) ---
        self.ring_adjacency: Dict[int, List[int]] = {idx: [] for idx in self.atom_indices}
        for atom_idx in self.atom_indices:
            atom = mol.GetAtomWithIdx(atom_idx)
            for neighbor in atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx in self.atoms:
                    self.ring_adjacency[atom_idx].append(n_idx)
    
    def match_ring_pattern(self) -> Optional[str]:
        """
        Match this ring against known patterns using SMARTS.
        Creates a submol from ring atoms only, so R1 constraint always passes
        (each atom belongs to exactly 1 ring in the submol).
        
        Returns:
            Pattern name (e.g., "benzene", "cyclohexane") or None if no match
        """
        if self._pattern_matched:
            return self._matched_pattern
        
        self._pattern_matched = True
        self._matched_pattern = self._match_by_composition()
        return self._matched_pattern
    
    def _match_by_composition(self) -> Optional[str]:
        """
        Match ring pattern by composition (size, atom counts, aromaticity).
        This approach always works, even for fused aromatic systems.
        """
        s = self.size
        c, n, o, su = self.n_carbons, self.n_nitrogens, self.n_oxygens, self.n_sulfurs
        
        # 6-membered rings
        if s == 6:
            if c == 6 and n == 0 and o == 0 and su == 0:
                return 'benzene' if self.is_aromatic else 'cyclohexane' if self.is_saturated else None
            if c == 5 and n == 1 and o == 0 and su == 0:
                return 'pyridine' if self.is_aromatic else 'piperidine' if self.is_saturated else None
            if c == 5 and n == 0 and o == 1 and su == 0:
                return 'pyran' if self.is_aromatic else 'oxane' if self.is_saturated else None
        
        # 5-membered rings
        if s == 5:
            if c == 5 and n == 0 and o == 0 and su == 0:
                # A fused 5-carbon ring can inherit aromatic flags from the
                # broader ring system even when the ring itself has no internal
                # double bonds. In that case it should stay cyclopentane, not
                # cyclopentadiene, because the latter would force a double-bond
                # template during decoding and shift fusion locants.
                if self.double_bond_count > 0 and self.is_aromatic:
                    return 'cyclopentadiene'
                return 'cyclopentane' if self.is_saturated else None
            if c == 4 and n == 1 and o == 0 and su == 0:
                return 'pyrrole' if self.is_aromatic else None
            if c == 4 and n == 0 and o == 1 and su == 0:
                return 'furan' if self.is_aromatic else None
            if c == 4 and n == 0 and o == 0 and su == 1:
                return 'thiophene' if self.is_aromatic else None
        
        # 4-membered rings
        if s == 4 and c == 4 and n == 0 and o == 0 and su == 0:
            return 'cyclobutane' if self.is_saturated else None
        
        # 3-membered rings
        if s == 3 and c == 3 and n == 0 and o == 0 and su == 0:
            return 'cyclopropane' if self.is_saturated else None
        
        return None
    
    def get_priority_key(self) -> tuple:
        """
        Get priority key for ring ordering (8-tier hierarchy).

        T1: Bridgehead count (more = higher priority)
        T2: Port count (more = higher priority)
        T3: Heavy atom count (more = higher priority)
        T4: Sequential atomic numbers descending (higher = higher priority)
        T5: Positional atomic numbers in traversal order (lower indices
            assigned to higher atomic numbers = higher priority)
        T6: Double bond count (more = higher priority)
        T7: External fragment priority (higher substituent atomic
            numbers = higher priority)
        T8: Substituent tree priority (child fragment count > connected atom
            atomic number > subtree size)
        """
        return (
            -self.bridgehead_count,                                          # T1
            -self.port_count,                                                # T2
            -self.heavy_atom_count,                                          # T3
            tuple(-x for x in self.atomic_numbers_sorted),                   # T4
            tuple(-x for x in self._positional_atomic_numbers),              # T5
            -self.double_bond_count,                                         # T6
            tuple(-x for x in self._external_fragment_priority) if self._external_fragment_priority else (0,),  # T7
            self._substituent_tree_priority if self._substituent_tree_priority else (0,),  # T8
        )
    
    def get_atom_priority_key(
        self,
        atom_idx: int,
        bridgehead_atoms: Set[int],
        parent_atom_idx: Optional[int] = None,
        child_priorities: Optional[Dict[int, List[tuple]]] = None,
        bridgehead_rank: Optional[Dict[int, int]] = None,
        bridgehead_fused_count: Optional[Dict[int, int]] = None,
        bridgehead_total_count: Optional[Dict[int, int]] = None
    ) -> tuple:
        """
        Get unified priority key for an atom in the ring.

        Priority order (higher = lower tuple value = C1 or lower locant):
        1. Bridgehead atoms
        2a. Bridgehead fused count (rings sharing exactly 2 atoms, excludes bridged)
        2b. Bridgehead total count (includes bridged rings sharing 3+ atoms)
        3. Bridgehead traversal rank (earlier child ring = higher priority)
        4. Heteroatoms (higher atomic number first)
        5. Parent connection
        6. Substituents

        Args:
            atom_idx: The atom index
            bridgehead_atoms: Set of all bridgehead atom indices
            parent_atom_idx: Atom connected to parent fragment (if child ring)
            child_priorities: Dict mapping atom_idx to list of (connected_atom_num,) tuples
            bridgehead_rank: Dict mapping bridgehead atom_idx to traversal rank
            bridgehead_fused_count: Dict mapping bridgehead atom_idx to fused connection count (excludes bridged)
            bridgehead_total_count: Dict mapping bridgehead atom_idx to total ring connection count (includes bridged)

        Returns:
            Tuple for sorting (lower = higher priority)
        """
        pos = self.atom_indices.index(atom_idx) if atom_idx in self.atom_indices else -1

        # Tier 1: Bridgehead status
        is_bridgehead = 1 if atom_idx in bridgehead_atoms else 0

        # Tier 2a: Bridgehead fused count (excludes bridged - rings sharing 3+ atoms)
        bh_fused_count = bridgehead_fused_count.get(atom_idx, 0) if bridgehead_fused_count else 0

        # Tier 2b: Bridgehead total count (includes bridged)
        bh_total_count = bridgehead_total_count.get(atom_idx, 0) if bridgehead_total_count else 0

        # Tier 3: Bridgehead traversal rank (lower rank = higher priority)
        bh_rank = bridgehead_rank.get(atom_idx, 999) if bridgehead_rank else 999

        # Tier 4: Heteroatom (non-carbon, higher atomic number = higher priority)
        atomic_num = self.atom_atomic_numbers[pos] if pos >= 0 else 0
        is_heteroatom = 1 if atomic_num != 6 else 0

        # Tier 5: Parent connection
        is_parent_conn = 1 if (parent_atom_idx is not None and atom_idx == parent_atom_idx) else 0

        # Tier 6: Substituent (child fragment) priority
        if child_priorities and atom_idx in child_priorities:
            priorities = child_priorities[atom_idx]
            has_substituent = 1
            n_children = len(priorities)
            max_connected_atom_num = max(p[0] for p in priorities) if priorities else 0
            max_bond_order = max((p[1] if len(p) > 1 else 1) for p in priorities) if priorities else 0
            max_subtree_size = max((p[2] if len(p) > 2 else 0) for p in priorities) if priorities else 0
        else:
            has_substituent = 0
            n_children = 0
            max_connected_atom_num = 0
            max_bond_order = 0
            max_subtree_size = 0

        return (
            -is_bridgehead,           # Tier 1: bridgehead first
            -bh_fused_count,          # Tier 2a: fused count (excludes bridged)
            -bh_total_count,          # Tier 2b: total count (includes bridged) as tie-breaker
            bh_rank,                  # Tier 3: bridgehead traversal rank (lower = better)
            -is_heteroatom,           # Tier 4a: heteroatom before carbon
            -atomic_num,              # Tier 4b: higher atomic number first
            -is_parent_conn,          # Tier 5: parent connection
            -has_substituent,         # Tier 6a: has substituent first
            -n_children,              # Tier 6b: more children at port first
            -max_connected_atom_num,  # Tier 6c: higher connected atom number first
            -max_bond_order,          # Tier 6d: higher bond order first (double > single)
            -max_subtree_size,        # Tier 6e: larger subtree first
        )
    
    def get_ordered_atoms(
        self,
        bridgehead_atoms: Set[int],
        parent_atom_idx: Optional[int] = None,
        child_priorities: Optional[Dict[int, List[tuple]]] = None,
        bridgehead_rank: Optional[Dict[int, int]] = None,
        bridgehead_fused_count: Optional[Dict[int, int]] = None,
        bridgehead_total_count: Optional[Dict[int, int]] = None
    ) -> List[int]:
        """
        Get atoms in order for ring notation.

        Uses unified priority for both start atom and direction selection:
        Bridgehead > BH Fused Count > BH Total Count > BH Traversal Rank > Heteroatom > Parent > Substituent

        Args:
            bridgehead_atoms: Set of bridgehead atom indices
            parent_atom_idx: Atom connected to parent fragment (for child rings)
            child_priorities: Dict mapping atom_idx to list of child priority tuples
            bridgehead_rank: Dict mapping bridgehead atom_idx to traversal rank
            bridgehead_fused_count: Dict mapping bridgehead atom_idx to fused connection count (excludes bridged)
            bridgehead_total_count: Dict mapping bridgehead atom_idx to total count (includes bridged)

        Returns:
            List of atom indices in traversal order
        """
        atoms_list = list(self.atoms)

        if len(atoms_list) < 2:
            return self._simple_traverse(atoms_list[0] if atoms_list else 0)

        # Unified priority function for all decisions
        def get_priority(idx: int) -> tuple:
            return self.get_atom_priority_key(idx, bridgehead_atoms, parent_atom_idx, child_priorities, bridgehead_rank, bridgehead_fused_count, bridgehead_total_count)

        # Sort all atoms by priority (highest priority first)
        atoms_list.sort(key=get_priority)

        # Find atoms with the same highest priority (potential start atoms)
        best_key = get_priority(atoms_list[0])
        candidates = [a for a in atoms_list if get_priority(a) == best_key]

        # Helper to traverse from a start atom in a given direction
        def traverse_from(start: int, first_step: int) -> List[int]:
            result = [start, first_step]
            visited = {start, first_step}
            current = first_step
            while len(result) < self.size:
                next_atoms = [n for n in self.ring_adjacency[current] if n not in visited]
                if not next_atoms:
                    break
                current = next_atoms[0]
                result.append(current)
                visited.add(current)
            return result

        # Helper to calculate direction score based on atom priorities
        # Lower score = better (higher-priority atoms at lower locants)
        def direction_score(path: List[int]) -> tuple:
            # Collect (priority_key, locant) for each atom
            scored = [(get_priority(atom), i + 1) for i, atom in enumerate(path)]
            # Sort by priority (highest first), return locants
            scored.sort()
            return tuple(loc for _, loc in scored)

        # Helper to get sorted double bond starting locants for a path
        # Lower locants for double bonds = better (IUPAC convention)
        def double_bond_locants(path: List[int]) -> tuple:
            locants = []
            for i in range(len(path)):
                a1 = path[i]
                a2 = path[(i + 1) % len(path)]
                bond = self.mol.GetBondBetweenAtoms(a1, a2)
                if bond and bond.GetBondTypeAsDouble() == 2.0:
                    locants.append(i + 1)
            return tuple(sorted(locants))

        # Combined score: (direction_score, double_bond_locants)
        def full_score(path: List[int]) -> tuple:
            return (direction_score(path), double_bond_locants(path))

        if len(candidates) == 1:
            # Only one best candidate for start
            start_atom = candidates[0]

            neighbors = self.ring_adjacency.get(start_atom, [])
            if len(neighbors) < 2:
                return self._simple_traverse(start_atom)

            path_a = traverse_from(start_atom, neighbors[0])
            path_b = traverse_from(start_atom, neighbors[1])

            # Choose direction with better score
            score_a = full_score(path_a)
            score_b = full_score(path_b)

            return path_a if score_a <= score_b else path_b

        # Multiple candidates with equal priority
        # Only consider paths where BOTH locant 1 AND locant 2 are candidates
        candidates_set = set(candidates)

        all_paths = []  # (score, path) pairs

        for start_atom in candidates:
            neighbors = self.ring_adjacency.get(start_atom, [])

            for neighbor in neighbors:
                # Only consider if neighbor is also a candidate (same priority)
                if neighbor not in candidates_set:
                    continue

                path = traverse_from(start_atom, neighbor)
                score = full_score(path)
                all_paths.append((score, path))

        # Fallback: if no valid path found (no adjacent candidates), use any candidate
        if not all_paths:
            for start_atom in candidates:
                neighbors = self.ring_adjacency.get(start_atom, [])
                if len(neighbors) >= 2:
                    paths = [traverse_from(start_atom, neighbors[0]),
                             traverse_from(start_atom, neighbors[1])]
                else:
                    paths = [self._simple_traverse(start_atom)]

                for path in paths:
                    score = full_score(path)
                    all_paths.append((score, path))

        if not all_paths:
            return self._simple_traverse(atoms_list[0])

        # Find the best score
        best_score = min(s for s, _ in all_paths)
        best_paths = [p for s, p in all_paths if s == best_score]

        # Warn if multiple paths tie (C1 selection depends on SMILES atom order)
        # child_priorities is not None when called from locant computation (vs T7 priority calc)
        if DEBUG_WARNINGS and len(best_paths) > 1 and child_priorities is not None:
            start_atoms = set(p[0] for p in best_paths)
            if len(start_atoms) > 1:
                warnings.warn(
                    f"Ring C1 tie-break by SMILES order: "
                    f"candidates {sorted(start_atoms)} have identical scores. "
                    f"Selected atom {best_paths[0][0]} as C1.",
                    stacklevel=2
                )

        return best_paths[0]
    
    def _simple_traverse(self, start: int) -> List[int]:
        """Simple traversal from start atom."""
        result = [start]
        visited = {start}
        current = start
        
        while len(result) < self.size:
            next_atoms = [n for n in self.ring_adjacency[current] if n not in visited]
            if not next_atoms:
                break
            current = next_atoms[0]
            result.append(current)
            visited.add(current)
        
        return result

    def get_display_ordered_atoms(
        self,
        bridgehead_locants: Dict[int, int],
        bridgehead_atoms: Set[int],
        is_root: bool = True,
    ) -> List[int]:
        """
        Get atoms in display order, matching ring notation output.

        Root rings use raw get_ordered_atoms order.
        Non-root rings are reordered so the sequence runs from the
        lowest-locant bridgehead to the highest-locant bridgehead.
        This is the single source of truth for both locant assignment
        and ring notation writing.
        """
        ordered = self.get_ordered_atoms(bridgehead_atoms)

        if is_root or not bridgehead_locants:
            return ordered

        ring_bhs = [
            (idx, bridgehead_locants[idx])
            for idx in self.atoms
            if idx in bridgehead_locants
        ]
        if len(ring_bhs) < 2:
            return ordered

        ring_bhs.sort(key=lambda x: x[1])
        start_bh = ring_bhs[0][0]   # Lowest-locant bridgehead (start)
        # End at second-lowest-locant bridgehead (index 1), not highest.
        # For 2 bridgeheads: ring_bhs[1] == ring_bhs[-1], identical behavior.
        # For 3+ bridgeheads: frames direction using the two lowest-locant
        # bridgeheads, so higher-locant bridgeheads fall in the interior.
        end_bh = ring_bhs[1][0]

        if start_bh in ordered and end_bh in ordered:
            min_pos = ordered.index(start_bh)
            rotated = ordered[min_pos:] + ordered[:min_pos]
            # Ensure end_bh is at the END of the list (bridgeheads at both ends).
            # This places the smaller-locant bridgehead first and larger-locant
            # bridgehead last, with remaining atoms in ring-connected order between.
            if rotated[-1] != end_bh:
                rotated = [rotated[0]] + rotated[1:][::-1]
            return rotated

        return ordered

    def get_bridged_ordered_atoms(
        self,
        bridgehead_locants: Dict[int, int],
        bridgehead_atoms: Set[int],
        parent_shared_atoms: Optional[Set[int]] = None,
        sibling_shared_atoms: Optional[Set[int]] = None,
        excluded_junctions: Optional[Set[int]] = None,
        emitted_bridgeheads: Optional[Set[int]] = None,
        is_root: bool = False,
    ) -> List[int]:
        """
        Get atoms in the canonical bridged-path order.

        This shares the same path selection rules used by ring writing so that
        locant assignment and rendered bridged notation stay aligned.
        """
        ordered_atoms = self.get_display_ordered_atoms(
            bridgehead_locants, bridgehead_atoms, is_root=is_root
        )

        if not bridgehead_atoms:
            return ordered_atoms

        bridgehead_candidates = [
            atom for atom in ordered_atoms
            if atom in bridgehead_atoms
        ]

        if emitted_bridgeheads:
            emitted_candidates = [
                atom for atom in bridgehead_candidates
                if atom in emitted_bridgeheads
            ]
            if len(emitted_candidates) >= 2:
                bridgehead_candidates = emitted_candidates

        if len(bridgehead_candidates) >= 2:
            position_map = {atom: idx for idx, atom in enumerate(ordered_atoms)}
            ring_len = len(ordered_atoms)

            def walk_path(start_idx: int, end_idx: int, step: int) -> list:
                path = []
                idx = start_idx
                for _ in range(ring_len + 1):
                    path.append(ordered_atoms[idx])
                    if idx == end_idx:
                        return path
                    idx = (idx + step) % ring_len
                return []

            best_path = None
            best_score = None
            for i, atom1 in enumerate(bridgehead_candidates):
                for atom2 in bridgehead_candidates[i + 1:]:
                    pos1 = position_map[atom1]
                    pos2 = position_map[atom2]
                    for start_idx, end_idx, step in (
                        (pos1, pos2, 1),
                        (pos1, pos2, -1),
                    ):
                        path = walk_path(start_idx, end_idx, step)
                        if len(path) < 3:
                            continue
                        internal_emitted_bridgeheads = sum(
                            1 for atom in path[1:-1]
                            if atom in emitted_bridgeheads
                        )
                        score = (internal_emitted_bridgeheads, len(path))
                        if best_score is None or score < best_score:
                            best_score = score
                            best_path = path

            if best_path is not None:
                if len(best_path) >= 2 and bridgehead_locants:
                    first_atom = best_path[0]
                    last_atom = best_path[-1]
                    first_locant = bridgehead_locants.get(first_atom, 999)
                    last_locant = bridgehead_locants.get(last_atom, 999)
                    if first_locant > last_locant:
                        best_path = list(reversed(best_path))
                return best_path

        non_bh_atoms = self.atoms - bridgehead_atoms

        if non_bh_atoms:
            non_bh_indices = [i for i, atom in enumerate(ordered_atoms) if atom in non_bh_atoms]

            if non_bh_indices:
                first_non_bh = min(non_bh_indices)
                last_non_bh = max(non_bh_indices)

                # Find adjacent bridgeheads to non-BH region
                start_idx = first_non_bh - 1 if first_non_bh > 0 else 0
                end_idx = last_non_bh + 1 if last_non_bh < len(ordered_atoms) - 1 else len(ordered_atoms) - 1

                parent_shared = parent_shared_atoms or set()
                excluded = excluded_junctions or set()

                # Valid parent endpoint = parent-shared but not in excluded junctions
                def is_valid_parent(atom: int) -> bool:
                    return atom in parent_shared and atom not in excluded

                start_atom = ordered_atoms[start_idx]
                end_atom = ordered_atoms[end_idx]

                # Extend if not a valid parent endpoint
                if not is_valid_parent(start_atom):
                    for i in range(start_idx, -1, -1):
                        if is_valid_parent(ordered_atoms[i]):
                            start_idx = i
                            break

                if not is_valid_parent(end_atom):
                    for i in range(end_idx, len(ordered_atoms)):
                        if is_valid_parent(ordered_atoms[i]):
                            end_idx = i
                            break

                # Extract the path
                if start_idx <= end_idx:
                    ordered_atoms = ordered_atoms[start_idx:end_idx + 1]

                # Ensure smaller locant comes first
                if len(ordered_atoms) >= 2 and bridgehead_locants:
                    first_atom = ordered_atoms[0]
                    last_atom = ordered_atoms[-1]
                    first_locant = bridgehead_locants.get(first_atom, 999)
                    last_locant = bridgehead_locants.get(last_atom, 999)
                    if first_locant > last_locant:
                        ordered_atoms = list(reversed(ordered_atoms))

        return ordered_atoms

    def get_bond_type(self, atom1_idx: int, atom2_idx: int) -> Optional[str]:
        """Get bond type between two atoms in the ring."""
        for a1, a2, bond_type in self.ring_bonds:
            if (a1 == atom1_idx and a2 == atom2_idx) or (a1 == atom2_idx and a2 == atom1_idx):
                return bond_type
        return None
    
    def get_bridge_endpoints(
        self,
        bridgehead_locants: Dict[int, int],
        bridgehead_atoms: Set[int],
        parent_shared_atoms: Optional[Set[int]] = None,
        sibling_shared_atoms: Optional[Set[int]] = None,
        excluded_junctions: Optional[Set[int]] = None
    ) -> Set[int]:
        """
        Calculate the endpoints of this ring's bridge path.

        Rules:
        1. If adjacent BH is parent-shared, use it as endpoint
        2. If adjacent BH is sibling-only, try to extend to parent-shared
           - If found, use that parent-shared as endpoint
           - If no parent-shared found, use sibling-only as endpoint

        Args:
            excluded_junctions: Junction atoms already used by earlier rings' bridges.
                               These are NOT valid extension targets for this ring.

        Returns:
            Set of atom indices that are endpoints of the bridge
        """
        if not bridgehead_atoms:
            return set()

        non_bh_atoms = self.atoms - bridgehead_atoms
        if not non_bh_atoms:
            return set()

        ordered_atoms = self.get_bridged_ordered_atoms(
            bridgehead_locants,
            bridgehead_atoms,
            parent_shared_atoms=parent_shared_atoms,
            sibling_shared_atoms=sibling_shared_atoms,
            excluded_junctions=excluded_junctions,
            is_root=False,
        )

        non_bh_indices = [i for i, atom in enumerate(ordered_atoms) if atom in non_bh_atoms]
        if non_bh_indices and len(ordered_atoms) >= 2:
            return {ordered_atoms[0], ordered_atoms[-1]}

        return set()

    def write(self, bridgehead_locants: Optional[Dict[int, int]] = None,
              bridgehead_atoms: Optional[Set[int]] = None,
              prefix: str = "ring",
              all_locants: Optional[Dict[int, int]] = None,
              parent_shared_atoms: Optional[Set[int]] = None,
              sibling_shared_atoms: Optional[Set[int]] = None,
              locants_to_show: Optional[Set[int]] = None,
              excluded_junctions: Optional[Set[int]] = None,
              bridge_endpoints: Optional[Set[int]] = None,
              emitted_bridgeheads: Optional[Set[int]] = None,
              emitted_bond_pairs: Optional[Set[Tuple[int, int]]] = None,
              atom_stereo: Optional[Dict[int, str]] = None,
              bond_stereo: Optional[Dict[Tuple[int, int], str]] = None,
              atom_charge: Optional[Dict[int, int]] = None,
              atom_isotope: Optional[Dict[int, int]] = None,
              atom_radical: Optional[Dict[int, int]] = None) -> str:
        """
        Write ring as prefix {A1 A2 ... An} notation.

        Args:
            bridgehead_locants: Dict mapping atom_idx -> locant for bridgehead atoms
            bridgehead_atoms: Set of bridgehead atom indices
            prefix: The keyword before braces ("ring", "fused", "spiro", "bridged")
            all_locants: Dict mapping atom_idx -> locant for ALL atoms (for root ring)
            parent_shared_atoms: For bridged rings, atoms shared with parent ring
            sibling_shared_atoms: For bridged rings, atoms shared with sibling rings
            locants_to_show: For bridged rings, set of atoms that should show locants
                            (endpoints of this ring + endpoints of later rings)
            excluded_junctions: Junction atoms already used by earlier rings' bridges
            bridge_endpoints: Set of all bridge endpoint atoms (for fused rings to show locants)

        Returns:
            String like "ring {C C double C C double C C}"
        """
        if bridgehead_locants is None:
            bridgehead_locants = {}
        if bridgehead_atoms is None:
            bridgehead_atoms = set()
        if emitted_bridgeheads is None:
            emitted_bridgeheads = set()

        is_root = (prefix == "ring")
        is_bridged = (prefix == "bridged")

        # For root ring with all_locants: use locant order (1, 2, 3, ...)
        # For non-root rings: use get_display_ordered_atoms (bridgeheads at ends)
        if is_root and all_locants:
            # Get atoms in this ring sorted by their locant
            ring_atoms_with_locants = [
                (atom_idx, all_locants[atom_idx])
                for atom_idx in self.atoms
                if atom_idx in all_locants
            ]
            ring_atoms_with_locants.sort(key=lambda x: x[1])
            ordered_atoms = [atom_idx for atom_idx, _ in ring_atoms_with_locants]
        else:
            ordered_atoms = self.get_display_ordered_atoms(
                bridgehead_locants, bridgehead_atoms, is_root=is_root
            )

        # For bridged rings, prefer a path between already-emitted bridgeheads
        # that minimizes the number of atoms on the bridge path while avoiding
        # extra bridgeheads in the middle when possible.
        if is_bridged and bridgehead_atoms:
            bridgehead_candidates = [
                atom for atom in ordered_atoms
                if atom in bridgehead_atoms
            ]

            if emitted_bridgeheads:
                emitted_candidates = [
                    atom for atom in bridgehead_candidates
                    if atom in emitted_bridgeheads
                ]
                if len(emitted_candidates) >= 2:
                    bridgehead_candidates = emitted_candidates

            if len(bridgehead_candidates) >= 2:
                position_map = {atom: idx for idx, atom in enumerate(ordered_atoms)}
                ring_len = len(ordered_atoms)

                def walk_path(start_idx: int, end_idx: int, step: int) -> list:
                    path = []
                    idx = start_idx
                    for _ in range(ring_len + 1):
                        path.append(ordered_atoms[idx])
                        if idx == end_idx:
                            return path
                        idx = (idx + step) % ring_len
                    return []

                def _path_uncovered_bond_count(path: list) -> int:
                    if not emitted_bond_pairs:
                        return 0
                    cnt = 0
                    for k in range(len(path) - 1):
                        a, b = path[k], path[k + 1]
                        pair = (a, b) if a <= b else (b, a)
                        if pair not in emitted_bond_pairs:
                            cnt += 1
                    return cnt

                best_path = None
                best_score = None
                for i, atom1 in enumerate(bridgehead_candidates):
                    for atom2 in bridgehead_candidates[i + 1:]:
                        pos1 = position_map[atom1]
                        pos2 = position_map[atom2]
                        for start_idx, end_idx, step in (
                            (pos1, pos2, 1),
                            (pos1, pos2, -1),
                        ):
                            path = walk_path(start_idx, end_idx, step)
                            if len(path) < 3:
                                continue
                            internal_emitted_bridgeheads = sum(
                                1 for atom in path[1:-1]
                                if atom in emitted_bridgeheads
                            )
                            # Prefer paths that cover bonds not yet described
                            # by earlier ring emissions. This prevents an
                            # already-emitted bond from being re-described
                            # while a genuinely missing bond is left out.
                            uncovered_bonds = _path_uncovered_bond_count(path)
                            score = (-uncovered_bonds, internal_emitted_bridgeheads, len(path))
                            if best_score is None or score < best_score:
                                best_score = score
                                best_path = path

                if best_path is not None:
                    ordered_atoms = best_path
                    if len(ordered_atoms) >= 2 and bridgehead_locants:
                        first_atom = ordered_atoms[0]
                        last_atom = ordered_atoms[-1]
                        first_locant = bridgehead_locants.get(first_atom, 999)
                        last_locant = bridgehead_locants.get(last_atom, 999)
                        if first_locant > last_locant:
                            ordered_atoms = list(reversed(ordered_atoms))
                else:
                    non_bh_atoms = self.atoms - bridgehead_atoms

                    if non_bh_atoms:
                        non_bh_indices = [i for i, atom in enumerate(ordered_atoms) if atom in non_bh_atoms]

                        if non_bh_indices:
                            first_non_bh = min(non_bh_indices)
                            last_non_bh = max(non_bh_indices)

                            # Find adjacent bridgeheads to non-BH region
                            start_idx = first_non_bh - 1 if first_non_bh > 0 else 0
                            end_idx = last_non_bh + 1 if last_non_bh < len(ordered_atoms) - 1 else len(ordered_atoms) - 1

                            parent_shared = parent_shared_atoms or set()
                            excluded = excluded_junctions or set()

                            # Valid parent endpoint = parent-shared but not in excluded junctions
                            def is_valid_parent(atom: int) -> bool:
                                return atom in parent_shared and atom not in excluded

                            start_atom = ordered_atoms[start_idx]
                            end_atom = ordered_atoms[end_idx]

                            # Extend if not a valid parent endpoint
                            if not is_valid_parent(start_atom):
                                for i in range(start_idx, -1, -1):
                                    if is_valid_parent(ordered_atoms[i]):
                                        start_idx = i
                                        break

                            if not is_valid_parent(end_atom):
                                for i in range(end_idx, len(ordered_atoms)):
                                    if is_valid_parent(ordered_atoms[i]):
                                        end_idx = i
                                        break

                            # Extract the path
                            if start_idx <= end_idx:
                                ordered_atoms = ordered_atoms[start_idx:end_idx + 1]

                            # Ensure smaller locant comes first
                            if len(ordered_atoms) >= 2 and bridgehead_locants:
                                first_atom = ordered_atoms[0]
                                last_atom = ordered_atoms[-1]
                                first_locant = bridgehead_locants.get(first_atom, 999)
                                last_locant = bridgehead_locants.get(last_atom, 999)
                                if first_locant > last_locant:
                                    ordered_atoms = list(reversed(ordered_atoms))

        if is_bridged:
            self._last_emitted_atoms = list(ordered_atoms)

        tokens = []
        if bridge_endpoints is None:
            bridge_endpoints = set()
        locant_lookup = all_locants or bridgehead_locants

        use_alt_aromatic_display = (
            not is_bridged
            and bool(getattr(self, '_use_aromatic_alternating_display', False))
            and len(ordered_atoms) >= 5
            and not any(bt == 'triple' for _, _, bt in self.ring_bonds)
        )
        alt_max_doubles = len(ordered_atoms) // 2 if use_alt_aromatic_display else 0
        alt_double_used = 0

        for i, atom_idx in enumerate(ordered_atoms):
            pos = self.atom_indices.index(atom_idx) if atom_idx in self.atom_indices else -1
            symbol = self.atom_symbols[pos] if pos >= 0 else '?'

            # Determine if this atom should show its locant
            # For bridged rings: show locants for atoms in locants_to_show OR port atoms
            # For fused rings: show locants for bridgeheads, bridge endpoints, and port atoms
            # For root ring: show locants for all bridgeheads and port atoms
            should_show_locant = False
            if atom_idx in bridgehead_locants:
                if is_bridged and locants_to_show is not None:
                    # For bridged: show locant if in locants_to_show or is a port atom
                    should_show_locant = (atom_idx in locants_to_show or
                                          atom_idx in self.port_atoms)
                else:
                    # For fused/root rings: show locant for bridgeheads
                    should_show_locant = True

            # Also show locant for bridge endpoints (even if not a bridgehead)
            if atom_idx in bridge_endpoints and atom_idx in bridgehead_locants:
                should_show_locant = True

            # External attachment ports must keep their full locants even when
            # they are not bridgeheads. Otherwise fused-ring attachments like
            # ``at N7`` get flattened to bare ``N`` and the decoder can no
            # longer reconstruct the intended attachment site.
            if atom_idx in self.port_atoms and atom_idx in locant_lookup:
                should_show_locant = True

            # Every atom that has a locant shows it, in every block type.
            #
            # A bare element token makes the decoder create a NEW atom, so an
            # unnumbered atom can never be referred to again — not by an `at`
            # clause, not by another block naming it. Deciding which atoms are
            # safe to leave bare turned out to depend on the emission itself
            # (the bridged writer chooses its path by score) AND on the
            # decoder's own numbering agreeing with the encoder's, and neither
            # holds in general. Numbering everything costs tokens and is
            # always right.
            if atom_idx in locant_lookup:
                should_show_locant = True

            if should_show_locant:
                symbol = f"{symbol}{locant_lookup[atom_idx]}"

            tokens.append(symbol)

            # Annotation order: isotope → charge → radical → stereo.
            #
            # All four POP from their shared dict. That does two jobs: an atom
            # rendered in more than one block (a bridgehead shared between the
            # root ring and a `fused {...}`) is described only at the first
            # block to reach it, and whatever remains in the dict afterwards
            # is provably an annotation no block emitted — which is what lets
            # the caller hand those back to the residual-clause path instead
            # of dropping them (see `_unclaim_unused_ring_annotations`).
            if atom_isotope and atom_idx in atom_isotope:
                m = atom_isotope.pop(atom_idx)
                if m:
                    tokens.append(f"mass{int(m)}")

            # Radical (unpaired-electron count) annotation.
            # Charge annotation right after the isotope (BEFORE radical and
            # stereo when they apply).
            if atom_charge and atom_idx in atom_charge:
                ch = atom_charge.pop(atom_idx)
                if ch:
                    tokens.append(charge_token(ch))

            if atom_radical and atom_idx in atom_radical:
                r = atom_radical.pop(atom_idx)
                if r:
                    tokens.append(f"radical{int(r)}")

            if atom_stereo and atom_idx in atom_stereo:
                tokens.append(f"_{atom_stereo.pop(atom_idx)}")

            # Check bond to next atom (skip for last atom in bridged path)
            if i < len(ordered_atoms) - 1:
                next_atom_idx = ordered_atoms[i + 1]
                if use_alt_aromatic_display and i % 2 == 0 and alt_double_used < alt_max_doubles:
                    tokens.append("double")
                    alt_double_used += 1
                else:
                    bond_type = self.get_bond_type(atom_idx, next_atom_idx)
                    if bond_type == 'double':
                        tokens.append("double")
                    elif bond_type == 'triple':
                        tokens.append("triple")
                # Bond-level E/Z (looked up by sorted atom_idx pair)
                if bond_stereo:
                    key = tuple(sorted((atom_idx, next_atom_idx)))
                    if key in bond_stereo:
                        tokens.append(f"_{bond_stereo[key]}")
            elif not is_bridged:
                # For non-bridged rings, check cyclic bond back to first atom
                next_atom_idx = ordered_atoms[0]
                if use_alt_aromatic_display and i % 2 == 0 and alt_double_used < alt_max_doubles:
                    tokens.append("double")
                    alt_double_used += 1
                else:
                    bond_type = self.get_bond_type(atom_idx, next_atom_idx)
                    if bond_type == 'double':
                        tokens.append("double")
                    elif bond_type == 'triple':
                        tokens.append("triple")
                if bond_stereo:
                    key = tuple(sorted((atom_idx, next_atom_idx)))
                    if key in bond_stereo:
                        tokens.append(f"_{bond_stereo[key]}")

        return f"{prefix} {{ {' '.join(tokens)} }}"
    
    def __repr__(self):
        pattern = self.match_ring_pattern()
        pattern_str = f", pattern={pattern}" if pattern else ""
        return f"SingleRingNode(id={self.ring_id}, size={self.size}{pattern_str})"


class RingSystem:
    """
    Represents a system of connected rings as a graph.
    
    - Nodes: SingleRingNode objects (single rings)
    - Edges: Connection types between rings (fused, spiro, bridged)
    """
    
    def __init__(self, smiles: str, parent_node: Optional['FragmentNode'] = None,
                 preserve_stereo: bool = False):
        self.smiles = smiles
        self.parent_node = parent_node
        self.preserve_stereo = preserve_stereo
        self.mol = prepare_mol(smiles, preserve_stereo=preserve_stereo)

        # Ring system graph
        self.ring_graph = nx.Graph()
        self.ring_nodes: Dict[int, SingleRingNode] = {}

        # Bridgehead atoms (atoms shared between rings)
        self.bridgehead_atoms: Set[int] = set()

        # Tree for hierarchical representation (fused connections only)
        self.ring_tree = nx.DiGraph()
        self.root: Optional[int] = None

        # Ring writing order (set by _compute_locants_impl for consistent output)
        self._locant_writing_order: Optional[List[int]] = None

        # Bridge information (detected after fused system is indexed)
        self.bridges: List[BridgeInfo] = []
        self._indexed_atoms: Set[int] = set()  # atoms with locants assigned

        # Spiro information (detected after bridges)
        self.spiros: List[SpiroInfo] = []

        # Build the system
        self._build_rings()
        self._find_bridgeheads()
        self._compute_priorities()
        self._build_connections()
        self._build_tree()  # Now only includes fused connections
    
    def _build_rings(self):
        """Create SingleRingNode for each ring in the molecule.

        Two-phase approach:
        1. Analyze ALL SSSR rings to find the optimal root (most fused atoms)
        2. Greedy-select a minimal, non-redundant ring set starting from root
        """
        ring_info = self.mol.GetRingInfo()
        all_rings = list(ring_info.AtomRings())

        if not all_rings:
            return

        # Phase 1: Find best root from ALL SSSR rings via fused atom count
        best_root_idx = self._select_best_root_from_sssr(all_rings)

        # Phase 2: Greedy-select rings starting from best root
        selected_indices = self._greedy_select_rings(all_rings, best_root_idx)

        # Phase 3: Create SingleRingNodes from selected rings
        for valid_id, raw_idx in enumerate(selected_indices):
            ring_node = SingleRingNode(
                ring_id=valid_id,
                atom_indices=list(all_rings[raw_idx]),
                mol=self.mol
            )
            self.ring_nodes[valid_id] = ring_node
            self.ring_graph.add_node(valid_id, node=ring_node)

    def _select_best_root_from_sssr(self, all_rings: list) -> int:
        """Find the ring with the most fused bridgehead atoms among all SSSR rings.

        Args:
            all_rings: List of atom index tuples from GetRingInfo().AtomRings()

        Returns:
            Index into all_rings for the best root ring
        """
        ring_sets = [set(ring) for ring in all_rings]
        n = len(ring_sets)

        # Build fused connections (exactly 2 shared atoms with a bond)
        ring_fused_atoms: List[Set[int]] = [set() for _ in range(n)]

        for i in range(n):
            for j in range(i + 1, n):
                shared = ring_sets[i] & ring_sets[j]
                if len(shared) == 2:
                    shared_list = list(shared)
                    bond = self.mol.GetBondBetweenAtoms(shared_list[0], shared_list[1])
                    if bond is not None:
                        ring_fused_atoms[i].update(shared)
                        ring_fused_atoms[j].update(shared)

        # Select: most fused atoms, then largest ring size as tiebreaker
        return max(range(n), key=lambda idx: (
            len(ring_fused_atoms[idx]),
            len(ring_sets[idx]),
        ))

    def _greedy_select_rings(self, all_rings: list, root_idx: int) -> List[int]:
        """Greedy-select a minimal non-redundant ring set starting from root.

        Starts with the root ring, then iteratively adds the ring contributing
        the most new (uncovered) atoms. Rings that contribute no new atoms
        are skipped (redundant).

        Args:
            all_rings: List of atom index tuples
            root_idx: Index of the root ring in all_rings

        Returns:
            List of indices into all_rings, in selection order (root first)
        """
        ring_sets = [set(ring) for ring in all_rings]
        selected = [root_idx]
        covered = set(ring_sets[root_idx])
        remaining = set(range(len(all_rings))) - {root_idx}

        # Track covered bonds to detect fully-embedded rings (e.g., cyclopropane)
        covered_bonds = self._get_ring_bonds(ring_sets[root_idx])

        while remaining:
            best_idx = None
            best_new_count = 0
            best_size = 0

            for idx in remaining:
                new_count = len(ring_sets[idx] - covered)
                if new_count > best_new_count or (
                    new_count == best_new_count and new_count > 0
                    and len(ring_sets[idx]) > best_size
                ):
                    best_idx = idx
                    best_new_count = new_count
                    best_size = len(ring_sets[idx])

            if best_idx is None or best_new_count == 0:
                # No rings with new atoms; check for fully-embedded rings
                # that have at least one uncovered bond (e.g., cyclopropane)
                for idx in remaining:
                    ring_bonds = self._get_ring_bonds(ring_sets[idx])
                    if ring_bonds - covered_bonds:
                        best_idx = idx
                        break
                if best_idx is None:
                    break

            selected.append(best_idx)
            covered |= ring_sets[best_idx]
            covered_bonds |= self._get_ring_bonds(ring_sets[best_idx])
            remaining.discard(best_idx)

        return selected

    def _get_ring_bonds(self, ring_atom_set: set) -> set:
        """Get set of bonds (as frozensets of atom indices) within a ring."""
        bonds = set()
        for atom_idx in ring_atom_set:
            atom = self.mol.GetAtomWithIdx(atom_idx)
            for bond in atom.GetBonds():
                other = bond.GetOtherAtomIdx(atom_idx)
                if other in ring_atom_set:
                    bonds.add(frozenset((atom_idx, other)))
        return bonds
    
    def _find_bridgeheads(self):
        """Find all bridgehead atoms (atoms in multiple rings)."""
        atom_ring_count: Dict[int, int] = {}
        
        for ring_node in self.ring_nodes.values():
            for atom_idx in ring_node.atoms:
                atom_ring_count[atom_idx] = atom_ring_count.get(atom_idx, 0) + 1
        
        self.bridgehead_atoms = {idx for idx, count in atom_ring_count.items() if count > 1}
    
    def _compute_priorities(self):
        """Compute priority attributes for each ring (8-tier hierarchy)."""
        for ring_node in self.ring_nodes.values():
            # Bridgehead count (T1)
            ring_node._ring_bridgehead_atoms = ring_node.atoms & self.bridgehead_atoms
            ring_node.bridgehead_count = len(ring_node._ring_bridgehead_atoms)

            # Port count (T2) - connections to external fragments (dummy atoms only)
            # Excludes ring-to-ring connections (fused/bridge/spiro)
            dummy_count = 0
            for atom_idx in ring_node.atom_indices:
                atom = self.mol.GetAtomWithIdx(atom_idx)
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetAtomicNum() == 0:  # dummy atom = fragment connection
                        dummy_count += 1
            ring_node.port_count = dummy_count

            # Heavy atom count (T3) - for standard rings equals ring size
            ring_node.heavy_atom_count = ring_node.size

            # Positional atomic numbers (T5) - atomic numbers in traversal order
            # so rings where high-Z atoms get lower indices rank higher
            ordered = ring_node.get_ordered_atoms(self.bridgehead_atoms)
            ring_node._positional_atomic_numbers = tuple(
                ring_node.atom_atomic_numbers[ring_node.atom_indices.index(idx)]
                for idx in ordered
            )

            # External fragment priority (T7) - sorted atomic numbers of
            # immediate external substituent neighbors
            external_nums = []
            for subs_list in ring_node.substituent_info.values():
                for _, symbol in subs_list:
                    external_nums.append(
                        Chem.GetPeriodicTable().GetAtomicNumber(symbol)
                    )
            ring_node._external_fragment_priority = tuple(
                sorted(external_nums, reverse=True)
            )

            # Substituent tree priority (T8) - child fragment priorities
            # Uses parent_node._child_fragment_priorities if available
            # Priority tuple: (n_children, max_atom_num, total_subtree_size)
            ring_node._substituent_tree_priority = self._compute_substituent_tree_priority(ring_node)

    def _compute_substituent_tree_priority(self, ring_node: SingleRingNode) -> tuple:
        """
        Compute substituent tree priority (T8) for a ring.

        Uses child fragment priorities from parent_node if available.
        Priority format: (-n_children, -max_atom_num, -total_subtree_size)
        Lower values = higher priority (for tuple comparison).

        Args:
            ring_node: The ring to compute priority for

        Returns:
            Priority tuple for T8 comparison
        """
        if self.parent_node is None:
            return (0,)

        child_priorities = getattr(self.parent_node, '_child_fragment_priorities', None)
        if not child_priorities:
            return (0,)

        # Collect all child fragment priorities for atoms in this ring
        # Exclude bridgehead atoms (they connect to other rings, not external fragments)
        n_children = 0
        max_atom_num = 0
        total_subtree_size = 0

        for atom_idx in ring_node.atoms:
            # Skip bridgehead atoms - their connections are to other rings
            if atom_idx in self.bridgehead_atoms:
                continue

            if atom_idx in child_priorities:
                for prio_tuple in child_priorities[atom_idx]:
                    connected_atom_num = prio_tuple[0]
                    subtree_size = prio_tuple[-1]
                    n_children += 1
                    max_atom_num = max(max_atom_num, connected_atom_num)
                    total_subtree_size += subtree_size

        # Return negative values so higher values = lower tuple = higher priority
        return (-n_children, -max_atom_num, -total_subtree_size)

    def update_substituent_tree_priorities(self):
        """
        Update T8 priorities after _child_fragment_priorities is available.

        This should be called after FragmentSystem._compute_all_locants() has
        computed _child_fragment_priorities for the parent node.

        If T8 values change, the ring tree is rebuilt to reflect new priorities.
        """
        if self.parent_node is None:
            return

        child_priorities = getattr(self.parent_node, '_child_fragment_priorities', None)
        if not child_priorities:
            return

        # Check if any T8 values will change
        any_changed = False
        for ring_node in self.ring_nodes.values():
            new_t8 = self._compute_substituent_tree_priority(ring_node)
            if new_t8 != ring_node._substituent_tree_priority:
                any_changed = True
                break

        if not any_changed:
            return

        # Update T8 for each ring
        for ring_node in self.ring_nodes.values():
            ring_node._substituent_tree_priority = self._compute_substituent_tree_priority(ring_node)

        # Rebuild tree with new priorities
        self._rebuild_tree()

    def _rebuild_tree(self):
        """Rebuild the ring tree with current priorities."""
        self.ring_tree.clear()
        self._build_tree()

    def _build_connections(self):
        """Build edges between connected rings."""
        ring_ids = list(self.ring_nodes.keys())
        
        for i in range(len(ring_ids)):
            for j in range(i + 1, len(ring_ids)):
                ring1_id, ring2_id = ring_ids[i], ring_ids[j]
                ring1 = self.ring_nodes[ring1_id]
                ring2 = self.ring_nodes[ring2_id]
                
                shared_atoms = ring1.atoms & ring2.atoms
                
                if shared_atoms:
                    # Rings share atoms
                    conn_type = self._classify_shared_connection(shared_atoms, ring1.atoms, ring2.atoms)

                    self.ring_graph.add_edge(
                        ring1_id, ring2_id,
                        connection_type=conn_type,
                        shared_atoms=shared_atoms
                    )
    
    def _classify_shared_connection(self, shared_atoms: Set[int], 
                                     atoms1: Set[int], atoms2: Set[int]) -> str:
        """Classify connection type based on shared atoms."""
        n_shared = len(shared_atoms)
        
        if n_shared == 1:
            return 'spiro'
        
        if n_shared == 2:
            shared_list = list(shared_atoms)
            bond = self.mol.GetBondBetweenAtoms(shared_list[0], shared_list[1])
            return 'fused' if bond is not None else 'bridged'
        
        # More than 2 shared - check if bridged
        exclusive1 = atoms1 - shared_atoms
        exclusive2 = atoms2 - shared_atoms
        
        bridgehead_count = 0
        for atom_idx in shared_atoms:
            atom = self.mol.GetAtomWithIdx(atom_idx)
            neighbors = {n.GetIdx() for n in atom.GetNeighbors()}
            if (neighbors & exclusive1) and (neighbors & exclusive2):
                bridgehead_count += 1
        
        if bridgehead_count == 2:
            return 'bridged'
        
        return 'fused'
    
    def _should_add_as_fused(self, ring_id: int, indexed_atoms: Set[int]) -> bool:
        """
        Determine if a ring should be added as fused to the tree.

        Rule:
        - 1 shared atom → spiro (not fused)
        - 2 shared atoms with bond → fused
        - 2 shared atoms without bond → bridge (not fused)
        - 3+ shared atoms → bridge (not fused)

        Args:
            ring_id: The ring to check
            indexed_atoms: All atoms already indexed in the tree

        Returns:
            True if the ring should be added as fused
        """
        ring_atoms = self.ring_nodes[ring_id].atoms
        shared = ring_atoms & indexed_atoms

        if len(shared) == 1:
            # Spiro - don't add as fused
            return False
        elif len(shared) == 2:
            # Check if bond exists between the two shared atoms
            shared_list = list(shared)
            bond = self.mol.GetBondBetweenAtoms(shared_list[0], shared_list[1])
            if bond is not None:
                # True fused - 2 atoms sharing a bond
                return True
            else:
                # Bridge - 2 atoms but no bond between them
                return False
        else:
            # 3+ shared atoms → normally a bridge
            # Exception: if ALL ring atoms are shared (fully embedded ring),
            # add as fused to preserve structural bonds (e.g., cyclopropane
            # within a fused system where the extra bond is the differentiator)
            if shared == ring_atoms:
                return True
            return False

    def _build_tree(self):
        """Build hierarchical tree from ring graph using FUSED connections only.

        Bridged and spiro connections are handled separately via bridge detection.

        Root selection: the ring with the most fused bridgehead atoms is chosen
        as root (most central in the fused system). Ties broken by priority key.

        A ring is added as fused only if it shares exactly 2 atoms (with a bond)
        with the TOTAL indexed atoms, not just with its parent ring.
        """
        if self.ring_graph.number_of_nodes() == 0:
            return

        # Count fused bridgehead atoms for each ring.
        # The ring with the most fused atom connections is most central.
        fused_atom_counts: Dict[int, int] = {}
        for ring_id in self.ring_nodes:
            fused_atoms: Set[int] = set()
            for neighbor_id in self.ring_graph.neighbors(ring_id):
                edge_data = self.ring_graph.get_edge_data(ring_id, neighbor_id)
                if edge_data.get('connection_type') == 'fused':
                    shared = edge_data.get('shared_atoms', set())
                    fused_atoms.update(shared & self.ring_nodes[ring_id].atoms)
            fused_atom_counts[ring_id] = len(fused_atoms)

        # Select root: most fused atoms, then priority key as tiebreaker
        ring_ids = list(self.ring_graph.nodes())
        ring_ids.sort(key=lambda rid: (
            -fused_atom_counts[rid],
            self.ring_nodes[rid].get_priority_key()
        ))

        self.root = ring_ids[0]

        # Track all indexed atoms as we build the tree
        indexed_atoms: Set[int] = set(self.ring_nodes[self.root].atoms)

        # BFS to build tree - only include FUSED connections
        visited = {self.root}
        queue = [self.root]

        self.ring_tree.add_node(self.root)

        while queue:
            parent = queue.pop(0)
            neighbors = [n for n in self.ring_graph.neighbors(parent) if n not in visited]
            neighbors.sort(key=lambda rid: self.ring_nodes[rid].get_priority_key())

            # First pass: evaluate ALL fused neighbors against CURRENT indexed_atoms
            # This ensures siblings are evaluated against the same baseline
            rings_to_add = []
            for neighbor in neighbors:
                edge_data = self.ring_graph.get_edge_data(parent, neighbor)
                conn_type = edge_data.get('connection_type')

                # Only consider fused connections
                if conn_type != 'fused':
                    continue

                # Check against current indexed atoms (before any siblings are added)
                if self._should_add_as_fused(neighbor, indexed_atoms):
                    rings_to_add.append((neighbor, edge_data))

            # Second pass: add all qualifying rings and update indexed_atoms
            for neighbor, edge_data in rings_to_add:
                visited.add(neighbor)
                self.ring_tree.add_edge(parent, neighbor, **edge_data)
                queue.append(neighbor)
                # Add this ring's atoms to indexed set
                indexed_atoms.update(self.ring_nodes[neighbor].atoms)
    
    def get_connection(self, ring1_id: int, ring2_id: int) -> Optional[str]:
        """Get connection type between two rings."""
        if self.ring_graph.has_edge(ring1_id, ring2_id):
            return self.ring_graph.edges[ring1_id, ring2_id].get('connection_type')
        return None
    
    def get_node(self, ring_id: int) -> Optional[SingleRingNode]:
        """Get ring node by ID."""
        return self.ring_nodes.get(ring_id)
    
    def parent(self, ring_id: int) -> Optional[int]:
        """Get parent ring ID in tree."""
        if ring_id not in self.ring_tree:
            return None
        predecessors = list(self.ring_tree.predecessors(ring_id))
        return predecessors[0] if predecessors else None
    
    def children(self, ring_id: int) -> List[int]:
        """Get children ring IDs in tree."""
        return list(self.ring_tree.successors(ring_id)) if ring_id in self.ring_tree else []
    
    def rebuild_tree_from_root(self, new_root_id: int):
        """
        Rebuild the ring tree with a different root (fused connections only).

        Used for child complex rings where the root should be the ring
        connected to the parent fragment, not the highest-priority ring.

        Args:
            new_root_id: The ring ID to use as the new root
        """
        if new_root_id not in self.ring_nodes:
            return

        self.root = new_root_id

        # Clear and rebuild ring_tree
        self.ring_tree.clear()

        # Track all indexed atoms as we build the tree
        indexed_atoms: Set[int] = set(self.ring_nodes[self.root].atoms)

        # BFS to build tree from new root - only fused connections
        visited = {self.root}
        queue = [self.root]

        self.ring_tree.add_node(self.root)

        while queue:
            parent = queue.pop(0)
            neighbors = [n for n in self.ring_graph.neighbors(parent) if n not in visited]
            neighbors.sort(key=lambda rid: self.ring_nodes[rid].get_priority_key())

            # First pass: evaluate ALL fused neighbors against CURRENT indexed_atoms
            rings_to_add = []
            for neighbor in neighbors:
                edge_data = self.ring_graph.get_edge_data(parent, neighbor)
                conn_type = edge_data.get('connection_type')

                # Only consider fused connections
                if conn_type != 'fused':
                    continue

                # Check against current indexed atoms (before any siblings are added)
                if self._should_add_as_fused(neighbor, indexed_atoms):
                    rings_to_add.append((neighbor, edge_data))

            # Second pass: add all qualifying rings and update indexed_atoms
            for neighbor, edge_data in rings_to_add:
                visited.add(neighbor)
                self.ring_tree.add_edge(parent, neighbor, **edge_data)
                queue.append(neighbor)
                indexed_atoms.update(self.ring_nodes[neighbor].atoms)

    def get_traversal_order(self) -> List[int]:
        """
        Get DFS traversal order of rings, visiting shallower branches first.

        This ensures that when a ring has multiple children, the branch with
        fewer descendants is visited before deeper branches.
        """
        if self.root is None:
            return []

        # Calculate subtree depth for each ring (max depth from ring to leaves)
        def get_subtree_depth(ring_id: int) -> int:
            children = self.children(ring_id)
            if not children:
                return 0
            return 1 + max(get_subtree_depth(c) for c in children)

        # DFS with shallower branches first
        order = []

        def dfs(ring_id: int):
            order.append(ring_id)
            children = self.children(ring_id)
            # Sort children by subtree depth (shallower first)
            children_sorted = sorted(children, key=get_subtree_depth)
            for child in children_sorted:
                dfs(child)

        dfs(self.root)
        return order

    # ==================== Bridge Detection Methods ====================

    def detect_bridges(self, atom_locants: Dict[int, int]):
        """
        Detect bridges after fused system locants are assigned.

        This method finds bridgehead pairs connected by unindexed atoms
        and recursively discovers all bridges.

        Args:
            atom_locants: Dict mapping atom_idx -> locant (from fused system)
        """
        self._indexed_atoms = set(atom_locants.keys())
        self.bridges = []

        # Get all ring atoms
        all_ring_atoms = set()
        for ring_node in self.ring_nodes.values():
            all_ring_atoms.update(ring_node.atoms)

        # Find unindexed ring atoms (potential bridge atoms)
        unindexed_ring_atoms = all_ring_atoms - self._indexed_atoms

        if not unindexed_ring_atoms:
            return  # No bridges needed

        # Recursive bridge detection
        next_locant = max(atom_locants.values()) + 1 if atom_locants else 1

        while True:
            bridge = self._find_next_bridge(atom_locants, unindexed_ring_atoms)
            if bridge is None:
                break

            # Assign locants to bridge atoms
            for atom_idx in bridge.path_atoms:
                atom_locants[atom_idx] = next_locant
                bridge.path_locants.append(next_locant)
                self._indexed_atoms.add(atom_idx)
                unindexed_ring_atoms.discard(atom_idx)
                next_locant += 1

            # Set endpoint locants
            bridge.endpoint1_locant = atom_locants[bridge.endpoint1]
            bridge.endpoint2_locant = atom_locants[bridge.endpoint2]

            self.bridges.append(bridge)

        # Zero-path bridges for direct inter-bridgehead bonds.
        # Tightly-fused cages like noradamantane have ring bonds connecting
        # two already-indexed atoms with no intermediate atoms. The main
        # bridge loop terminates once all ring atoms are indexed, but a
        # bond such as 5↔7 in noradamantane (cyclohexyl + one 3-atom bridge
        # leaves one cross-bond uncovered) never gets emitted. The decoder
        # then builds a bicyclic graph instead of the tricyclic original.
        # Scan for ring bonds connecting two indexed atoms that are NOT
        # already covered by the root ring or any emitted bridge and emit
        # each as a 2-atom (empty-path) bridge — the decoder already
        # handles `bridged { Cx Cy }` as a direct bond closure.
        self._add_closure_bridges(atom_locants)

    def _add_closure_bridges(self, atom_locants: Dict[int, int]) -> None:
        """Emit zero-path bridges for ring bonds left uncovered by the
        fused tree + main bridges (closures inside tight polycyclic cages).
        """
        covered_bonds: Set[frozenset] = set()

        # Bonds inside every ring that participates in the fused tree
        # (the writer always emits these via the root template + fused
        # children). When no fused tree exists, the root alone is in
        # ring_tree.nodes() and still contributes its internal bonds.
        for ring_id in self.ring_tree.nodes():
            ring = self.ring_nodes.get(ring_id)
            if ring is None:
                continue
            covered_bonds |= self._get_ring_bonds(ring.atoms)

        # Bonds along every bridge's path (endpoint→path→endpoint).
        for bridge in self.bridges:
            sequence = [bridge.endpoint1] + bridge.path_atoms + [bridge.endpoint2]
            for i in range(len(sequence) - 1):
                covered_bonds.add(frozenset((sequence[i], sequence[i + 1])))

        # Collect every ring bond present in the molecule's ring system.
        all_ring_bonds: Set[frozenset] = set()
        for ring in self.ring_nodes.values():
            all_ring_bonds |= self._get_ring_bonds(ring.atoms)

        missing = all_ring_bonds - covered_bonds
        if not missing:
            return

        # Emit each missing bond as a zero-path bridge between its two
        # already-indexed endpoints. Sort for determinism: by the pair of
        # locants so output ordering stays stable across runs.
        def bond_key(bond: frozenset) -> Tuple[int, int]:
            a1, a2 = sorted(bond)
            l1 = atom_locants.get(a1, 0)
            l2 = atom_locants.get(a2, 0)
            return (min(l1, l2), max(l1, l2))

        for bond in sorted(missing, key=bond_key):
            a1, a2 = sorted(bond)
            if a1 not in atom_locants or a2 not in atom_locants:
                # Atom unindexed at this point (would be assigned later by
                # detect_spiros or Step 6). Skip — a closure bridge needs
                # both endpoints locant-assigned.
                continue
            loc1 = atom_locants[a1]
            loc2 = atom_locants[a2]
            if loc1 <= loc2:
                bridge = BridgeInfo(endpoint1=a1, endpoint2=a2, path_atoms=[])
                bridge.endpoint1_locant = loc1
                bridge.endpoint2_locant = loc2
            else:
                bridge = BridgeInfo(endpoint1=a2, endpoint2=a1, path_atoms=[])
                bridge.endpoint1_locant = loc2
                bridge.endpoint2_locant = loc1
            self.bridges.append(bridge)

    def _find_next_bridge(
        self,
        atom_locants: Dict[int, int],
        unindexed_atoms: Set[int]
    ) -> Optional[BridgeInfo]:
        """
        Find the next bridge connecting indexed bridgeheads via unindexed atoms.

        Returns the bridge with smallest endpoint locants.
        """
        if not unindexed_atoms:
            return None

        # Find bridgehead candidates: indexed atoms with unindexed neighbors
        bridgehead_candidates = self._get_bridgehead_candidates(unindexed_atoms)

        if len(bridgehead_candidates) < 2:
            return None

        best_bridge = None
        best_priority = None

        # Check all pairs of bridgehead candidates
        for i, bh1 in enumerate(bridgehead_candidates):
            for bh2 in bridgehead_candidates[i + 1:]:
                path = self._find_unindexed_path(bh1, bh2, unindexed_atoms)
                if path is not None:
                    # Priority: (min_locant, max_locant, path_length)
                    loc1 = atom_locants[bh1]
                    loc2 = atom_locants[bh2]
                    priority = (min(loc1, loc2), max(loc1, loc2), len(path))

                    if best_priority is None or priority < best_priority:
                        # Ensure endpoint1 has smaller locant
                        if loc1 <= loc2:
                            best_bridge = BridgeInfo(bh1, bh2, path)
                        else:
                            best_bridge = BridgeInfo(bh2, bh1, list(reversed(path)))
                        best_priority = priority

        return best_bridge

    def _get_bridgehead_candidates(self, unindexed_atoms: Set[int]) -> List[int]:
        """
        Get indexed atoms that have unindexed neighbors (potential bridgeheads).
        """
        candidates = []
        for atom_idx in self._indexed_atoms:
            atom = self.mol.GetAtomWithIdx(atom_idx)
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() in unindexed_atoms:
                    candidates.append(atom_idx)
                    break
        return candidates

    def _find_unindexed_path(
        self,
        start: int,
        end: int,
        unindexed_atoms: Set[int]
    ) -> Optional[List[int]]:
        """
        Find shortest path from start to end through unindexed atoms only.

        Args:
            start: Starting bridgehead atom_idx
            end: Ending bridgehead atom_idx
            unindexed_atoms: Set of unindexed atom indices

        Returns:
            List of atom indices in the path (excluding start and end), or None
        """
        if start == end:
            return None

        # Get unindexed neighbors of start
        start_atom = self.mol.GetAtomWithIdx(start)
        start_neighbors = [
            n.GetIdx() for n in start_atom.GetNeighbors()
            if n.GetIdx() in unindexed_atoms
        ]

        # Get unindexed neighbors of end
        end_atom = self.mol.GetAtomWithIdx(end)
        end_neighbors = set(
            n.GetIdx() for n in end_atom.GetNeighbors()
            if n.GetIdx() in unindexed_atoms
        )

        if not start_neighbors or not end_neighbors:
            return None

        # BFS to find shortest path
        queue = deque([(n, [n]) for n in start_neighbors])
        visited = set(start_neighbors)

        while queue:
            current, path = queue.popleft()

            # Check if we reached end
            if current in end_neighbors:
                return path

            # Explore unindexed neighbors
            current_atom = self.mol.GetAtomWithIdx(current)
            for neighbor in current_atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx not in visited and n_idx in unindexed_atoms:
                    visited.add(n_idx)
                    queue.append((n_idx, path + [n_idx]))

        return None

    def _format_bridge_notation(self, bridge: BridgeInfo, all_bridge_endpoints: Set[int] = None, atom_locants: Dict[int, int] = None, port_atoms: Set[int] = None) -> str:
        """
        Format a bridge as LAUGHS notation.

        Endpoints show locants. Intermediate atoms show symbols only UNLESS they
        are endpoints of other bridges or have substituents (port atoms).

        Args:
            bridge: The bridge to format
            all_bridge_endpoints: Set of all endpoint atoms from all bridges
            atom_locants: Dict mapping atom_idx -> locant for lookup
            port_atoms: Set of atoms with substituents (should show locants)
        """
        if all_bridge_endpoints is None:
            all_bridge_endpoints = set()
        if atom_locants is None:
            atom_locants = {}
        if port_atoms is None:
            port_atoms = set()

        # Stereo / charge / isotope / radical dicts stashed by RingSystem.write().
        atom_stereo = getattr(self, '_pending_atom_stereo', None) or {}
        bond_stereo_map = getattr(self, '_pending_bond_stereo', None) or {}
        atom_charge = getattr(self, '_pending_atom_charge', None) or {}
        atom_isotope = getattr(self, '_pending_atom_isotope', None) or {}
        atom_radical = getattr(self, '_pending_atom_radical', None) or {}

        tokens = []

        # Build full atom sequence: endpoint1 -> path_atoms -> endpoint2
        full_path = [bridge.endpoint1] + bridge.path_atoms + [bridge.endpoint2]

        for i, atom_idx in enumerate(full_path):
            # Insert bond type token before this atom (between prev and current)
            bond_stereo_code = None
            if i > 0:
                prev_idx = full_path[i - 1]
                bond = self.mol.GetBondBetweenAtoms(prev_idx, atom_idx)
                if bond is not None:
                    bond_type = bond.GetBondType()
                    if bond_type == Chem.BondType.DOUBLE:
                        tokens.append("double")
                        # Look up E/Z on this bridge bond.
                        key = tuple(sorted((prev_idx, atom_idx)))
                        bond_stereo_code = bond_stereo_map.get(key)
                    elif bond_type == Chem.BondType.TRIPLE:
                        tokens.append("triple")

            # Atom token
            atom = self.mol.GetAtomWithIdx(atom_idx)
            is_endpoint = (i == 0 or i == len(full_path) - 1)
            # Always show locants for middle atoms that already have one
            # assigned. Without this, the decoder assigns "next available"
            # locants to bare tokens, which in complex omitted-ring topology
            # can disagree with the encoder's actual locant for that atom
            # and silently produce wrong connectivity.
            should_show_locant = (
                is_endpoint
                or atom_idx in atom_locants
                or (
                    (atom_idx in all_bridge_endpoints or atom_idx in port_atoms)
                    and atom_idx in atom_locants
                )
            )
            if should_show_locant and atom_idx in atom_locants:
                tokens.append(f"{atom.GetSymbol()}{atom_locants[atom_idx]}")
            elif is_endpoint:
                # Endpoints always show locant
                locant = (bridge.endpoint1_locant if i == 0
                          else bridge.endpoint2_locant)
                tokens.append(f"{atom.GetSymbol()}{locant}")
            else:
                tokens.append(atom.GetSymbol())

            # Annotation order: isotope → charge → radical → stereo.
            # All four pop — see the bridged writer for why.
            if atom_idx in atom_isotope:
                m = atom_isotope.pop(atom_idx)
                if m:
                    tokens.append(f"mass{int(m)}")
            if atom_idx in atom_charge:
                ch = atom_charge.pop(atom_idx)
                if ch:
                    tokens.append(charge_token(ch))
            if atom_idx in atom_radical:
                r = atom_radical.pop(atom_idx)
                if r:
                    tokens.append(f"radical{int(r)}")
            if atom_idx in atom_stereo:
                tokens.append(f"_{atom_stereo.pop(atom_idx)}")
            # E/Z annotation right after the double-bond token's right-hand
            # atom is unusual — instead place it directly after `double`.
            # The bridge double-bond stereo was already pushed onto tokens
            # as "double", so insert it now (just-pushed atom comes after).
            if bond_stereo_code in ('E', 'Z'):
                # Insert before the atom token we just appended.
                # tokens currently: [..., 'double', atom_token]
                # We want:           [..., 'double', '_E', atom_token]
                last_atom_tok = tokens.pop()
                tokens.append(f"_{bond_stereo_code}")
                tokens.append(last_atom_tok)

        return " ".join(tokens)

    # ==================== Spiro Detection Methods ====================

    def detect_spiros(self, atom_locants: Dict[int, int]):
        """
        Detect spiro rings after fused system and bridges are indexed.

        Spiro connections share exactly 1 atom (spiro center) between rings.
        The spiro center is already indexed; we need to index the remaining
        atoms of the spiro ring.

        Iteratively discovers chained spiro connections (spiro→spiro→...)
        by tracking all "known" rings and expanding outward.

        Args:
            atom_locants: Dict mapping atom_idx -> locant
        """
        self._indexed_atoms = set(atom_locants.keys())
        self.spiros = []

        # Seed known rings with the fused tree, then grow only through
        # non-spiro connections that are already fully indexed. This keeps
        # bridged rings in the indexed core (needed for fused→bridged→spiro
        # motifs) without accidentally pre-marking spiro-only rings as
        # already known.
        known_ring_ids = set(self.ring_tree.nodes())

        expanded = True
        while expanded:
            expanded = False
            for r1, r2, data in self.ring_graph.edges(data=True):
                if data.get('connection_type') == 'spiro':
                    continue

                r1_known = r1 in known_ring_ids
                r2_known = r2 in known_ring_ids
                if r1_known == r2_known:
                    continue

                candidate = r2 if r1_known else r1
                if self.ring_nodes[candidate].atoms <= self._indexed_atoms:
                    known_ring_ids.add(candidate)
                    expanded = True

        # Iteratively discover spiro rings (handles chained spiro)
        found_new = True
        while found_new:
            found_new = False
            for r1, r2, data in self.ring_graph.edges(data=True):
                if data.get('connection_type') != 'spiro':
                    continue

                shared_atoms = data.get('shared_atoms', set())
                if len(shared_atoms) != 1:
                    continue

                spiro_center = list(shared_atoms)[0]

                # One ring must be known, the other must be undiscovered
                r1_known = r1 in known_ring_ids
                r2_known = r2 in known_ring_ids

                if r1_known and not r2_known:
                    spiro_ring_id = r2
                elif r2_known and not r1_known:
                    spiro_ring_id = r1
                else:
                    continue

                spiro_ring = self.ring_nodes[spiro_ring_id]
                ring_atoms_except_center = [
                    a for a in spiro_ring.atoms if a != spiro_center
                ]

                # Order the ring atoms starting from spiro center
                ordered_atoms = self._order_spiro_ring_atoms(
                    spiro_center, ring_atoms_except_center
                )

                spiro_info = SpiroInfo(
                    spiro_center=spiro_center,
                    ring_atoms=ordered_atoms,
                    spiro_center_locant=atom_locants.get(spiro_center, 0)
                )

                # Topology validation. A real spiro shares exactly 1 atom
                # (the spiro center) with the already-emitted ring system.
                # If any other ring atom is already indexed, this "spiro"
                # ring actually fuses/bridges to previously-emitted rings
                # through additional shared atoms — emitting it as
                # `spiro { ... }` would mislead the decoder into building
                # an invalid graph. Flag it so the writer emits a
                # `ring { ... }` block instead, which the decoder treats
                # as a standalone cycle that reuses the pre-existing
                # bridgehead locants for the shared atoms.
                pre_indexed_extras = [
                    a for a in ordered_atoms if a in self._indexed_atoms
                ]
                if pre_indexed_extras:
                    spiro_info.is_false_spiro = True
                    spiro_info.pre_indexed_extras = pre_indexed_extras

                # Assign locants to unindexed spiro ring atoms.
                # If every atom is already indexed, the ring has already been
                # fully described by earlier fused/bridged notation and a
                # second spiro description would be redundant.
                has_new_atoms = False
                next_locant = max(atom_locants.values()) + 1 if atom_locants else 1
                for atom_idx in ordered_atoms:
                    if atom_idx not in self._indexed_atoms:
                        atom_locants[atom_idx] = next_locant
                        spiro_info.ring_locants.append(next_locant)
                        self._indexed_atoms.add(atom_idx)
                        has_new_atoms = True
                        next_locant += 1
                    else:
                        spiro_info.ring_locants.append(atom_locants[atom_idx])

                if not has_new_atoms:
                    known_ring_ids.add(spiro_ring_id)
                    attached_ring_ids = self._detect_spiro_attached_rings(
                        spiro_ring_id, spiro_info, atom_locants
                    )
                    known_ring_ids.update(attached_ring_ids)
                    found_new = found_new or bool(attached_ring_ids)
                    continue

                self.spiros.append(spiro_info)

                # Find omitted rings attached to this spiro ring (for example
                # fused or bridged rings that belong to the same local spiro
                # subsystem but are not present in the main ring tree).
                attached_ring_ids = self._detect_spiro_attached_rings(
                    spiro_ring_id, spiro_info, atom_locants
                )

                # Mark as known so chained spiro connections can be found
                known_ring_ids.add(spiro_ring_id)
                known_ring_ids.update(attached_ring_ids)
                found_new = True

    def _detect_spiro_attached_rings(self, spiro_ring_id: int,
                                     spiro_info: SpiroInfo,
                                     atom_locants: Dict[int, int]) -> Set[int]:
        """Find omitted rings attached to a spiro ring that are not in the main tree.

        We support two safe attachment modes around a spiro ring:
        - fused rings transitively fused to the spiro ring
        - directly bridged rings attached to the spiro ring

        Recording the bridged attachment prevents duplicated spiro notation in
        spiro→bridged subsystems where a second ring shares the same spiro
        center but is really part of the already-discovered local subsystem.
        """
        tree_nodes = set(self.ring_tree.nodes())
        visited = {spiro_ring_id}
        queue = [spiro_ring_id]
        fused_ring_ids = []
        bridged_ring_ids = []

        while queue:
            current_ring = queue.pop(0)
            for neighbor in self.ring_graph.neighbors(current_ring):
                if neighbor in visited:
                    continue
                edge_data = self.ring_graph.get_edge_data(current_ring, neighbor)
                if neighbor in tree_nodes:
                    continue  # Already in main tree
                connection_type = edge_data.get('connection_type')
                if connection_type == 'fused':
                    visited.add(neighbor)
                    fused_ring_ids.append(neighbor)
                    queue.append(neighbor)
                elif connection_type == 'bridged' and current_ring == spiro_ring_id:
                    visited.add(neighbor)
                    bridged_ring_ids.append(neighbor)

        if not fused_ring_ids and not bridged_ring_ids:
            return set()

        # Index atoms of fused rings in BFS order
        next_locant = max(atom_locants.values()) + 1 if atom_locants else 1
        for attached_rid in fused_ring_ids + bridged_ring_ids:
            attached_ring = self.ring_nodes[attached_rid]
            # Order atoms: bridgeheads (shared with already-indexed atoms) at ends
            ordered = attached_ring.get_display_ordered_atoms(
                {idx: atom_locants[idx] for idx in self.bridgehead_atoms if idx in atom_locants},
                self.bridgehead_atoms,
                is_root=False
            )
            for atom_idx in ordered:
                if atom_idx not in self._indexed_atoms:
                    atom_locants[atom_idx] = next_locant
                    self._indexed_atoms.add(atom_idx)
                    next_locant += 1

        spiro_info.fused_ring_ids = fused_ring_ids
        spiro_info.bridged_ring_ids = bridged_ring_ids
        return set(fused_ring_ids) | set(bridged_ring_ids)

    def _order_spiro_ring_atoms(
        self,
        spiro_center: int,
        ring_atoms: List[int]
    ) -> List[int]:
        """
        Order spiro ring atoms starting from neighbors of spiro center.
        Prioritizes starting from higher atomic number atoms (heteroatoms first).
        """
        if not ring_atoms:
            return []

        ring_atom_set = set(ring_atoms)

        # Find neighbors of spiro center that are in the ring
        center_atom = self.mol.GetAtomWithIdx(spiro_center)
        start_candidates = [
            n.GetIdx() for n in center_atom.GetNeighbors()
            if n.GetIdx() in ring_atom_set
        ]

        if not start_candidates:
            return ring_atoms  # Fallback

        # Sort by atomic number (descending) - heteroatoms first
        start_candidates.sort(
            key=lambda idx: self.mol.GetAtomWithIdx(idx).GetAtomicNum(),
            reverse=True
        )
        start = start_candidates[0]
        ordered = [start]
        visited = {start, spiro_center}

        current = start
        while len(ordered) < len(ring_atoms):
            current_atom = self.mol.GetAtomWithIdx(current)
            next_atom = None
            for neighbor in current_atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx in ring_atom_set and n_idx not in visited:
                    next_atom = n_idx
                    break

            if next_atom is None:
                break

            ordered.append(next_atom)
            visited.add(next_atom)
            current = next_atom

        return ordered

    def _format_false_spiro_as_bridges(
        self,
        spiro: SpiroInfo,
        atom_locants: Optional[Dict[int, int]] = None,
        all_bridge_endpoints: Optional[Set[int]] = None,
    ) -> List[str]:
        """Convert a false-spiro (spiro ring that shares additional atoms
        with previously-emitted rings) into one or more `bridged { ... }`
        blocks.

        The cycle is walked from the spiro center, and each maximal
        contiguous segment of "new" atoms (atoms not already indexed when
        the spiro was detected) between two bridgeheads is emitted as one
        bridge block. The pre-emitted parent ring already supplies the
        complementary half-cycles, so the bridge bonds alone close the
        target ring correctly.
        """
        if atom_locants is None:
            atom_locants = {}
        if all_bridge_endpoints is None:
            all_bridge_endpoints = set()

        port_atoms = getattr(self, '_pending_port_atoms', None) or set()

        # Bridgeheads = spiro_center + atoms that were already indexed
        # before this spiro was detected.
        bridgeheads = {spiro.spiro_center, *spiro.pre_indexed_extras}

        # Full cycle order (no closing wrap).
        cycle = [spiro.spiro_center] + list(spiro.ring_atoms)
        n = len(cycle)

        # Walk the cycle and slice out each maximal run of NEW atoms.
        # Each run sits between two bridgeheads (one immediately before
        # the first new atom, one immediately after the last). Wrapping
        # across the cycle boundary is handled by doubling the indices.
        bridge_paths: List[Tuple[int, int, List[int]]] = []
        i = 0
        visited_runs = set()
        while i < n:
            if cycle[i] in bridgeheads:
                # Look ahead: find next bridgehead, collecting new atoms.
                j = (i + 1) % n
                path: List[int] = []
                while cycle[j] not in bridgeheads:
                    path.append(cycle[j])
                    j = (j + 1) % n
                    if j == i:
                        break
                key = (cycle[i], cycle[j], tuple(path))
                if path and key not in visited_runs:
                    bridge_paths.append((cycle[i], cycle[j], path))
                    visited_runs.add(key)
            i += 1

        # Build BridgeInfo for each path, then format.
        bridge_strs: List[str] = []
        for ep1_atom, ep2_atom, path in bridge_paths:
            ep1_loc = atom_locants.get(ep1_atom, 0)
            ep2_loc = atom_locants.get(ep2_atom, 0)
            # Normalize so endpoint1 has the smaller locant — keeps the
            # written form deterministic across runs.
            if ep1_loc > ep2_loc:
                ep1_atom, ep2_atom = ep2_atom, ep1_atom
                ep1_loc, ep2_loc = ep2_loc, ep1_loc
                path = list(reversed(path))

            bridge = BridgeInfo(
                endpoint1=ep1_atom,
                endpoint2=ep2_atom,
                path_atoms=list(path),
            )
            bridge.endpoint1_locant = ep1_loc
            bridge.endpoint2_locant = ep2_loc
            bridge.path_locants = [atom_locants.get(a, 0) for a in path]

            bridge_strs.append(
                f"bridged {{ {self._format_bridge_notation(bridge, all_bridge_endpoints, atom_locants, port_atoms)} }}"
            )
        return bridge_strs

    def _format_spiro_notation(self, spiro: SpiroInfo) -> str:
        """
        Format a spiro ring as LAUGHS notation.

        Spiro center shows locant, ring atoms show symbols only
        (unless they are bridgeheads shared with fused rings).
        Bond types (double/triple) between adjacent atoms are included.
        """
        tokens = []

        # Stereo / charge / isotope / radical dicts stashed by
        # RingSystem.write() for the current emit pass — used to inject
        # R/S markers on the spiro center and any chiral ring atoms, plus
        # E/Z on ring bonds, plus charge<±N> / mass<N> / radical<N> on
        # charged / isotope-labelled / radical atoms.
        atom_stereo = getattr(self, '_pending_atom_stereo', None) or {}
        bond_stereo_map = getattr(self, '_pending_bond_stereo', None) or {}
        atom_charge = getattr(self, '_pending_atom_charge', None) or {}
        atom_isotope = getattr(self, '_pending_atom_isotope', None) or {}
        atom_radical = getattr(self, '_pending_atom_radical', None) or {}

        # Build bridgehead locant map for atoms that are shared with fused rings
        bh_locants = {}
        if spiro.fused_ring_ids and self.parent_node and self.parent_node._atom_locants:
            atom_locants = self.parent_node._atom_locants
            for fused_rid in spiro.fused_ring_ids:
                fused_ring = self.ring_nodes[fused_rid]
                # Find the spiro ring node
                # The spiro ring is the one containing spiro.ring_atoms
                spiro_atoms_set = set(spiro.ring_atoms) | {spiro.spiro_center}
                shared = fused_ring.atoms & spiro_atoms_set
                for atom_idx in shared:
                    if atom_idx in atom_locants and atom_idx != spiro.spiro_center:
                        bh_locants[atom_idx] = atom_locants[atom_idx]

        # Also show locants for spiro-ring atoms that carry external
        # substituents — without the explicit locant, an `( at C13 phenyl )`
        # downstream cannot deterministically resolve to the bare `C`
        # token here (decoder would fall back to next-available numbering
        # and silently pick the wrong atom for complex polycyclics).
        port_locants = {}
        if self.parent_node and self.parent_node._atom_locants:
            atom_locants = self.parent_node._atom_locants
            port_atom_indices = {
                ci['local_atom_idx']
                for ci in (self.parent_node._connection_info or {}).values()
            }
            spiro_atoms_set = set(spiro.ring_atoms) | {spiro.spiro_center}
            for atom_idx in spiro_atoms_set:
                if (atom_idx in port_atom_indices
                        and atom_idx in atom_locants
                        and atom_idx != spiro.spiro_center
                        and atom_idx not in bh_locants):
                    port_locants[atom_idx] = atom_locants[atom_idx]

        # Spiro center with locant. Annotation order: isotope → charge → radical → stereo.
        center_atom = self.mol.GetAtomWithIdx(spiro.spiro_center)
        tokens.append(f"{center_atom.GetSymbol()}{spiro.spiro_center_locant}")
        if spiro.spiro_center in atom_isotope:
            m = atom_isotope[spiro.spiro_center]
            if m:
                tokens.append(f"mass{int(m)}")
        if spiro.spiro_center in atom_charge:
            ch = atom_charge.pop(spiro.spiro_center)
            if ch:
                tokens.append(charge_token(ch))
        if spiro.spiro_center in atom_radical:
            r = atom_radical.pop(spiro.spiro_center)
            if r:
                tokens.append(f"radical{int(r)}")
        if spiro.spiro_center in atom_stereo:
            tokens.append(f"_{atom_stereo.pop(spiro.spiro_center)}")

        # Bond from spiro center to first ring atom — emit inline so it
        # sits between center (+ optional stereo) and the first ring atom.
        if spiro.ring_atoms:
            first_bond = self.mol.GetBondBetweenAtoms(spiro.spiro_center, spiro.ring_atoms[0])
            if first_bond is not None:
                bt = first_bond.GetBondType()
                if bt == Chem.BondType.DOUBLE:
                    tokens.append("double")
                    key = tuple(sorted((spiro.spiro_center, spiro.ring_atoms[0])))
                    ez = bond_stereo_map.get(key)
                    if ez in ('E', 'Z'):
                        tokens.append(f"_{ez}")
                elif bt == Chem.BondType.TRIPLE:
                    tokens.append("triple")

        # Ring atoms with bond types
        for i, atom_idx in enumerate(spiro.ring_atoms):
            atom = self.mol.GetAtomWithIdx(atom_idx)
            symbol = atom.GetSymbol()
            # Number every atom, as the other block writers do.
            _all_locants = (
                self.parent_node._atom_locants if self.parent_node else None) or {}
            _loc = bh_locants.get(atom_idx, _all_locants.get(atom_idx))
            if _loc is not None:
                symbol = f"{symbol}{_loc}"
            tokens.append(symbol)
            # Annotation order: isotope → charge → radical → stereo.
            # All four pop — see the bridged writer for why.
            if atom_idx in atom_isotope:
                m = atom_isotope.pop(atom_idx)
                if m:
                    tokens.append(f"mass{int(m)}")
            if atom_idx in atom_charge:
                ch = atom_charge.pop(atom_idx)
                if ch:
                    tokens.append(charge_token(ch))
            if atom_idx in atom_radical:
                r = atom_radical.pop(atom_idx)
                if r:
                    tokens.append(f"radical{int(r)}")
            if atom_idx in atom_stereo:
                tokens.append(f"_{atom_stereo.pop(atom_idx)}")

            # Check bond to next atom
            if i < len(spiro.ring_atoms) - 1:
                next_atom_idx = spiro.ring_atoms[i + 1]
            else:
                # Last ring atom bonds back to spiro center
                next_atom_idx = spiro.spiro_center

            bond = self.mol.GetBondBetweenAtoms(atom_idx, next_atom_idx)
            if bond is not None:
                bond_type = bond.GetBondType()
                if bond_type == Chem.BondType.DOUBLE:
                    tokens.append("double")
                    key = tuple(sorted((atom_idx, next_atom_idx)))
                    ez = bond_stereo_map.get(key)
                    if ez in ('E', 'Z'):
                        tokens.append(f"_{ez}")
                elif bond_type == Chem.BondType.TRIPLE:
                    tokens.append("triple")

        # (The bond from spiro center to the first ring atom is emitted
        # inline above, right after the spiro center token, so we don't
        # need a post-hoc insert here.)

        return " ".join(tokens)

    # ==================== End Spiro Detection Methods ====================

    # ==================== End Bridge Detection Methods ====================

    def _emit_ring(self, ring_node: 'SingleRingNode', **kwargs) -> str:
        """Internal helper: call ring_node.write() injecting pending stereo /
        charge / isotope / radical dicts.

        RingSystem.write stashes per-call atom/bond stereo dicts, atom
        charge / isotope / radical dicts on the instance; this helper
        forwards them so each SingleRingNode emission picks up the same
        dicts without every call site having to repeat the kwargs.
        """
        pending_atom = getattr(self, '_pending_atom_stereo', None)
        pending_bond = getattr(self, '_pending_bond_stereo', None)
        pending_charge = getattr(self, '_pending_atom_charge', None)
        pending_isotope = getattr(self, '_pending_atom_isotope', None)
        pending_radical = getattr(self, '_pending_atom_radical', None)
        if pending_atom:
            kwargs.setdefault('atom_stereo', pending_atom)
        if pending_bond:
            kwargs.setdefault('bond_stereo', pending_bond)
        if pending_charge:
            kwargs.setdefault('atom_charge', pending_charge)
        if pending_isotope:
            kwargs.setdefault('atom_isotope', pending_isotope)
        if pending_radical:
            kwargs.setdefault('atom_radical', pending_radical)
        return ring_node.write(**kwargs)

    def write(self, as_child: bool = False,
              atom_stereo: Optional[Dict[int, str]] = None,
              bond_stereo: Optional[Dict[Tuple[int, int], str]] = None,
              atom_charge: Optional[Dict[int, int]] = None,
              atom_isotope: Optional[Dict[int, int]] = None,
              atom_radical: Optional[Dict[int, int]] = None) -> str:
        """
        Write the ring system in LAUGHS notation.

        Args:
            as_child: If True, use child form of pattern name
            atom_stereo: optional pre-filtered dict {local_atom_idx: 'R'/'S'}
                used in stereo mode. Caller (LAUGHSWriter) tracks first-mention
                and supplies only atoms whose stereo should be emitted here.
            bond_stereo: optional dict {(a1, a2): 'E'/'Z'} for ring-internal
                double bonds in stereo mode.

        Returns:
            String representation of the ring system
        """
        from .patterns import to_child_name

        if not self.ring_nodes:
            return ""

        # Stash stereo / charge / isotope / radical dicts so all internal
        # ring_node.write() calls can pick them up without threading kwargs
        # through every site.
        self._pending_atom_stereo = atom_stereo or {}
        self._pending_bond_stereo = bond_stereo or {}
        self._pending_atom_charge = atom_charge or {}
        self._pending_atom_isotope = atom_isotope or {}
        self._pending_atom_radical = atom_radical or {}

        traversal_order = self.get_traversal_order()
        
        is_complex = len(self.ring_nodes) > 1 or bool(self.bridges) or bool(self.spiros)

        if len(traversal_order) == 1:
            # Single ring (in fused tree) - but may have bridges
            ring_node = self.ring_nodes[traversal_order[0]]
            pattern_name = ring_node.match_ring_pattern()
            explicit_unsaturated_carbocycle_root = (
                is_complex
                and all(symbol == 'C' for symbol in ring_node.atom_symbols)
                and ring_node.double_bond_count > 0
                and pattern_name != 'benzene'
            )
            if (
                is_complex
                and pattern_name == 'benzene'
                and getattr(ring_node, 'aromatic_by_conjugation', False)
                and not getattr(ring_node, 'aromatic_by_atoms', True)
            ):
                pattern_name = 'cyclohexane'
            # Skip pattern name for heteroatom rings in complex ring systems
            has_heteroatom = any(s != 'C' for s in ring_node.atom_symbols)
            if explicit_unsaturated_carbocycle_root or (is_complex and has_heteroatom):
                pattern_name = None
            if pattern_name:
                if as_child:
                    pattern_name = to_child_name(pattern_name)
                ring_str = pattern_name
            else:
                # Pass all_locants for proper atom ordering based on connection point
                all_locants = None
                bridgehead_locants = {}
                if self.parent_node and self.parent_node._atom_locants:
                    all_locants = self.parent_node._atom_locants
                    bridgehead_locants = {
                        idx: self.parent_node._atom_locants[idx]
                        for idx in self.bridgehead_atoms
                        if idx in self.parent_node._atom_locants
                    }
                ring_str = self._emit_ring(
                    ring_node,
                    bridgehead_locants=bridgehead_locants,
                    bridgehead_atoms=self.bridgehead_atoms,
                    all_locants=all_locants,
                )

            # Append bridge and spiro notation if they exist
            if self.bridges or self.spiros:
                parts = [ring_str]
                # Collect all bridge endpoints for proper locant display
                all_bridge_endpoints = set()
                for b in self.bridges:
                    all_bridge_endpoints.add(b.endpoint1)
                    all_bridge_endpoints.add(b.endpoint2)
                # Get atom_locants from parent
                atom_locants = {}
                if self.parent_node and self.parent_node._atom_locants:
                    atom_locants = self.parent_node._atom_locants

                # Track bonds described so far. Used to decide whether a
                # spiro-attached bridged ring still needs to be emitted, and
                # to score bridged path selection against bonds already
                # covered by earlier emissions.
                def _bp(a: int, b: int) -> Tuple[int, int]:
                    return (a, b) if a <= b else (b, a)

                emitted_pairs: Set[Tuple[int, int]] = set()
                for a1, a2, _bt in ring_node.ring_bonds:
                    emitted_pairs.add(_bp(a1, a2))
                for bridge in self.bridges:
                    prev_atom = bridge.endpoint1
                    for atom in bridge.path_atoms:
                        emitted_pairs.add(_bp(prev_atom, atom))
                        prev_atom = atom
                    emitted_pairs.add(_bp(prev_atom, bridge.endpoint2))
                for spiro in self.spiros:
                    full_atoms = [spiro.spiro_center] + list(spiro.ring_atoms)
                    for i in range(len(full_atoms) - 1):
                        emitted_pairs.add(_bp(full_atoms[i], full_atoms[i + 1]))
                    if spiro.ring_atoms:
                        emitted_pairs.add(
                            _bp(spiro.ring_atoms[-1], spiro.spiro_center)
                        )

                for bridge in self.bridges:
                    bridge_str = f"bridged {{ {self._format_bridge_notation(bridge, all_bridge_endpoints, atom_locants)} }}"
                    parts.append(bridge_str)
                for spiro in self.spiros:
                    if spiro.is_false_spiro:
                        # False-spiro: emit each contiguous sub-path of new
                        # atoms between two bridgeheads as a `bridged {...}`
                        # block. The pre-emitted parent ring already supplies
                        # the other side of every cycle, so the bridge bonds
                        # alone close the false-spiro ring correctly.
                        bridge_strs = self._format_false_spiro_as_bridges(
                            spiro, atom_locants, all_bridge_endpoints
                        )
                        parts.extend(bridge_strs)
                    else:
                        spiro_str = f"spiro {{ {self._format_spiro_notation(spiro)} }}"
                        parts.append(spiro_str)
                    if spiro.fused_ring_ids or spiro.bridged_ring_ids:
                        spiro_locants = atom_locants
                        for fused_rid in spiro.fused_ring_ids:
                            fused_ring = self.ring_nodes[fused_rid]
                            fused_str = self._emit_ring(
                                fused_ring,
                                bridgehead_locants=spiro_locants,
                                bridgehead_atoms=self.bridgehead_atoms,
                                prefix="fused",
                                all_locants=spiro_locants,
                                bridge_endpoints=all_bridge_endpoints,
                            )
                            parts.append(fused_str)
                            for a1, a2, _bt in fused_ring.ring_bonds:
                                emitted_pairs.add(_bp(a1, a2))
                        for bridged_rid in spiro.bridged_ring_ids:
                            bridged_ring = self.ring_nodes[bridged_rid]
                            ring_pairs = {
                                _bp(a1, a2)
                                for a1, a2, _bt in bridged_ring.ring_bonds
                            }
                            # Skip only when every ring bond is already
                            # described. Earlier the check looked at atom
                            # coverage, which silently dropped rings whose
                            # atoms had locants from detect_bridges but whose
                            # bonds were not yet emitted anywhere.
                            if ring_pairs <= emitted_pairs:
                                continue
                            # Force all_locants for bridgehead_locants so
                            # every ring atom (including non-bridgeheads like
                            # phenyl-ring carbons) shows its explicit locant.
                            # Without this, bare 'C' tokens get fresh locants
                            # in the decoder that don't match the encoder.
                            bridged_str = self._emit_ring(
                                bridged_ring,
                                bridgehead_locants=spiro_locants,
                                bridgehead_atoms=self.bridgehead_atoms,
                                prefix="bridged",
                                all_locants=spiro_locants,
                                bridge_endpoints=all_bridge_endpoints,
                                emitted_bond_pairs=emitted_pairs,
                            )
                            parts.append(bridged_str)
                            emitted_path = bridged_ring._last_emitted_atoms or []
                            for k in range(len(emitted_path) - 1):
                                emitted_pairs.add(
                                    _bp(emitted_path[k], emitted_path[k + 1])
                                )
                return ' '.join(parts)
            return ring_str
        
        # Multiple rings - get bridgehead locants
        # Use parent_node._atom_locants if available (unified with _compute_ring_locants)
        if self.parent_node and self.parent_node._atom_locants:
            bridgehead_locants = {
                idx: self.parent_node._atom_locants[idx]
                for idx in self.bridgehead_atoms
                if idx in self.parent_node._atom_locants
            }
        else:
            # Fallback: compute locants using single-phase priority-order
            # approach (mirrors _compute_ring_locants logic), then extract
            # only bridgehead locants for ring notation output.
            all_locants: Dict[int, int] = {}
            next_locant = 1
            assigned: Set[int] = set()
            ring_ids_sorted = sorted(
                self.ring_nodes.keys(),
                key=lambda rid: self.ring_nodes[rid].get_priority_key()
            )
            for ring_id in ring_ids_sorted:
                ring_node = self.ring_nodes[ring_id]
                is_root_ring = (self.parent(ring_id) is None)
                ordered_atoms = ring_node.get_display_ordered_atoms(
                    all_locants, self.bridgehead_atoms, is_root=is_root_ring
                )
                for atom_idx in ordered_atoms:
                    if atom_idx not in assigned:
                        all_locants[atom_idx] = next_locant
                        next_locant += 1
                        assigned.add(atom_idx)
            bridgehead_locants = {
                idx: all_locants[idx]
                for idx in self.bridgehead_atoms
                if idx in all_locants
            }

        # Get all locants from parent_node for root ring ordering
        all_locants = None
        if self.parent_node and self.parent_node._atom_locants:
            all_locants = self.parent_node._atom_locants

        # Use the writing order set by _compute_locants_impl for consistency
        # This ensures write() outputs rings in the same order as locant assignment
        if self._locant_writing_order is not None:
            writing_order = self._locant_writing_order
        else:
            # Fallback: Root ring stays first, other rings sorted by bridgehead locants
            root_ring = traversal_order[0] if traversal_order else None
            other_rings = traversal_order[1:] if len(traversal_order) > 1 else []

            # Sort other rings by their minimum bridgehead locant
            def get_min_bridgehead_locant(ring_id: int) -> tuple:
                ring = self.ring_nodes[ring_id]
                bh_locants = [
                    bridgehead_locants[idx]
                    for idx in ring.atoms
                    if idx in bridgehead_locants
                ]
                return tuple(sorted(bh_locants)) if bh_locants else (999,)

            other_rings_sorted = sorted(other_rings, key=get_min_bridgehead_locant)
            writing_order = [root_ring] + other_rings_sorted if root_ring is not None else []

        # Pre-calculate bridge endpoints for all bridged rings
        # This is needed to know which atoms should show locants (endpoints of later rings)
        # Calculate iteratively: earlier rings' junction endpoints exclude later rings from using them
        bridge_endpoints: Dict[int, Set[int]] = {}
        used_junction_endpoints: Set[int] = set()  # Junction atoms already used as endpoints

        # Collect all bridge endpoints from self.bridges (detected bridges after tree building)
        # These endpoints should show locants in fused ring expressions too
        all_detected_bridge_endpoints: Set[int] = set()
        for bridge in self.bridges:
            all_detected_bridge_endpoints.add(bridge.endpoint1)
            all_detected_bridge_endpoints.add(bridge.endpoint2)

        # Add bridge endpoints to bridgehead_locants
        # so they show locants in fused ring expressions
        if all_locants:
            for endpoint in all_detected_bridge_endpoints:
                if endpoint in all_locants and endpoint not in bridgehead_locants:
                    bridgehead_locants[endpoint] = all_locants[endpoint]

        for ring_id in writing_order:
            ring_node = self.ring_nodes[ring_id]
            parent_id = self.parent(ring_id)
            if parent_id is None:
                continue  # Root ring doesn't have bridge endpoints

            conn_type = self.get_connection(parent_id, ring_id)
            if conn_type != "bridged":
                continue

            # Calculate parent_shared and sibling_shared for endpoint calculation
            parent_ring = self.ring_nodes[parent_id]
            parent_shared = ring_node.atoms & parent_ring.atoms
            sibling_shared = set()
            for other_id, other_ring in self.ring_nodes.items():
                if other_id != ring_id and other_id != parent_id:
                    sibling_shared |= (ring_node.atoms & other_ring.atoms)

            # Calculate junction atoms for this ring
            junction_atoms = parent_shared & sibling_shared

            endpoints = ring_node.get_bridge_endpoints(
                bridgehead_locants=bridgehead_locants,
                bridgehead_atoms=self.bridgehead_atoms,
                parent_shared_atoms=parent_shared,
                sibling_shared_atoms=sibling_shared,
                excluded_junctions=used_junction_endpoints
            )
            bridge_endpoints[ring_id] = endpoints

            # Add any junction atoms that are endpoints to the "used" set
            # This prevents later rings from extending to these junctions
            used_junction_endpoints |= (endpoints & junction_atoms)

        parts = []
        write_excluded_junctions: Set[int] = set()  # Track junctions used for path extraction
        emitted_bridgeheads: Set[int] = set()

        for idx, ring_id in enumerate(writing_order):
            ring_node = self.ring_nodes[ring_id]

            parent_id = self.parent(ring_id)
            is_root = (parent_id is None)

            if is_root:
                pattern_name = ring_node.match_ring_pattern()
                explicit_unsaturated_carbocycle_root = (
                    is_complex
                    and all(symbol == 'C' for symbol in ring_node.atom_symbols)
                    and ring_node.double_bond_count > 0
                    and pattern_name != 'benzene'
                )
                if (
                    is_complex
                    and pattern_name == 'benzene'
                    and getattr(ring_node, 'aromatic_by_conjugation', False)
                    and not getattr(ring_node, 'aromatic_by_atoms', True)
                ):
                    pattern_name = 'cyclohexane'
                # Skip pattern name for heteroatom rings in complex ring systems
                has_heteroatom = any(s != 'C' for s in ring_node.atom_symbols)
                if explicit_unsaturated_carbocycle_root or (is_complex and has_heteroatom):
                    pattern_name = None
                if pattern_name:
                    if as_child:
                        pattern_name = to_child_name(pattern_name)
                    ring_str = pattern_name
                else:
                    ring_str = self._emit_ring(
                        ring_node,
                        bridgehead_locants=bridgehead_locants,
                        bridgehead_atoms=self.bridgehead_atoms,
                        prefix="ring",
                        all_locants=all_locants,  # Pass all locants for root ring
                        bridge_endpoints=all_detected_bridge_endpoints,
                    )
            else:
                conn_type = self.get_connection(parent_id, ring_id)
                prefix = conn_type if conn_type else "ring"

                # For bridged rings, calculate atoms shared with parent and siblings
                parent_shared = None
                sibling_shared = None
                locants_to_show = None
                excluded_for_write = None
                if prefix == "bridged" and parent_id is not None:
                    parent_ring = self.ring_nodes[parent_id]
                    parent_shared = ring_node.atoms & parent_ring.atoms

                    # Calculate sibling_shared: atoms shared with sibling rings (not parent)
                    sibling_shared = set()
                    for other_id, other_ring in self.ring_nodes.items():
                        if other_id != ring_id and other_id != parent_id:
                            sibling_shared |= (ring_node.atoms & other_ring.atoms)

                    # Calculate locants_to_show: this ring's endpoints + later rings' endpoints
                    locants_to_show = set(bridge_endpoints.get(ring_id, set()))
                    # Add endpoints from rings written AFTER this one
                    for later_ring_id in writing_order[idx + 1:]:
                        later_endpoints = bridge_endpoints.get(later_ring_id, set())
                        # Only add endpoints that are also in this ring
                        locants_to_show |= (later_endpoints & ring_node.atoms)

                    # Pass excluded junctions for path extraction
                    excluded_for_write = write_excluded_junctions.copy()

                    # Calculate junction atoms and update excluded set
                    junction_atoms = parent_shared & sibling_shared
                    endpoints = bridge_endpoints.get(ring_id, set())
                    write_excluded_junctions |= (endpoints & junction_atoms)

                ring_str = self._emit_ring(
                    ring_node,
                    bridgehead_locants=bridgehead_locants,
                    bridgehead_atoms=self.bridgehead_atoms,
                    prefix=prefix,
                    all_locants=all_locants,
                    parent_shared_atoms=parent_shared,
                    sibling_shared_atoms=sibling_shared,
                    locants_to_show=locants_to_show,
                    excluded_junctions=excluded_for_write,
                    bridge_endpoints=all_detected_bridge_endpoints,
                    emitted_bridgeheads=emitted_bridgeheads,
                )

            parts.append(ring_str)
            emitted_bridgeheads.update(ring_node.atoms & self.bridgehead_atoms)

        # Some compact bridged rings are fully composed of already-indexed
        # bridgehead atoms. When they add no new atoms, their structure is
        # already represented by bridge-path notation and should not be
        # emitted again as a separate bridged ring.
        written_ring_ids = set(writing_order)

        def _bond_pair(atom1: int, atom2: int) -> Tuple[int, int]:
            return (atom1, atom2) if atom1 <= atom2 else (atom2, atom1)

        # `emitted_bond_pairs` is the full "known" bond set used for path
        # scoring (extra_bridged) and uncovered-bond criteria
        # (extra_bridged/fused). It pre-includes self.bridges bonds so that
        # those criteria don't over-emit rings already described by an
        # incoming bridge.
        # `subsumption_pool` is the set of bonds described by sources OTHER
        # than the bridges in self.bridges. It grows as we emit, and is the
        # correct set to check when deciding whether to suppress a bridge
        # whose path is fully covered by other emissions.
        emitted_bond_pairs: Set[Tuple[int, int]] = set()
        subsumption_pool: Set[Tuple[int, int]] = set()
        for ring_id in written_ring_ids:
            ring_node = self.ring_nodes[ring_id]
            for atom1, atom2, _bond_type in ring_node.ring_bonds:
                pair = _bond_pair(atom1, atom2)
                emitted_bond_pairs.add(pair)
                subsumption_pool.add(pair)
        for bridge in self.bridges:
            prev_atom = bridge.endpoint1
            for atom in bridge.path_atoms:
                emitted_bond_pairs.add(_bond_pair(prev_atom, atom))
                prev_atom = atom
            emitted_bond_pairs.add(_bond_pair(prev_atom, bridge.endpoint2))

        # Rings already covered by spiro notation (the spiro ring itself plus
        # any fused/bridged rings attached to it) must not be re-emitted as
        # extra bridged/fused, or the same ring appears twice in the output.
        spiro_subsystem_ring_ids: Set[int] = set()
        for spiro in self.spiros:
            spiro_ring_atoms = {spiro.spiro_center} | set(spiro.ring_atoms)
            for rid, rn in self.ring_nodes.items():
                if rn.atoms == spiro_ring_atoms:
                    spiro_subsystem_ring_ids.add(rid)
            spiro_subsystem_ring_ids.update(spiro.fused_ring_ids)
            spiro_subsystem_ring_ids.update(spiro.bridged_ring_ids)

        # Emit extra fused rings (rings outside the spanning tree that are
        # fused-only). Done BEFORE self.bridges so that a bridge whose bonds
        # are subsumed by an extra fused ring can be suppressed.
        extra_bridgehead_locants = {
            idx: all_locants[idx]
            for idx in self.bridgehead_atoms
            if idx in all_locants
        } if all_locants else bridgehead_locants
        spiro_fused_ring_ids = {
            fused_rid
            for spiro in self.spiros
            for fused_rid in spiro.fused_ring_ids
        }
        extra_fused_ring_ids = []
        for ring_id, ring_node in self.ring_nodes.items():
            if (
                ring_id in written_ring_ids
                or ring_id in spiro_fused_ring_ids
                or ring_id in spiro_subsystem_ring_ids
            ):
                continue
            edge_types = {
                data.get('connection_type')
                for _, _, data in self.ring_graph.edges(ring_id, data=True)
            }
            # Single-connection fused-only rings fill spanning-tree gaps
            # even when all their bonds are already covered.
            if (
                edge_types
                and edge_types <= {"fused"}
                and self.ring_graph.degree(ring_id) <= 1
            ):
                extra_fused_ring_ids.append(ring_id)
                continue
            # Multi-connection rings (fused, spiro, mixed) are usually
            # described by the main topology already. But for rings with
            # uncovered bonds (e.g. a fused+spiro ring whose closing edge
            # isn't captured by any bridge or other fused emission), emit
            # as an extra fused so the decoder reconstructs the bond.
            if not edge_types or 'fused' not in edge_types and 'spiro' not in edge_types:
                continue
            ring_bond_pairs = {
                _bond_pair(a1, a2) for a1, a2, _bt in ring_node.ring_bonds
            }
            if not ring_bond_pairs <= emitted_bond_pairs:
                extra_fused_ring_ids.append(ring_id)

        def _extra_fused_key(ring_id: int) -> tuple:
            locs = [
                extra_bridgehead_locants[idx]
                for idx in self.ring_nodes[ring_id].atoms
                if idx in extra_bridgehead_locants
            ]
            return tuple(sorted(locs)) if locs else (999,)

        # Track atoms whose locant the decoder will know about by the time
        # we emit each subsequent block. An extra fused ring that references
        # an explicit locant (e.g. "C19", "N20") which has NOT yet been
        # introduced by an earlier emission would mislead the decoder into
        # treating those tokens as new atoms — silently splitting the
        # molecule. So we split extra fused rings into "ready" (all atoms
        # already defined) and "deferred" (depends on atoms introduced by
        # bridges/spiros emitted later), then emit the deferred set after
        # bridges + spiros.
        defined_atoms: Set[int] = set()
        for written_rid in written_ring_ids:
            defined_atoms |= self.ring_nodes[written_rid].atoms

        ready_extra_fused = []
        deferred_extra_fused = []
        for ring_id in sorted(extra_fused_ring_ids, key=_extra_fused_key):
            ring_node = self.ring_nodes[ring_id]
            if ring_node.atoms <= defined_atoms:
                ready_extra_fused.append(ring_id)
            else:
                deferred_extra_fused.append(ring_id)

        def _emit_extra_fused(ring_id):
            ring_node = self.ring_nodes[ring_id]
            # Pass all_locants as bridgehead_locants so every ring atom
            # shows its locant explicitly. By the time we emit this ring,
            # all its atoms have locants already known to the decoder
            # (either from earlier rings or from bridges/spiros emitted
            # before this in the deferred path).
            extra_fused_locants_for_write = all_locants or extra_bridgehead_locants
            parts.append(
                self._emit_ring(
                    ring_node,
                    bridgehead_locants=extra_fused_locants_for_write,
                    bridgehead_atoms=self.bridgehead_atoms,
                    prefix="fused",
                    all_locants=all_locants,
                    bridge_endpoints=all_detected_bridge_endpoints,
                )
            )
            # Fused emission describes every ring bond, so mark them all
            # covered for subsequent bridge subsumption checks.
            for a1, a2, _bt in ring_node.ring_bonds:
                pair = _bond_pair(a1, a2)
                emitted_bond_pairs.add(pair)
                subsumption_pool.add(pair)
            written_ring_ids.add(ring_id)
            defined_atoms.update(ring_node.atoms)

        for ring_id in ready_extra_fused:
            _emit_extra_fused(ring_id)

        # Add bridge notation for detected bridges
        if self.bridges:
            # Collect all bridge endpoints for proper locant display
            all_bridge_endpoints = set()
            for b in self.bridges:
                all_bridge_endpoints.add(b.endpoint1)
                all_bridge_endpoints.add(b.endpoint2)
            bridge_locants_for_extra = all_locants if all_locants else bridgehead_locants
            # Get atom_locants from parent
            atom_locants = {}
            if self.parent_node and self.parent_node._atom_locants:
                atom_locants = self.parent_node._atom_locants
            for bridge in self.bridges:
                # Skip bridges whose every bond is already described by an
                # earlier non-bridge emission (writing_order, extra_bridged,
                # extra_fused, or a previously-emitted bridge). This prevents
                # redundant "bridged { ... }" tokens when an extra fused ring
                # already subsumes the path. We check against subsumption_pool
                # rather than emitted_bond_pairs because the latter pre-
                # includes self.bridges' own bonds, which would make every
                # bridge trivially subsumed by itself.
                bridge_bond_pairs = []
                prev_atom = bridge.endpoint1
                for atom in bridge.path_atoms:
                    bridge_bond_pairs.append(_bond_pair(prev_atom, atom))
                    prev_atom = atom
                bridge_bond_pairs.append(_bond_pair(prev_atom, bridge.endpoint2))
                if bridge_bond_pairs and all(
                    p in subsumption_pool for p in bridge_bond_pairs
                ):
                    continue

                bridge_atom_set = {bridge.endpoint1, bridge.endpoint2, *bridge.path_atoms}
                matching_ring_id = None
                for ring_id, ring_node in self.ring_nodes.items():
                    if ring_id in written_ring_ids:
                        continue
                    if bridge_atom_set == ring_node.atoms:
                        matching_ring_id = ring_id
                        break

                if matching_ring_id is not None:
                    matching_ring = self.ring_nodes[matching_ring_id]
                    matching_edge_types = {
                        data.get('connection_type')
                        for _, _, data in self.ring_graph.edges(matching_ring_id, data=True)
                    }
                    if 'fused' in matching_edge_types:
                        parts.append(
                            matching_ring.write(
                                bridgehead_locants=bridge_locants_for_extra,
                                bridgehead_atoms=self.bridgehead_atoms,
                                prefix="fused",
                                all_locants=all_locants,
                                bridge_endpoints=all_detected_bridge_endpoints,
                            )
                        )
                        for a1, a2, _bt in matching_ring.ring_bonds:
                            pair = _bond_pair(a1, a2)
                            emitted_bond_pairs.add(pair)
                            subsumption_pool.add(pair)
                        written_ring_ids.add(matching_ring_id)
                        continue
                # If the bridge path exactly matches the atom set of a ring
                # that has already been written elsewhere, emitting it again is
                # redundant and can mislabel a fused ring as bridged. Rings that
                # exist in the ring graph but were not written must still be
                # emitted here so the topology is not lost.
                if any(
                    bridge_atom_set == self.ring_nodes[ring_id].atoms
                    for ring_id in written_ring_ids
                ):
                    continue
                bridge_str = f"bridged {{ {self._format_bridge_notation(bridge, all_bridge_endpoints, atom_locants)} }}"
                parts.append(bridge_str)
                for pair in bridge_bond_pairs:
                    emitted_bond_pairs.add(pair)
                    subsumption_pool.add(pair)
                # Mark bridge atoms as "emitted" so the extra_bridged loop
                # below knows their locants are already introduced and can
                # route its path through them (avoiding bare middle atoms
                # whose decoder "next available" wouldn't match the
                # encoder's pre-assigned locant).
                emitted_bridgeheads.add(bridge.endpoint1)
                emitted_bridgeheads.add(bridge.endpoint2)
                for atom in bridge.path_atoms:
                    emitted_bridgeheads.add(atom)

        # Emit extra bridged rings (rings outside the spanning tree that
        # contain bridged connections and still have uncovered bonds). Done
        # AFTER self.bridges so that locants introduced by detect_bridges
        # (and shown in the bridge tokens above) are already known to the
        # decoder by the time this loop's "next available" assignments run.
        extra_bridged_ring_ids = []
        for ring_id, ring_node in self.ring_nodes.items():
            if ring_id in written_ring_ids or ring_id in spiro_subsystem_ring_ids:
                continue
            edge_types = [
                data.get('connection_type')
                for _, _, data in self.ring_graph.edges(ring_id, data=True)
            ]
            if 'bridged' not in edge_types:
                continue
            indexed_atoms = set(all_locants.keys()) if all_locants else set(bridgehead_locants.keys())
            if not ring_node.atoms <= indexed_atoms:
                extra_bridged_ring_ids.append(ring_id)
                continue
            ring_bond_pairs_check = {
                _bond_pair(atom1, atom2)
                for atom1, atom2, _bond_type in ring_node.ring_bonds
            }
            if not ring_bond_pairs_check <= emitted_bond_pairs:
                extra_bridged_ring_ids.append(ring_id)

        def _extra_bridged_key(ring_id: int) -> tuple:
            locs = [
                bridgehead_locants[idx]
                for idx in self.ring_nodes[ring_id].atoms
                if idx in bridgehead_locants
            ]
            return tuple(sorted(locs)) if locs else (999,)

        for ring_id in sorted(extra_bridged_ring_ids, key=_extra_bridged_key):
            ring_node = self.ring_nodes[ring_id]
            ring_node._last_emitted_atoms = None
            parts.append(
                self._emit_ring(
                    ring_node,
                    bridgehead_locants=bridgehead_locants,
                    bridgehead_atoms=self.bridgehead_atoms,
                    prefix="bridged",
                    all_locants=all_locants,
                    bridge_endpoints=all_detected_bridge_endpoints,
                    emitted_bridgeheads=emitted_bridgeheads,
                    emitted_bond_pairs=emitted_bond_pairs,
                )
            )
            # Mark bonds actually described by the chosen bridged path as
            # covered, so subsequent extra-bridged rings can target the
            # remaining uncovered bonds instead of duplicating these.
            emitted_path = ring_node._last_emitted_atoms or []
            for k in range(len(emitted_path) - 1):
                pair = _bond_pair(emitted_path[k], emitted_path[k + 1])
                emitted_bond_pairs.add(pair)
                subsumption_pool.add(pair)
            written_ring_ids.add(ring_id)

        # Add spiro notation for detected spiro rings
        for spiro in self.spiros:
            if spiro.is_false_spiro:
                bridge_strs = self._format_false_spiro_as_bridges(
                    spiro, all_locants, all_detected_bridge_endpoints
                )
                parts.extend(bridge_strs)
            else:
                spiro_str = f"spiro {{ {self._format_spiro_notation(spiro)} }}"
                parts.append(spiro_str)

            # Track spiro-described bonds so spiro-attached emissions don't
            # double-describe them and can score paths against what's left.
            full_atoms = [spiro.spiro_center] + list(spiro.ring_atoms)
            for i in range(len(full_atoms) - 1):
                pair = _bond_pair(full_atoms[i], full_atoms[i + 1])
                emitted_bond_pairs.add(pair)
                subsumption_pool.add(pair)
            if spiro.ring_atoms:
                pair = _bond_pair(spiro.ring_atoms[-1], spiro.spiro_center)
                emitted_bond_pairs.add(pair)
                subsumption_pool.add(pair)

            # Add omitted rings attached to this spiro ring.
            if spiro.fused_ring_ids or spiro.bridged_ring_ids:
                spiro_locants = all_locants
                for fused_rid in spiro.fused_ring_ids:
                    fused_ring = self.ring_nodes[fused_rid]
                    fused_str = self._emit_ring(
                        fused_ring,
                        bridgehead_locants=spiro_locants,
                        bridgehead_atoms=self.bridgehead_atoms,
                        prefix="fused",
                        all_locants=spiro_locants,
                        bridge_endpoints=all_detected_bridge_endpoints,
                    )
                    parts.append(fused_str)
                    for a1, a2, _bt in fused_ring.ring_bonds:
                        pair = _bond_pair(a1, a2)
                        emitted_bond_pairs.add(pair)
                        subsumption_pool.add(pair)
                for bridged_rid in spiro.bridged_ring_ids:
                    bridged_ring = self.ring_nodes[bridged_rid]
                    ring_pairs = {
                        _bond_pair(a1, a2)
                        for a1, a2, _bt in bridged_ring.ring_bonds
                    }
                    # Skip when every ring bond is already described
                    # elsewhere; otherwise pick a path that targets the
                    # remaining uncovered bonds.
                    if ring_pairs <= emitted_bond_pairs:
                        continue
                    bridged_ring._last_emitted_atoms = None
                    bridged_str = self._emit_ring(
                        bridged_ring,
                        bridgehead_locants=spiro_locants,
                        bridgehead_atoms=self.bridgehead_atoms,
                        prefix="bridged",
                        all_locants=spiro_locants,
                        bridge_endpoints=all_detected_bridge_endpoints,
                        emitted_bond_pairs=emitted_bond_pairs,
                    )
                    parts.append(bridged_str)
                    emitted_path = bridged_ring._last_emitted_atoms or []
                    for k in range(len(emitted_path) - 1):
                        pair = _bond_pair(emitted_path[k], emitted_path[k + 1])
                        emitted_bond_pairs.add(pair)
                        subsumption_pool.add(pair)

        # Finally emit any "deferred" extra fused rings whose atoms
        # depended on locants introduced by the bridges/spiros above.
        # By this point every locant they reference has been emitted, so
        # the decoder can resolve "C19"/"N20"-style tokens correctly
        # instead of treating them as new atoms (which would silently
        # split the molecule).
        for ring_id in deferred_extra_fused:
            _emit_extra_fused(ring_id)

        return ' '.join(parts)

    def __repr__(self):
        n_rings = len(self.ring_nodes)
        n_bridgeheads = len(self.bridgehead_atoms)
        return f"RingSystem(rings={n_rings}, bridgeheads={n_bridgeheads})"


class LinearCarbonChainNode:
    """
    Structural analysis of a linear carbon chain, analogous to SingleRingNode
    for ring systems.  Receives a mol and connection_info, computes chain
    properties at init time, and exposes methods for direction scoring and
    bond detection.
    """

    def __init__(self, mol: Chem.Mol, connection_info: Dict[int, Dict]):
        self.mol = mol
        self._connection_info = connection_info

        # Populated by _compute_structure()
        self.carbon_atoms: List = []
        self.carbon_indices: Set[int] = set()
        self.terminal_carbons: List[int] = []
        self.longest_path: List[int] = []
        self.multi_bond_pairs: List[Tuple[int, int]] = []
        self.substituent_count: Dict[int, int] = {}

        self._compute_structure()

    @property
    def n_carbons(self):
        return len(self.carbon_atoms)

    def _compute_structure(self):
        self.carbon_atoms = [a for a in self.mol.GetAtoms()
                             if a.GetAtomicNum() == 6]
        if not self.carbon_atoms:
            return

        self.carbon_indices = set(a.GetIdx() for a in self.carbon_atoms)

        # Find terminal carbons (carbons with at most 1 carbon neighbor)
        for atom in self.carbon_atoms:
            carbon_neighbors = [n for n in atom.GetNeighbors()
                                if n.GetAtomicNum() == 6]
            if len(carbon_neighbors) <= 1:
                self.terminal_carbons.append(atom.GetIdx())
        if not self.terminal_carbons:
            self.terminal_carbons = [self.carbon_atoms[0].GetIdx()]

        # Find the longest carbon path (always terminal -> terminal)
        for terminal in self.terminal_carbons:
            path = self._find_path_dfs(terminal)
            if len(path) > len(self.longest_path):
                self.longest_path = path

        # Collect per-carbon substituent counts
        for conn_info in self._connection_info.values():
            local_idx = conn_info['local_atom_idx']
            if local_idx in self.carbon_indices:
                self.substituent_count[local_idx] = self.substituent_count.get(local_idx, 0) + 1

        # Collect double / triple bond pairs
        seen_bonds: set = set()
        for atom in self.carbon_atoms:
            a_idx = atom.GetIdx()
            for neighbor in atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx in self.carbon_indices:
                    bond = self.mol.GetBondBetweenAtoms(a_idx, n_idx)
                    if bond and bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
                        pair = (min(a_idx, n_idx), max(a_idx, n_idx))
                        if pair not in seen_bonds:
                            seen_bonds.add(pair)
                            self.multi_bond_pairs.append(pair)

    def _find_path_dfs(self, start_idx: int) -> List[int]:
        best_path = [start_idx]

        def dfs(current_idx: int, path: List[int], visited: set):
            nonlocal best_path
            if len(path) > len(best_path):
                best_path = path.copy()
            atom = self.mol.GetAtomWithIdx(current_idx)
            for neighbor in atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx in self.carbon_indices and n_idx not in visited:
                    visited.add(n_idx)
                    path.append(n_idx)
                    dfs(n_idx, path, visited)
                    path.pop()
                    visited.remove(n_idx)

        dfs(start_idx, [start_idx], {start_idx})
        return best_path

    def get_chosen_path(self, child_priorities: Dict[int, List[tuple]]) -> List[int]:
        """
        Return the directionally-optimal path using 3-tier scoring.

        Args:
            child_priorities: Per-atom list of (connected_atom_num,) tuples,
                              set by FragmentSystem.
        """
        if not self.longest_path:
            return []

        # Tier 2: per-carbon max fragment priority (by connected atom's atomic number)
        fragment_priority: Dict[int, tuple] = {}
        for idx in self.carbon_indices:
            priorities = child_priorities.get(idx, [])
            if priorities:
                fragment_priority[idx] = max(priorities)

        def _neg_frag_priority(prio: tuple) -> tuple:
            # prio is (connected_atom_num,)
            return tuple(-x for x in prio)

        def direction_score(path: List[int]) -> tuple:
            locants = {idx: loc for loc, idx in enumerate(path, start=1)}

            # Substituent locants: sorted locants of substituted carbons
            sub_items = []
            for idx in path:
                cnt = self.substituent_count.get(idx, 0)
                if cnt > 0:
                    sub_items.append((-cnt, locants[idx]))
            sub_items.sort()
            substituent_locants = tuple(loc for _, loc in sub_items)

            # Fragment priority locants: sorted by child fragment priority
            frag_items = []
            for idx in path:
                prio = fragment_priority.get(idx)
                if prio is not None:
                    frag_items.append((_neg_frag_priority(prio), locants[idx]))
            frag_items.sort()
            fragment_locants = tuple(loc for _, loc in frag_items)

            # Double/triple bond locants: sorted starting locants
            bond_locants = tuple(sorted(
                min(locants[a], locants[b])
                for a, b in self.multi_bond_pairs
                if a in locants and b in locants
            ))

            # IUPAC rule: for unsaturated chains, the principal characteristic
            # group (double/triple bond) gets lowest locants first, then substituents
            if self.multi_bond_pairs:
                # Unsaturated chain: bond locants > substituent locants > fragment priority
                return (bond_locants, substituent_locants, fragment_locants)
            else:
                # Saturated chain: substituent locants > fragment priority
                return (substituent_locants, fragment_locants)

        forward_path = self.longest_path
        reverse_path = list(reversed(self.longest_path))

        if direction_score(reverse_path) < direction_score(forward_path):
            return reverse_path
        else:
            return forward_path

    def compute_internal_bonds(self, atom_locants: Dict[int, int]) -> List[Tuple[int, int, str, Optional[str]]]:
        """Given assigned locants dict, return sorted list of (locant1, locant2, bond_type, stereo)."""
        internal_bonds: List[Tuple[int, int, str, Optional[str]]] = []
        processed_bonds: set = set()

        for atom in self.carbon_atoms:
            atom_idx = atom.GetIdx()
            for neighbor in atom.GetNeighbors():
                n_idx = neighbor.GetIdx()
                if n_idx in self.carbon_indices:
                    bond = self.mol.GetBondBetweenAtoms(atom_idx, n_idx)
                    if bond:
                        bond_key = tuple(sorted([atom_idx, n_idx]))
                        if bond_key not in processed_bonds:
                            processed_bonds.add(bond_key)
                            bond_type = bond.GetBondType()
                            if bond_type == Chem.BondType.DOUBLE:
                                locant1 = atom_locants.get(atom_idx)
                                locant2 = atom_locants.get(n_idx)
                                if locant1 and locant2:
                                    lo, hi = min(locant1, locant2), max(locant1, locant2)
                                    stereo = None
                                    bs = bond.GetStereo()
                                    if bs in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
                                        stereo = 'E'
                                    elif bs in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
                                        stereo = 'Z'
                                    internal_bonds.append((lo, hi, 'double', stereo))
                            elif bond_type == Chem.BondType.TRIPLE:
                                locant1 = atom_locants.get(atom_idx)
                                locant2 = atom_locants.get(n_idx)
                                if locant1 and locant2:
                                    lo, hi = min(locant1, locant2), max(locant1, locant2)
                                    internal_bonds.append((lo, hi, 'triple', None))

        internal_bonds.sort(key=lambda x: (x[0], x[1]))
        return internal_bonds


class FragmentNode:
    def __init__(self, name: str, smiles: str, _mol=None,
                 preserve_stereo: bool = False):
        self.name = name
        self.smiles = smiles
        self.preserve_stereo = preserve_stereo
        self.mol = _mol if _mol is not None else prepare_mol(
            smiles, preserve_stereo=preserve_stereo
        )
        # local_atom_idx -> original_mol_atom_idx, populated from atom-map
        # nums embedded by the fragmenter in stereo mode. After extraction
        # we clear the map nums so display/canonical SMILES isn't polluted.
        self._local_to_orig: Dict[int, int] = {}
        if preserve_stereo and self.mol is not None:
            for atom in self.mol.GetAtoms():
                map_num = atom.GetAtomMapNum()
                if map_num > 0:
                    self._local_to_orig[atom.GetIdx()] = map_num - 1
                    atom.SetAtomMapNum(0)
        # local_atom_idx -> signed formal charge (only non-zero entries).
        # Captured once from the prepared mol so the writer can emit
        # `cationN`/`anionN` tokens for charges not already implied by the
        # fragment template name (e.g. carboxylate/ammonium/pyridinium).
        self._original_charge: Dict[int, int] = {}
        # local_atom_idx -> isotope mass number (only non-zero entries).
        # Captured once for the writer to emit `mass<N>` tokens, or to
        # prefer the `deuterium` / `tritium` short forms when the atom is
        # a hydrogen with mass 2 / 3.
        self._original_isotope: Dict[int, int] = {}
        # local_atom_idx -> # unpaired electrons (only non-zero entries).
        # Lets the writer emit `radical<N>` tokens for nitroxyl, carbene,
        # nitrene, persistent organic radicals etc. — without these the
        # encoder previously fell back to raw `smiles{...}` for any
        # molecule containing a radical atom.
        self._original_radical: Dict[int, int] = {}
        if self.mol is not None:
            for atom in self.mol.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    continue
                fc = atom.GetFormalCharge()
                if fc != 0:
                    self._original_charge[atom.GetIdx()] = fc
                iso = atom.GetIsotope()
                if iso != 0:
                    self._original_isotope[atom.GetIdx()] = iso
                rad = atom.GetNumRadicalElectrons()
                if rad != 0:
                    self._original_radical[atom.GetIdx()] = rad
        self.fragment_type = 'functional_group'   # default, overridden by subclasses

        self._build_connections()

        # Common locant storage
        self._atom_locants: Dict[int, int] = {}
        self._locants_computed = False

        # Defaults the subclasses override; writer.py reads them on every node
        self.has_rings = False
        self.ring_system = None
        self._internal_bonds: List[Tuple[int, int, str, Optional[str]]] = []
    
    def _build_connections(self):
        self._connection_labels = [int(x) for x in re.findall(r'\[(\d+)\*\]', self.smiles)]
        self._connection_info = {}
        
        if self.mol is None:
            return
    
        for atom in self.mol.GetAtoms():
            if atom.GetAtomicNum() == 0:  # Dummy atom (*)
                connection_label = atom.GetIsotope()
                if connection_label == 0:
                    continue
                
                # Find the real atom connected to this dummy
                neighbors = atom.GetNeighbors()
                if neighbors:
                    neighbor = neighbors[0]
                    bond = self.mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx())
                    bond_type = str(bond.GetBondType()) if bond else 'SINGLE'
                    
                    self._connection_info[connection_label] = {
                        'local_atom_idx': neighbor.GetIdx(),
                        'atom_symbol': neighbor.GetSymbol(),
                        'atom_num': neighbor.GetAtomicNum(),
                        'bond_type': bond_type,
                    }
        
        self.n_connections = len(self._connection_labels)
        self.connection_points = list(self._connection_info.values())
    
    def compute_locants(self, primary_atom_idx: Optional[int] = None, is_child: bool = False):
        if self._locants_computed:
            return
        if self.mol is None:
            self._locants_computed = True
            return
        self._compute_locants_impl(primary_atom_idx, is_child)
        self._locants_computed = True

    def _compute_locants_impl(self, primary_atom_idx, is_child: bool = False):
        pass   # subclasses override
    
    def get_locant(self, local_atom_idx: int) -> Optional[int]:
        """Get the locant for a given atom index, or None if not assigned."""
        return self._atom_locants.get(local_atom_idx)
    
    def get_port_locant(self, local_atom_idx: int) -> Tuple[str, Optional[int]]:
        """
        Get element symbol and locant for a port atom.
        
        Returns:
            Tuple of (element_symbol, locant or None)
        """
        # Find the element symbol for this atom
        for conn_info in self._connection_info.values():
            if conn_info['local_atom_idx'] == local_atom_idx:
                symbol = conn_info['atom_symbol']
                locant = self._atom_locants.get(local_atom_idx)
                return (symbol, locant)
        
        # Fallback: get from mol directly
        if self.mol:
            atom = self.mol.GetAtomWithIdx(local_atom_idx)
            if atom:
                symbol = atom.GetSymbol()
                locant = self._atom_locants.get(local_atom_idx)
                return (symbol, locant)
        
        return ('?', None)
    
    def get_connection_info(self, connection_label: int) -> Optional[Dict[str, Any]]:
        return self._connection_info.get(connection_label)
    
    @property
    def is_unknown(self) -> bool:
        return self.name.startswith('unknown')
    
    def __repr__(self):
        ring_str = f", rings={self.ring_system.ring_graph.number_of_nodes()}" if self.has_rings else ""
        return f"FragmentNode(name={self.name}, type={self.fragment_type}, connections={self.n_connections}{ring_str})"


class RingFragmentNode(FragmentNode):
    def __init__(self, name, smiles, _mol=None, preserve_stereo: bool = False):
        super().__init__(name, smiles, _mol=_mol, preserve_stereo=preserve_stereo)
        self.fragment_type = 'ring'
        self.ring_system = RingSystem(self.smiles, parent_node=self,
                                      preserve_stereo=preserve_stereo) \
            if self.mol and self.mol.GetRingInfo().NumRings() > 0 else None
        self.has_rings = self.ring_system is not None
        self._child_fragment_priorities: Dict[int, List[tuple]] = {}

    def _compute_locants_impl(self, primary_atom_idx, is_child: bool = False):
        if not self.ring_system or self.ring_system.ring_graph.number_of_nodes() == 0:
            # Fallback: simple sequential numbering
            real_atoms = [a for a in self.mol.GetAtoms() if a.GetAtomicNum() != 0]
            for locant, atom in enumerate(real_atoms, start=1):
                self._atom_locants[atom.GetIdx()] = locant
            return

        bridgehead_atoms = self.ring_system.bridgehead_atoms
        rs = self.ring_system

        # Determine primary ring based on parent/child role:
        # - Child: ring containing primary_atom_idx (connection to parent)
        # - Parent: highest-priority ring (most bridgeheads, most ports, etc.)
        primary_ring_id = None

        if is_child and primary_atom_idx is not None:
            # Child: find ring containing the atom connected to parent
            for rid in rs.ring_nodes:
                if primary_atom_idx in rs.ring_nodes[rid].atoms:
                    primary_ring_id = rid
                    break
            # Rebuild ring tree from this ring as root
            if primary_ring_id is not None and primary_ring_id != rs.root:
                rs.rebuild_tree_from_root(primary_ring_id)
        else:
            # Parent: use root already selected by _build_tree()
            # (based on fused atom count — most central in fused system)
            primary_ring_id = rs.root

        # Build processing order: use DFS traversal order (shallow branches first)
        # This ensures locants are assigned in the same order as rings are written
        ring_ids = rs.get_traversal_order()

        # Compute bridgehead_rank: bridgeheads connecting to earlier child rings
        # should have lower rank (higher priority for getting smaller locants)
        # IMPORTANT: Rings with equal T1-T6 priority get the same rank, allowing
        # direction scoring to use heteroatom positions as tie-breaker.
        # NOTE: T7 (external fragment priority) is excluded from equality check
        # because it creates circular dependency (T7 depends on N position,
        # N's locant depends on bridgehead rank).
        bridgehead_rank: Dict[int, int] = {}
        if len(ring_ids) > 1:
            primary_ring_node = rs.ring_nodes[ring_ids[0]]
            child_ring_ids = ring_ids[1:]  # In traversal order

            # Build priority key (T1-T6 + T8, excluding T7) for each child ring
            # T7 is excluded to avoid circular dependency (T7 depends on N position)
            # T8 is included as it's based on external child fragments
            ring_priority_key: Dict[int, tuple] = {}
            for child_ring_id in child_ring_ids:
                full_priority = rs.ring_nodes[child_ring_id].get_priority_key()
                # full_priority = (T1, T2, T3, T4, T5, T6, T7, T8)
                # Use T1-T6 + T8 (indices 0-5 and 7)
                ring_priority_key[child_ring_id] = full_priority[:6] + (full_priority[7],)

            # Assign ranks based on traversal order, but rings with same T1-T6
            # priority get the same rank as the first one encountered
            priority_to_first_rank: Dict[tuple, int] = {}
            current_rank = 0

            for child_ring_id in child_ring_ids:
                priority_key = ring_priority_key[child_ring_id]

                if priority_key not in priority_to_first_rank:
                    # First ring with this priority - assign new rank
                    priority_to_first_rank[priority_key] = current_rank
                    rank = current_rank
                    current_rank += 1
                else:
                    # Same priority as previous ring - use same rank
                    rank = priority_to_first_rank[priority_key]

                child_ring_node = rs.ring_nodes[child_ring_id]
                shared_bh = primary_ring_node.atoms & child_ring_node.atoms & bridgehead_atoms
                for bh_atom in shared_bh:
                    if bh_atom not in bridgehead_rank:
                        bridgehead_rank[bh_atom] = rank

        next_locant = 1
        assigned_atoms = set()

        # Build bridgehead_fused_count and bridgehead_total_count from rs.mol ring_info
        # fused_count: rings sharing exactly 2 atoms (excludes bridged)
        # total_count: rings sharing 2+ atoms (includes bridged as tie-breaker)
        bridgehead_fused_count: Dict[int, int] = {}
        bridgehead_total_count: Dict[int, int] = {}

        mol_rings = list(rs.mol.GetRingInfo().AtomRings())
        n_rings = len(mol_rings)

        # For each pair of rings, check shared atoms
        for i in range(n_rings):
            ring_i = set(mol_rings[i])
            for j in range(i + 1, n_rings):
                ring_j = set(mol_rings[j])
                shared = ring_i & ring_j

                if len(shared) >= 2:
                    # Both fused (2 atoms) and bridged (3+ atoms) count for total
                    for atom_idx in shared:
                        bridgehead_total_count[atom_idx] = bridgehead_total_count.get(atom_idx, 0) + 1

                    # Only exactly 2 atoms shared counts as fused (excludes bridged)
                    if len(shared) == 2:
                        for atom_idx in shared:
                            bridgehead_fused_count[atom_idx] = bridgehead_fused_count.get(atom_idx, 0) + 1

        # Filter: only keep counts for atoms that are fused bridgeheads in the ring tree.
        # Atoms connected via spiro/bridged only should not get inflated fused counts.
        fused_bh_in_tree: Set[int] = set()
        for p_id, c_id in rs.ring_tree.edges():
            edge_data = rs.ring_tree.get_edge_data(p_id, c_id)
            if edge_data.get('connection_type') == 'fused':
                fused_bh_in_tree.update(edge_data.get('shared_atoms', set()))

        for atom_idx in list(bridgehead_fused_count.keys()):
            if atom_idx not in fused_bh_in_tree:
                bridgehead_fused_count[atom_idx] = 0
        for atom_idx in list(bridgehead_total_count.keys()):
            if atom_idx not in fused_bh_in_tree:
                bridgehead_total_count[atom_idx] = 0

        # Step 1: Process primary ring first to establish bridgehead locants
        primary_ring_id = ring_ids[0]
        primary_ring_node = rs.ring_nodes[primary_ring_id]
        ordered_atoms = primary_ring_node.get_ordered_atoms(
            bridgehead_atoms,
            parent_atom_idx=primary_atom_idx if is_child else None,
            child_priorities=self._child_fragment_priorities,
            bridgehead_rank=bridgehead_rank,
            bridgehead_fused_count=bridgehead_fused_count,
            bridgehead_total_count=bridgehead_total_count
        )
        for atom_idx in ordered_atoms:
            if atom_idx not in assigned_atoms:
                self._atom_locants[atom_idx] = next_locant
                next_locant += 1
                assigned_atoms.add(atom_idx)

        # Step 2: Sort remaining rings by their bridgehead locants (tie-break for identical rings)
        # When DFS can't distinguish rings (same depth, same priority), use bridgehead locants
        remaining_ring_ids = ring_ids[1:]

        def get_ring_bridgehead_locants(rid: int) -> tuple:
            """Get sorted bridgehead locants for a ring (for sorting)."""
            ring = rs.ring_nodes[rid]
            shared_bh = ring.atoms & bridgehead_atoms
            bh_locants = [self._atom_locants[idx] for idx in shared_bh if idx in self._atom_locants]
            return tuple(sorted(bh_locants)) if bh_locants else (999,)

        # Sort by traversal position first so numbering follows the written
        # ring sequence. Bridgehead locants are only a tie-breaker.
        traversal_position = {rid: i for i, rid in enumerate(remaining_ring_ids)}

        remaining_ring_ids_sorted = sorted(
            remaining_ring_ids,
            key=lambda rid: (
                traversal_position[rid],
                get_ring_bridgehead_locants(rid),
            )
        )

        # Store the writing order in RingSystem for consistent output
        rs._locant_writing_order = [primary_ring_id] + remaining_ring_ids_sorted

        # Step 3: Process secondary rings in sorted order
        for ring_id in remaining_ring_ids_sorted:
            ring_node = rs.ring_nodes[ring_id]
            ordered_atoms = ring_node.get_display_ordered_atoms(
                self._atom_locants, bridgehead_atoms, is_root=False
            )

            shared_bridgeheads = ring_node.atoms & bridgehead_atoms
            if len(shared_bridgeheads) >= 3:
                ordered_atoms = ring_node.get_bridged_ordered_atoms(
                    self._atom_locants,
                    bridgehead_atoms,
                    emitted_bridgeheads=assigned_atoms & bridgehead_atoms,
                    is_root=False,
                )

            for atom_idx in ordered_atoms:
                if atom_idx not in assigned_atoms:
                    self._atom_locants[atom_idx] = next_locant
                    next_locant += 1
                    assigned_atoms.add(atom_idx)

        # Step 4: Detect and index bridges (atoms not in fused tree)
        # This handles bridged ring systems where some atoms are not in the fused tree
        rs.detect_bridges(self._atom_locants)

        # Step 5: Detect and index spiro rings (after bridges)
        rs.detect_spiros(self._atom_locants)

        # Step 6: Catch-all — assign locants to any ring atoms still unindexed.
        # These are atoms in "extra" rings outside the spanning tree that
        # also weren't covered by bridges/spiros (e.g. the benzene side of a
        # quinazolinone bicycle attached to the main system only via bridge
        # path atoms). Without explicit locants here, the writer emits bare
        # element tokens for those atoms and the decoder treats each as a
        # fresh atom, silently producing a disconnected fragment.
        # We walk each remaining ring in adjacency order from any already-
        # indexed atom so the assignment is structurally sensible.
        all_ring_atoms: Set[int] = set()
        for ring_node in rs.ring_nodes.values():
            all_ring_atoms |= ring_node.atoms
        remaining = all_ring_atoms - set(self._atom_locants.keys())
        # next_locant has been incremented through Steps 1-3; recover the
        # current high-water mark from the actual assignments because
        # detect_bridges / detect_spiros may have assigned higher locants.
        next_locant = max(self._atom_locants.values(), default=0) + 1
        # Iterate rings deterministically (by ring_id) and do a simple BFS
        # within each ring starting from an indexed atom when one is
        # available, falling back to ring_atoms order otherwise.
        for ring_id in sorted(rs.ring_nodes.keys()):
            ring_node = rs.ring_nodes[ring_id]
            unindexed_in_ring = ring_node.atoms & remaining
            if not unindexed_in_ring:
                continue
            indexed_in_ring = ring_node.atoms - remaining
            if indexed_in_ring:
                # BFS from any indexed atom along the ring, assigning the
                # next available locant to each unindexed atom in order.
                start = min(indexed_in_ring)
                visited = {start}
                queue = deque([start])
                while queue:
                    cur = queue.popleft()
                    for nbr in ring_node.ring_adjacency.get(cur, []):
                        if nbr in visited:
                            continue
                        visited.add(nbr)
                        if nbr in remaining:
                            self._atom_locants[nbr] = next_locant
                            next_locant += 1
                            remaining.discard(nbr)
                        queue.append(nbr)
            else:
                # No indexed anchor — assign in atom_indices order.
                for atom_idx in ring_node.atom_indices:
                    if atom_idx in remaining:
                        self._atom_locants[atom_idx] = next_locant
                        next_locant += 1
                        remaining.discard(atom_idx)

class CarbonChainFragmentNode(FragmentNode):
    def __init__(self, name, smiles, _mol=None, preserve_stereo: bool = False):
        super().__init__(name, smiles, _mol=_mol, preserve_stereo=preserve_stereo)
        self.fragment_type = 'carbon_chain'
        self.chain_node = LinearCarbonChainNode(self.mol, self._connection_info) \
            if self.mol else None
        self._child_fragment_priorities: Dict[int, List[tuple]] = {}

    def _compute_locants_impl(self, primary_atom_idx, is_child: bool = False):
        if self.chain_node is None or not self.chain_node.longest_path:
            return

        path = self.chain_node.longest_path

        # ROOT carbon chains: use 3-tier scoring for direction
        # (substituent count → fragment priority → bond locants)
        if not is_child:
            chosen_path = self.chain_node.get_chosen_path(self._child_fragment_priorities)
        # CHILD carbon chains: orient path so parent connection gets lowest locant
        elif (primary_atom_idx is not None and
                len(path) >= 2 and
                primary_atom_idx in (path[0], path[-1])):
            # Parent at terminal: start from parent connection
            if primary_atom_idx == path[-1]:
                chosen_path = list(reversed(path))
            else:
                chosen_path = list(path)
        elif primary_atom_idx is not None and primary_atom_idx in path:
            # Parent connection is in the middle of the path (not at terminal)
            # 4-tier scoring: choose direction that gives parent lower locant
            forward_path = list(path)
            reverse_path = list(reversed(path))

            # Calculate parent locant for each direction
            forward_locant = forward_path.index(primary_atom_idx) + 1
            reverse_locant = reverse_path.index(primary_atom_idx) + 1

            if forward_locant < reverse_locant:
                chosen_path = forward_path
            elif reverse_locant < forward_locant:
                chosen_path = reverse_path
            else:
                # Same parent locant in both directions: fall back to 3-tier scoring
                chosen_path = self.chain_node.get_chosen_path(self._child_fragment_priorities)
        else:
            # No primary or primary not in path: use 3-tier direction scoring
            chosen_path = self.chain_node.get_chosen_path(self._child_fragment_priorities)

        if not chosen_path:
            return

        # Assign locants along the chosen path
        for locant, atom_idx in enumerate(chosen_path, start=1):
            self._atom_locants[atom_idx] = locant

        # Assign remaining carbons (branches) with subsequent locants
        next_locant = len(chosen_path) + 1
        for atom in self.chain_node.carbon_atoms:
            atom_idx = atom.GetIdx()
            if atom_idx not in self._atom_locants:
                self._atom_locants[atom_idx] = next_locant
                next_locant += 1

        self._internal_bonds = self.chain_node.compute_internal_bonds(self._atom_locants)


class FunctionalGroupFragmentNode(FragmentNode):
    def __init__(self, name, smiles, _mol=None, preserve_stereo: bool = False):
        super().__init__(name, smiles, _mol=_mol, preserve_stereo=preserve_stereo)
        self.fragment_type = 'functional_group'

    # Branched-chain templates whose internal atoms can carry their own
    # isotope / charge / radical / CIP annotations and must therefore
    # round-trip through specific locants. The numbering convention here
    # is duplicated on the decoder side as
    # `decoder.templates._LOCANT_OVERRIDES`:
    #     iso-propyl  (C(C)C)    central → 2, methyls → 1, 3
    #     tert-butyl  (C(C)(C)C) central → 2, methyls → 1, 3, 4
    # The central atom is also the (single) port, so the writer can
    # still emit a bare `via C` for the canonical attachment while a
    # non-port methyl gets a fully-qualified locant like
    # `( at C1 mass11 )` instead of an ambiguous `( at C mass11 )`.
    _BRANCHED_CHAIN_TEMPLATES = ('iso-propyl', 'tert-butyl')

    def _compute_locants_impl(self, primary_atom_idx, is_child: bool = False):
        # Group UNIQUE ports by element symbol (same atom = same port)
        element_ports: Dict[str, Set[int]] = {}
        for conn_info in self._connection_info.values():
            local_idx = conn_info['local_atom_idx']
            symbol = conn_info['atom_symbol']
            if symbol not in element_ports:
                element_ports[symbol] = set()
            element_ports[symbol].add(local_idx)

        # Assign locants only to elements with multiple UNIQUE ports
        for symbol, port_indices in element_ports.items():
            if len(port_indices) > 1:
                # Sort for consistent ordering
                sorted_indices = sorted(port_indices)

                # If primary_atom_idx is in this group, it gets locant 1
                if primary_atom_idx is not None and primary_atom_idx in sorted_indices:
                    self._atom_locants[primary_atom_idx] = 1
                    other_indices = [i for i in sorted_indices if i != primary_atom_idx]
                    for locant, idx in enumerate(other_indices, start=2):
                        self._atom_locants[idx] = locant
                else:
                    for locant, idx in enumerate(sorted_indices, start=1):
                        self._atom_locants[idx] = locant

        # Branched-chain templates: assign a full locant to every real
        # atom — without this, non-port atoms (e.g. a terminal methyl
        # of iso-propyl carrying `[11CH3]`) are emitted as bare `at C
        # mass11`, which the decoder cannot disambiguate from the
        # central C and applies to the wrong atom.
        base_name = strip_suffix(self.name)
        if base_name in self._BRANCHED_CHAIN_TEMPLATES and self.mol is not None:
            # Identify the CENTRAL atom by its bonding pattern: in both
            # iso-propyl (C(C)C) and tert-butyl (C(C)(C)C), the central
            # C is uniquely the one bonded to MULTIPLE other real
            # carbons. The previous "first connection_info entry"
            # heuristic worked only when external substituents went to
            # the central atom alone; if methyls also carry external
            # ports (e.g. deuterated `(CD3)3C-NHR` cuts every C-D bond,
            # giving each methyl C three external ports too), the
            # first entry can land on a methyl and the amino ends up
            # encoded as `at C1` (a methyl) instead of `at C2`
            # (central), corrupting the round-trip.
            real_c_neighbour_count = {}
            for atom in self.mol.GetAtoms():
                if atom.GetAtomicNum() != 6:
                    continue
                n_c = sum(
                    1 for nbr in atom.GetNeighbors()
                    if nbr.GetAtomicNum() == 6
                )
                real_c_neighbour_count[atom.GetIdx()] = n_c
            port_atom_idx = (
                max(real_c_neighbour_count, key=real_c_neighbour_count.get)
                if real_c_neighbour_count else None
            )
            if port_atom_idx is not None:
                methyl_idxs = [
                    a.GetIdx() for a in self.mol.GetAtoms()
                    if a.GetAtomicNum() != 0 and a.GetIdx() != port_atom_idx
                ]
                # Equivalent-methyl canonicalisation: the methyls of
                # iso-propyl / tert-butyl are interchangeable by
                # symmetry, so the choice of locant for a methyl
                # carrying isotope / charge / radical / stereo is
                # arbitrary among {1, 3, 4}. Pick the LOWEST locants
                # for annotated methyls so a single-annotation case
                # produces the readable form
                # `( at C1 mass11 )` instead of an atom-index-driven
                # `( at C4 mass11 )` for inputs where the labelled
                # methyl happened to be written last in the source
                # SMILES (e.g. `COC(C)(C)[11CH3]`). Among methyls of
                # the same annotation status, fall back to atom-index
                # order so the assignment stays deterministic.
                annotated_idxs = (
                    set(self._original_isotope.keys())
                    | set(self._original_charge.keys())
                    | set(self._original_radical.keys())
                )
                annotated = sorted(i for i in methyl_idxs if i in annotated_idxs)
                rest = sorted(i for i in methyl_idxs if i not in annotated_idxs)
                ordered = annotated + rest
                # Central (port) atom → locant 2, then methyls take
                # the remaining locants in priority order (1, 3, 4...).
                self._atom_locants[port_atom_idx] = 2
                next_locant = 1
                for idx in ordered:
                    if next_locant == 2:
                        next_locant += 1
                    self._atom_locants[idx] = next_locant
                    next_locant += 1

        # Same-element multi-annotation fallback: when several atoms of
        # the SAME element each carry an atom-level annotation (charge /
        # isotope / radical) but no locants were assigned above (the
        # template has 0 or 1 ports of that element), give them
        # sequential locants by atom-index order. Without this, the
        # writer emits the bare element symbol multiple times (e.g.
        # `( at N charge-1 ) ( at N charge-1 )` for carbodiimide dianion
        # `[N-]=C=[N-]`), and the LAUGHS parser's per-locant dict drops
        # all but the last clause — silently losing one of the charges.
        if self.mol is not None:
            annotated_idxs = (
                set(self._original_isotope.keys())
                | set(self._original_charge.keys())
                | set(self._original_radical.keys())
                # Atoms the writer has to be able to address even though their
                # own charge is zero — a `phosphate` oxygen is neutral against
                # a template that builds it as [O-], so `charge+0` still needs
                # a locant to hang on.
                | set(template_charged_atoms(self.name, self.mol))
            )
            if annotated_idxs:
                # Which elements have an annotated atom at all.
                annotated_symbols = set()
                for idx in annotated_idxs:
                    try:
                        atom = self.mol.GetAtomWithIdx(idx)
                    except Exception:
                        continue
                    if atom.GetAtomicNum() != 0:
                        annotated_symbols.add(atom.GetSymbol())

                # Number EVERY atom of such an element, not just the annotated
                # ones. One annotated N among two is still ambiguous written
                # bare: `hydrazono via N ( at N charge-1 )` leaves the decoder
                # to guess which nitrogen is charged, and it guesses the other
                # one. Numbering both makes the clause say which.
                # `phosphate` is the exception: its =O is not one of the
                # addressable oxygens (the decoder's port list skips it), so
                # letting it consume a number would shift O2/O3 off by one.
                # There, number only the oxygens the template charges.
                restrict = set(template_charged_atoms(self.name, self.mol))
                by_symbol: Dict[str, List[int]] = {}
                for atom in self.mol.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        continue
                    if atom.GetSymbol() not in annotated_symbols:
                        continue
                    if restrict and atom.GetIdx() not in restrict:
                        continue
                    by_symbol.setdefault(atom.GetSymbol(), []).append(
                        atom.GetIdx())
                for sym, idxs in by_symbol.items():
                    if len(idxs) <= 1:
                        continue
                    if not restrict and any(
                            idx in self._atom_locants for idx in idxs):
                        # Something already numbered this element — leave the
                        # existing scheme alone rather than renumbering it.
                        continue
                    # Under `restrict` we renumber even over an existing
                    # scheme, because the one above numbers PORTS only. A
                    # phosphate diester has two esterified oxygens (ports,
                    # numbered O1/O2) and one hydroxyl (not a port, left
                    # bare), so the fragment ends up saying both `at O1` and
                    # `at O` — the reader cannot tell which oxygen the bare
                    # clause means. Every oxygen the template charges is
                    # addressable, so every one of them gets a number.
                    #
                    # Substituted atoms take the low numbers. Atom index alone
                    # is not invariant — `COP(=O)(O)OC` and `COP(=O)(OC)O` are
                    # the same molecule but put the hydroxyl at a different
                    # index, so its locant moved with the spelling of the
                    # input. Sorting ports first pins it, and reads the way a
                    # locant is expected to: low numbers go to the positions
                    # carrying substituents.
                    order = sorted(idxs, key=lambda i: (
                        not self._takes_substituent(i), i))
                    for locant, idx in enumerate(order, start=1):
                        self._atom_locants[idx] = locant

    def _takes_substituent(self, atom_idx: int) -> bool:
        """Does this fragment atom carry a cut bond to another fragment?

        The fragmenter marks a cut with a dummy neighbour, which is the same
        test `patterns.template_charged_atoms` uses to decide that an oxygen
        is esterified rather than charged.
        """
        if self.mol is None:
            return False
        try:
            atom = self.mol.GetAtomWithIdx(atom_idx)
        except Exception:
            return False
        return any(nbr.GetAtomicNum() == 0 for nbr in atom.GetNeighbors())


def create_fragment_node(name: str, smiles: str,
                         preserve_stereo: bool = False) -> FragmentNode:
    """Factory function that creates the appropriate FragmentNode subclass."""
    frag_type = get_fragment_type(name)
    if frag_type == 'ring':
        return RingFragmentNode(name, smiles, preserve_stereo=preserve_stereo)

    # Non-ring by name, but check mol for actual rings (unknown fragments)
    mol = prepare_mol(smiles, preserve_stereo=preserve_stereo)
    if mol and mol.GetRingInfo().NumRings() > 0:
        return RingFragmentNode(name, smiles, _mol=mol,
                                preserve_stereo=preserve_stereo)

    if frag_type == 'carbon_chain':
        return CarbonChainFragmentNode(name, smiles, _mol=mol,
                                       preserve_stereo=preserve_stereo)

    return FunctionalGroupFragmentNode(name, smiles, _mol=mol,
                                       preserve_stereo=preserve_stereo)


class FragmentSystem:
    def __init__(self, smiles: str, preserve_stereo: bool = False):
        self.smiles = smiles
        self.preserve_stereo = preserve_stereo
        self._raw_fragments, self.atom_map = fragmentation(
            smiles, return_atom_map=True, preserve_stereo=preserve_stereo
        )
        # Original-molecule CIP cache. Populated only in stereo mode; keys are
        # ORIGINAL atom indices (matched against fragment atoms via the
        # atom-map nums embedded in fragment SMILES by the fragmenter).
        self._original_cip: Dict[int, str] = {}            # orig_idx -> 'R'/'S'
        self._original_bond_stereo: Dict[Tuple[int, int], str] = {}  # (orig_a, orig_b) -> 'E'/'Z'
        self._original_mol: Optional[Chem.Mol] = None       # cached for stereo lookups
        # Set when RDKit's CIP labeller cannot process the molecule at all
        # (it raises on heavily fused cages: "Digraph generation failed:
        # more than 100000 nodes found"). We then have no way to obtain the
        # IUPAC descriptors, and no way to prove the geometry is redundant
        # either — so the writer falls back to raw `smiles { ... }` rather
        # than inventing a letter or silently dropping the stereo.
        self._cip_unavailable: bool = False
        if preserve_stereo:
            self._compute_original_stereo(smiles)

        self.fragment_nodes: Dict[str, FragmentNode] = {}
        self.graph = nx.Graph()
        self.tree = nx.DiGraph()
        self.root: Optional[str] = None

        self._build_graph()
        self._normalize_ambiguous_raw_n_nodes()
        self._build_tree()

    @staticmethod
    def _permutation_parity(src: list, dst: list) -> int:
        """Return 0 for even permutation, 1 for odd.

        Both lists must contain the same elements; counts adjacent swaps
        needed to transform `src` into `dst`.
        """
        if len(src) != len(dst):
            return 0
        pos = {v: i for i, v in enumerate(src)}
        arr = list(src)
        swaps = 0
        for target_pos, target_val in enumerate(dst):
            cur_pos = pos[target_val]
            if cur_pos != target_pos:
                arr[cur_pos], arr[target_pos] = arr[target_pos], arr[cur_pos]
                pos[arr[cur_pos]] = cur_pos
                pos[arr[target_pos]] = target_pos
                swaps += 1
        return swaps & 1

    def _compute_original_stereo(self, smiles: str):
        """Parse smiles once with stereo intact and cache per-original-atom
        CIP + per-original-bond E/Z. Independent of fragmentation, so the
        writer can resolve fragment-local atoms back to the original CIP via
        atom-map nums (set by the fragmenter).

        Both families store the IUPAC CIP descriptor as RDKit's modern
        labeller reports it — `R`/`S`/`r`/`s` for atoms, `E`/`Z` for bonds
        (upper-cased; see the bond section below). Nothing is derived from
        canonical ranks or chiral tags any more.

        When a descriptor cannot be obtained — the labeller assigns none to a
        perceived stereocentre, or it fails outright on a huge fused cage —
        `_cip_unavailable` is set and the writer emits raw `smiles { ... }`
        for the whole component rather than inventing a letter.
        """
        text = (smiles or "").strip()
        if not text:
            return
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            return
        try:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        except Exception:
            return
        self._original_mol = mol
        # Use the NEW CIP labeller (useLegacyImplementation=False) so
        # pseudo-asymmetric centres come back as lowercase 'r'/'s' instead
        # of being silently dropped. 
        # Atoms returned as 'Tet_CW'/'Tet_CCW' are graph-only stereocentres
        # with no chemical CIP at all (the quaternary C of 1-substituted
        # adamantane is the canonical example). Those route the molecule to
        # the raw-SMILES fallback — see that branch below.
        try:
            centres = Chem.FindMolChiralCenters(
                mol,
                includeUnassigned=True,
                useLegacyImplementation=False,
            )
        except Exception:
            centres = []
        seen_via_new_cip: set = set()
        for idx, code in centres:
            seen_via_new_cip.add(idx)
            if code in ('R', 'S'):
                # Store the NEW CIP letter directly for every uppercase
                # case — genuine stereocentres AND meso-like / quasi-
                # symmetric centres.
                self._original_cip[idx] = code
                continue
            if code in ('r', 's'):
                # Pseudo-asymmetric centre. Store the CIP letter verbatim,
                # in EVERY topology — simple rings (meso-1,3,5-trimethyl-
                # cyclohexane), spiro centres, ortho-fused bridgeheads and
                # bridged cages alike.
                self._original_cip[idx] = code
                continue
            if code in ('Tet_CW', 'Tet_CCW'):
                # Graph-only chirality: RDKit perceives a stereocentre but
                # CIP assigns NO descriptor (the quaternary bridgehead of a
                # 1-substituted adamantane is the canonical example). The
                # encoder used to invent an uppercase R/S from canonical-rank
                # parity, which claims CIP authority the value does not have.
                # Since we can express neither the descriptor (there is none)
                # nor the parity (no token for it), hand the molecule back as
                # raw SMILES and make no stereo claim.
                self._cip_unavailable = True
                return
        # Same treatment for atoms carrying a chiral tag that the CIP
        # labeller never mentioned at all (rare RDKit corner cases).
        for atom in mol.GetAtoms():
            if atom.GetIdx() in seen_via_new_cip:
                continue
            if atom.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                                       Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                self._cip_unavailable = True
                return

        # Bond E/Z: read the IUPAC descriptor straight off the bond.
        #
        # This used to start from RDKit's raw STEREOE/STEREOZ (which is
        # relative to whichever pair `GetStereoAtoms()` happens to hold) and
        # re-reference it to the highest-CANONICAL-RANK neighbour at each
        # end. Canonical rank is a graph-canonicalisation index, not a CIP
        # priority, so it regularly picked the lower-priority substituent
        # and the emitted letter came out inverted — measured at 10.6% of
        # all E/Z labels on molecules that otherwise round-tripped fine.
        # The scheme was self-consistent (the decoder applied the same rule)
        # but it was not IUPAC.
        try:
            cip_mol = Chem.Mol(mol)
            rdCIPLabeler.AssignCIPLabels(cip_mol)
        except Exception:
            # The CIP labeller has hard structural limits — a C60 fullerene
            # derivative raises "Digraph generation failed: more than 100000
            # nodes found". We then know neither the IUPAC letters nor
            # whether the geometry is redundant, so the only claim-free
            # option is to hand the molecule back as raw SMILES. Emitting a
            # canonical-rank letter would label it `_E`/`_Z` as though it
            # were CIP; dropping the stereo would discard information we
            # cannot show to be meaningless.
            self._cip_unavailable = True
            return
        for bond in cip_mol.GetBonds():
            if not bond.HasProp('_CIPCode'):
                continue
            code = bond.GetProp('_CIPCode').upper()
            if code not in ('E', 'Z'):
                continue
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            self._original_bond_stereo[tuple(sorted((a, b)))] = code

    def _normalize_ambiguous_raw_n_nodes(self):
        """Normalize dangling partial-raw single-atom leaves.

        Unknown fragments like ``[*]N=[*]``, ``[*]=N[*]``, ``[*]=[Se]``, or
        one-atom sulfur centers such as ``[*]S(=[*])[*]``
        are chemically just one real atom whose bond ownership is split across
        graph edges. Leaving the bond marker inside the raw fragment produces
        ambiguous partial raw output such as ``smiles { =N }`` or
        ``smiles { =[Se] }``. We keep the edge bond orders in the fragment
        graph and rewrite only the fragment body:
          - two-port single/double N linkers -> ``[*]N[*]`` raw nitrogen
          - one-port terminal ``[*]=N`` leaf -> named ``imino``
          - three-port sulfur centers with one double and two singles ->
            named ``thioether`` sulfur center
          - three-port neutral carbon centers with one double and two singles ->
            named ``methylidene3`` center
          - other one-port terminal ``[*]=X`` leaves -> ``[*][X]`` raw atom
        """
        for name, node in list(self.fragment_nodes.items()):
            if not node.is_unknown:
                continue

            normalized = self._normalized_raw_n_fragment(node)
            if normalized is None:
                continue

            normalized_name, normalized_smiles = normalized

            normalized_node = create_fragment_node(
                normalized_name, normalized_smiles,
                preserve_stereo=self.preserve_stereo,
            )
            self.fragment_nodes[name] = normalized_node
            self.graph.nodes[name].update(
                name=normalized_name,
                smiles=normalized_smiles,
                n_connections=normalized_node.n_connections,
                connection_points=normalized_node.connection_points,
                node=normalized_node,
            )

    @staticmethod
    def _normalized_raw_n_fragment(node: FragmentNode) -> Optional[Tuple[str, str]]:
        if node.mol is None:
            return None

        real_atoms = [atom for atom in node.mol.GetAtoms() if atom.GetAtomicNum() != 0]
        if len(real_atoms) != 1:
            return None

        atom = real_atoms[0]
        if atom.GetFormalCharge() != 0 or atom.GetNumRadicalElectrons() != 0:
            return None

        # Embed the real atom's original-mol idx as a map num in every
        # synthesized fragment SMILES below. Without it the rebuilt
        # FragmentNode has an empty `_local_to_orig`, and the writer's
        # inter-fragment bond-stereo lookup (`_consume_inter_bond_stereo`)
        # can't translate fragment-local atom indices back to the original
        # mol — so E/Z on the bond this fragment hosts is silently dropped.
        # This previously caused sulfilimine N=S in
        # `S(=O)(=O)/N=S(\C)Ar` to lose its `_E` token because the central
        # sulfur sat on a thioether-normalized fragment whose SMILES
        # carried no map num.
        #
        # When we attach a map num the atom MUST be bracketed, and a
        # bracketed atom in RDKit has H=0 unless an explicit `Hn` is given.
        # Each branch below therefore (a) places `=` on the dummy port
        # that hosts the DOUBLE bond and (b) hard-codes the H count that
        # matches the resulting valence for the atom's normal oxidation
        # state (charge / radical atoms were rejected at the top, so the
        # normal-valence H count is unambiguous per branch).
        orig_idx = None
        if node._local_to_orig:
            orig_idx = node._local_to_orig.get(atom.GetIdx())
        sym = atom.GetSymbol()

        def _atom_token(h_count: int) -> str:
            """Bracketed `[symHn:K]` when we know the orig idx, else the
            bare/legacy single-letter symbol so the rebuilt fragment mol
            relies on RDKit's default valence inference."""
            if orig_idx is not None:
                h_part = f'H{h_count}' if h_count else ''
                return f'[{sym}{h_part}:{orig_idx + 1}]'
            return sym if sym in ('B', 'C', 'N', 'O', 'P', 'S', 'F') else f'[{sym}]'

        def _pick_double_label(labels_list):
            """Return the dummy-port label that hosts the DOUBLE bond
            (falling back to the first label if no DOUBLE is recorded).
            Placing `=` on this port makes the synthesized SMILES match
            the real bond multiplicity around `atom`."""
            for lbl, conn in node._connection_info.items():
                if conn.get('bond_type') == 'DOUBLE':
                    return lbl
            return labels_list[0]

        if node.n_connections == 1:
            conn_info = next(iter(node._connection_info.values()), None)
            if conn_info is None or conn_info.get('bond_type') != 'DOUBLE':
                return None

            labels = list(node._connection_labels)
            if len(labels) != 1:
                return None

            # 1-port DOUBLE: bond uses valence 2. N(III) needs 1 H; other
            # commonly-seen single-atom terminal `=X` cases (=O, =S, =Se)
            # use valence 2 → 0 H.
            h_count = 1 if sym == 'N' else 0
            tok = _atom_token(h_count)

            if sym == 'N':
                return ('imino', f'[{labels[0]}*]={tok}')

            return (node.name, f'[{labels[0]}*]={tok}')

        if node.n_connections == 3 and sym == 'S':
            bond_types = sorted(
                conn_info.get('bond_type')
                for conn_info in node._connection_info.values()
            )
            if bond_types == ['DOUBLE', 'SINGLE', 'SINGLE']:
                labels = sorted(node._connection_labels)
                if len(labels) != 3:
                    return None
                double_label = _pick_double_label(labels)
                singles = [l for l in labels if l != double_label]
                if len(singles) != 2:
                    return None
                # S(IV) sulfilimine: valence 2 + 1 + 1 = 4, no H.
                tok = _atom_token(0)
                return (
                    'thioether',
                    f'[{double_label}*]={tok}([{singles[0]}*])[{singles[1]}*]',
                )

        if node.n_connections == 3 and sym == 'C':
            bond_types = sorted(
                conn_info.get('bond_type')
                for conn_info in node._connection_info.values()
            )
            if bond_types == ['DOUBLE', 'SINGLE', 'SINGLE']:
                labels = sorted(node._connection_labels)
                if len(labels) != 3:
                    return None
                double_label = _pick_double_label(labels)
                singles = [l for l in labels if l != double_label]
                if len(singles) != 2:
                    return None
                # sp2 carbon center: valence 2 + 1 + 1 = 4, no H.
                tok = _atom_token(0)
                return (
                    'methylidene3',
                    f'[{double_label}*]={tok}([{singles[0]}*])[{singles[1]}*]',
                )

        if node.n_connections != 2:
            return None

        if sym != 'N':
            return None

        bond_types = sorted(
            conn_info.get('bond_type')
            for conn_info in node._connection_info.values()
        )
        if bond_types != ['DOUBLE', 'SINGLE']:
            return None

        labels = sorted(node._connection_labels)
        if len(labels) != 2:
            return None

        double_label = _pick_double_label(labels)
        single_label = next((l for l in labels if l != double_label), labels[0])
        # N(III) linker `=N-`: valence 2 + 1 = 3, no H.
        tok = _atom_token(0)
        return (node.name, f'[{double_label}*]={tok}[{single_label}*]')
    
    def _build_graph(self):
        """Build undirected graph of fragment connections."""

        def compare_fragments(frag1: Tuple[str, str], frag2: Tuple[str, str]) -> int:
            """Compare by: connection count > heavy atom count > atomic numbers."""
            smiles1, smiles2 = frag1[1], frag2[1]
            
            conn1, conn2 = get_connection_label_count(smiles1), get_connection_label_count(smiles2)
            if conn1 != conn2:
                return -1 if conn1 > conn2 else 1
            
            heavy1, heavy2 = get_heavy_atom_count(smiles1), get_heavy_atom_count(smiles2)
            if heavy1 != heavy2:
                return -1 if heavy1 > heavy2 else 1
            
            atoms1, atoms2 = get_atomic_numbers_sorted(smiles1), get_atomic_numbers_sorted(smiles2)
            for a1, a2 in zip(atoms1, atoms2):
                if a1 != a2:
                    return -1 if a1 > a2 else 1
            
            if len(atoms1) != len(atoms2):
                return -1 if len(atoms1) > len(atoms2) else 1
            
            return 0
        
        # {connection_label: [(frag_name, connection_info), ...]}
        connection_map: Dict[int, List[Tuple[str, Dict]]] = {}
        
        for name, frag_smiles in self._raw_fragments.items():
            node = create_fragment_node(name=name, smiles=frag_smiles,
                                        preserve_stereo=self.preserve_stereo)
            self.fragment_nodes[name] = node
            self.graph.add_node(
                name,
                smiles=frag_smiles,
                n_connections=node.n_connections,
                connection_points=node.connection_points,
                node=node,
            )
            # Collect connection info
            for connection_label in node._connection_labels:
                conn_info = node.get_connection_info(connection_label)
                if connection_label not in connection_map:
                    connection_map[connection_label] = []
                connection_map[connection_label].append((name, conn_info))
        
        # Build edges from connection_map
        for connection_label, connections in connection_map.items():
            if len(connections) == 2:
                (fg1, conn_info1), (fg2, conn_info2) = connections
                
                # Determine source/target based on fragment priority
                # Higher priority (comes first in compare_fragments) = source
                cmp_result = compare_fragments(
                    (fg1, self.graph.nodes[fg1]['smiles']),
                    (fg2, self.graph.nodes[fg2]['smiles'])
                )
                
                if cmp_result <= 0:
                    # fg1 has higher or equal priority -> fg1 is source
                    source_node, target_node = fg1, fg2
                    source_conn, target_conn = conn_info1, conn_info2
                else:
                    # fg2 has higher priority -> fg2 is source
                    source_node, target_node = fg2, fg1
                    source_conn, target_conn = conn_info2, conn_info1
                
                # Determine bond type/order from connection info
                bond_type = 'SINGLE'
                if source_conn and 'bond_type' in source_conn:
                    bond_type = source_conn['bond_type']
                
                bond_order_map = {'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3, 'AROMATIC': 1.5}
                bond_order = bond_order_map.get(bond_type, 1)
                
                # Edge features
                edge_data = {
                    'connection_label': connection_label,
                    'bond_type': bond_type,
                    'bond_order': bond_order,
                    'source_node': source_node,
                    'target_node': target_node,
                    'source_connection': source_conn,
                    'target_connection': target_conn,
                }
                
                if self.graph.has_edge(source_node, target_node):
                    # Multiple edges between same nodes - store as list
                    existing = self.graph.edges[source_node, target_node]
                    if 'bonds' not in existing:
                        # Convert existing single edge to list format
                        existing['bonds'] = [{
                            'connection_label': existing.get('connection_label'),
                            'bond_type': existing.get('bond_type'),
                            'bond_order': existing.get('bond_order'),
                            'source_connection': existing.get('source_connection'),
                            'target_connection': existing.get('target_connection'),
                        }]
                    existing['bonds'].append({
                        'connection_label': connection_label,
                        'bond_type': bond_type,
                        'bond_order': bond_order,
                        'source_connection': source_conn,
                        'target_connection': target_conn,
                    })
                    existing['connection_labels'] = [b['connection_label'] for b in existing['bonds']]
                else:
                    edge_data['connection_labels'] = [connection_label]
                    self.graph.add_edge(source_node, target_node, **edge_data)
    
    def _build_tree(self):
        """Build priority-based hierarchical tree from graph."""
        if self.graph.number_of_nodes() == 0:
            return

        # Compute unique neighbor type count for each node.
        # Group neighbors by (base_name, port_idx). Within a group:
        #  - if ALL members are terminal (graph degree 1, i.e. leaf), count
        #    the whole group as 1 — this is what keeps trivial substituents
        #    like CF3's three terminal F atoms from inflating T1.
        #  - if ANY member is non-terminal, count each member individually —
        #    each non-terminal neighbor anchors its own subtree, so it
        #    contributes a distinct branch even when it shares a name/port
        #    with its siblings (e.g. cyclohexane with two -O-CH2CH3 ethers
        #    at the same port should see T1=2, not T1=1).
        unique_type_counts = {}
        for node in self.graph.nodes():
            grouped: Dict[Tuple[str, int], List[str]] = {}
            for neighbor in self.graph.neighbors(node):
                base_name = strip_suffix(neighbor)
                edge_data = self.graph.edges[node, neighbor]
                source = edge_data.get('source_node')
                if source == node:
                    port_idx = edge_data.get('source_connection', {}).get('local_atom_idx', -1)
                else:
                    port_idx = edge_data.get('target_connection', {}).get('local_atom_idx', -1)
                grouped.setdefault((base_name, port_idx), []).append(neighbor)

            count = 0
            for members in grouped.values():
                if len(members) == 1:
                    count += 1
                    continue
                all_terminal = all(
                    self.graph.degree(m) == 1 for m in members
                )
                count += 1 if all_terminal else len(members)
            unique_type_counts[node] = count

        # Select root by: T1 unique child type count, T2 heavy atoms,
        # T3 atomic numbers, T4 neighbor tree priority.
        # This prevents trivial atoms (e.g., CF3 carbon) from becoming
        # root due to high absolute port count from identical substituents.
        nodes_with_smiles = [
            (node, self.graph.nodes[node].get('smiles', ''))
            for node in self.graph.nodes()
        ]

        def compare_neighbor_tree_priority(node1: str, node2: str) -> int:
            """
            Compare two nodes by their neighbor tree priority level by level.
            Returns -1 if node1 > node2, 1 if node1 < node2, 0 if equal.

            Compares direct neighbors first, then neighbors' neighbors, etc.
            until a tie-break is found.
            """
            visited1 = {node1}
            visited2 = {node2}
            frontier1 = [node1]
            frontier2 = [node2]

            while frontier1 or frontier2:
                # Get atomic numbers of neighbors at this level
                level_atoms1 = []
                next_frontier1 = []
                for node in frontier1:
                    for neighbor in self.graph.neighbors(node):
                        if neighbor in visited1:
                            continue
                        visited1.add(neighbor)
                        next_frontier1.append(neighbor)
                        neighbor_smiles = self.graph.nodes[neighbor].get('smiles', '')
                        neighbor_atoms = get_atomic_numbers_sorted(neighbor_smiles)
                        first_atom_num = neighbor_atoms[0] if neighbor_atoms else 0
                        level_atoms1.append(first_atom_num)

                level_atoms2 = []
                next_frontier2 = []
                for node in frontier2:
                    for neighbor in self.graph.neighbors(node):
                        if neighbor in visited2:
                            continue
                        visited2.add(neighbor)
                        next_frontier2.append(neighbor)
                        neighbor_smiles = self.graph.nodes[neighbor].get('smiles', '')
                        neighbor_atoms = get_atomic_numbers_sorted(neighbor_smiles)
                        first_atom_num = neighbor_atoms[0] if neighbor_atoms else 0
                        level_atoms2.append(first_atom_num)

                # Sort descending for comparison
                level_atoms1.sort(reverse=True)
                level_atoms2.sort(reverse=True)

                # Compare this level
                for a1, a2 in zip(level_atoms1, level_atoms2):
                    if a1 != a2:
                        return -1 if a1 > a2 else 1

                # If different lengths, longer wins
                if len(level_atoms1) != len(level_atoms2):
                    return -1 if len(level_atoms1) > len(level_atoms2) else 1

                # Move to next level
                frontier1 = next_frontier1
                frontier2 = next_frontier2

            return 0

        def compare_for_root(frag1: Tuple[str, str], frag2: Tuple[str, str]) -> int:
            """Compare by: T1 unique child types > T1.5 graph degree > T2 heavy atoms > T3 atomic numbers > T4 neighbor tree priority."""
            # T1: Unique child type count
            utc1, utc2 = unique_type_counts[frag1[0]], unique_type_counts[frag2[0]]
            if utc1 != utc2:
                return -1 if utc1 > utc2 else 1

            # T1.5: Graph degree (more connections = more central). Picks up
            # the symmetric "fully substituted center" case (e.g. CCl4's
            # central methyl4 versus its terminal chloros) that T1 can't
            # differentiate after terminal-grouping. Placed AFTER T1 so that
            # diverse neighborhoods still beat raw connection count — keeping
            # the original "CF3 carbon shouldn't win on identical terminals"
            # invariant.
            deg1, deg2 = self.graph.degree(frag1[0]), self.graph.degree(frag2[0])
            if deg1 != deg2:
                return -1 if deg1 > deg2 else 1

            # T2: Heavy atom count
            heavy1, heavy2 = get_heavy_atom_count(frag1[1]), get_heavy_atom_count(frag2[1])
            if heavy1 != heavy2:
                return -1 if heavy1 > heavy2 else 1

            # T3: Atomic numbers
            atoms1, atoms2 = get_atomic_numbers_sorted(frag1[1]), get_atomic_numbers_sorted(frag2[1])
            for a1, a2 in zip(atoms1, atoms2):
                if a1 != a2:
                    return -1 if a1 > a2 else 1

            if len(atoms1) != len(atoms2):
                return -1 if len(atoms1) > len(atoms2) else 1

            # T4: Neighbor tree priority (level-by-level comparison of neighbor atomic numbers)
            ntp_cmp = compare_neighbor_tree_priority(frag1[0], frag2[0])
            if ntp_cmp != 0:
                return ntp_cmp

            return 0

        nodes_with_smiles.sort(key=cmp_to_key(compare_for_root))
        self.root = nodes_with_smiles[0][0]
        
        for node in self.graph.nodes():
            self.tree.add_node(node, **self.graph.nodes[node])
        
        visited = {self.root}
        queue = [self.root]
        
        while queue:
            parent = queue.pop(0)
            for neighbor in self.graph.neighbors(parent):
                if neighbor not in visited:
                    visited.add(neighbor)
                    edge_data = dict(self.graph.get_edge_data(parent, neighbor))
                    
                    # Fix source/target based on tree direction (parent -> child)
                    # Graph edge may have source/target based on priority, not tree order
                    orig_source = edge_data.get('source_node')
                    if orig_source != parent:
                        # Need to swap source and target connections
                        source_conn = edge_data.get('target_connection')
                        target_conn = edge_data.get('source_connection')
                        edge_data['source_connection'] = source_conn
                        edge_data['target_connection'] = target_conn
                        edge_data['source_node'] = parent
                        edge_data['target_node'] = neighbor
                    
                    self.tree.add_edge(parent, neighbor, **edge_data)
                    queue.append(neighbor)
        
        # Compute locants for all nodes after tree is built
        self._compute_all_locants()
    
    def _get_subtree_size(self, node_name: str) -> int:
        """Count total number of nodes in subtree rooted at node_name (including itself)."""
        count = 1  # Count self
        for child in self.children(node_name):
            count += self._get_subtree_size(child)
        return count

    def _compute_all_locants(self):
        """Compute locants for all fragment nodes based on tree structure."""
        if self.root is None:
            return

        # Pre-compute child fragment priorities for carbon chain and ring nodes
        # so that locant assignment can use direction scoring based on child priority.
        for node_name in self.get_traversal_order():
            node = self.fragment_nodes[node_name]
            if not isinstance(node, (CarbonChainFragmentNode, RingFragmentNode)):
                continue
            node._child_fragment_priorities = {}
            for child_name in self.children(node_name):
                edge_data = self.tree.edges[node_name, child_name]
                source_conn = edge_data.get('source_connection', {})
                target_conn = edge_data.get('target_connection', {})
                local_idx = source_conn.get('local_atom_idx', -1)
                if local_idx < 0:
                    continue
                # Get atomic number of the directly connected atom in the child
                connected_atom_num = target_conn.get('atom_num', 0)
                # Get bond order (1=single, 2=double, 3=triple)
                bond_order = edge_data.get('bond_order', 1)
                # Get subtree size (number of descendants including child itself)
                subtree_size = self._get_subtree_size(child_name)
                # Priority tuple: (directly_connected_atom_num, bond_order, subtree_size)
                # Higher atomic number = higher priority, higher bond order = higher priority
                priority = (connected_atom_num, bond_order, subtree_size)
                if local_idx not in node._child_fragment_priorities:
                    node._child_fragment_priorities[local_idx] = []
                node._child_fragment_priorities[local_idx].append(priority)

            # Update T8 priorities in ring system now that _child_fragment_priorities is available
            if isinstance(node, RingFragmentNode) and node.ring_system:
                node.ring_system.update_substituent_tree_priorities()

        # Process nodes in BFS order from root
        queue = [self.root]
        while queue:
            node_name = queue.pop(0)
            node = self.fragment_nodes[node_name]

            # Determine if this is a child (non-root) fragment
            is_child = (node_name != self.root)

            # Determine primary atom idx
            if node_name == self.root:
                # Root: primary = atom connected to first child
                children = self.children(node_name)
                if children:
                    first_child = children[0]
                    edge_data = self.tree.edges[node_name, first_child]
                    source_conn = edge_data.get('source_connection')
                    primary_idx = source_conn.get('local_atom_idx') if source_conn else None
                else:
                    primary_idx = None
            else:
                # Non-root: primary = atom connected to parent
                parent_name = self.parent(node_name)
                edge_data = self.tree.edges[parent_name, node_name]
                target_conn = edge_data.get('target_connection')
                primary_idx = target_conn.get('local_atom_idx') if target_conn else None

            node.compute_locants(primary_idx, is_child=is_child)

            # Add children to queue
            for child in self.children(node_name):
                queue.append(child)
    
    def get_node(self, name: str) -> Optional[FragmentNode]:
        return self.fragment_nodes.get(name)
    
    @property
    def n_fragments(self) -> int:
        return self.graph.number_of_nodes()
    
    @property
    def n_connections(self) -> int:
        return self.graph.number_of_edges()
    
    @property
    def nodes(self) -> Dict[str, Dict]:
        return dict(self.tree.nodes(data=True))
    
    @property
    def edges(self) -> List[Tuple]:
        return list(self.tree.edges(data=True))
    
    @property
    def ring_fragments(self) -> Dict[str, FragmentNode]:
        return {
            name: node for name, node in self.fragment_nodes.items()
            if node.has_rings
        }
    
    def children(self, node: str) -> List[str]:
        return list(self.tree.successors(node)) if node in self.tree else []
    
    def parent(self, node: str) -> Optional[str]:
        if node not in self.tree:
            return None
        predecessors = list(self.tree.predecessors(node))
        return predecessors[0] if predecessors else None
    
    def depth(self, node: str) -> int:
        d = 0
        current = node
        while current != self.root and current is not None:
            current = self.parent(current)
            d += 1
        return d
    
    def get_traversal_order(self) -> List[str]:
        if self.root is None:
            return []
        
        order = []
        queue = [self.root]
        while queue:
            current = queue.pop(0)
            order.append(current)
            queue.extend(self.children(current))
        return order
    
    def get_ring_system(self, name: str) -> Optional[RingSystem]:
        frag_node = self.get_node(name)
        return frag_node.ring_system if frag_node else None
    
    def __repr__(self):
        return (
            f"FragmentSystem(root={self.root}, "
            f"fragments={self.n_fragments}, "
            f"connections={self.n_connections})"
        )
