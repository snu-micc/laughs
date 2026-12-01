"""
SMILES Builder
==============
Converts a DecoderFragmentNode tree into a SMILES string.

Core steps:
  1. add each node's atoms to an RDKit RWMol
  2. walk the tree depth-first, bonding each parent to its children
  3. final Mol → canonical SMILES

locant rule (as in templates.py):
  atoms[i] = locant (i+1)
  e.g. benzene: atoms[0]=C → C1, atoms[1]=C → C2, ...
"""

from typing import Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import RWMol, Atom, BondType, rdCIPLabeler

from .tree_builder import (
    DecoderFragmentNode,
    ConnectionInfo,
    build_tree,
)
from .templates import get_template, FragmentTemplate
from ..common import (
    AROMATIC_RING_SYMBOLS,
    ELEMENT_SYMBOLS,
    atomic_number_for_symbol,
    bond_budget_for_atom,
    max_valence_for_atomic_num,
)
from ..common.fragments import (TEMPLATE_CHARGED_FRAGMENTS,
                                strip_suffix)


# ═══════════════════════════════════════════════════════════
#  Bond type mapping
# ═══════════════════════════════════════════════════════════

_BOND_MAP = {
    "SINGLE": BondType.SINGLE,
    "single": BondType.SINGLE,
    "DOUBLE": BondType.DOUBLE,
    "double": BondType.DOUBLE,
    "TRIPLE": BondType.TRIPLE,
    "triple": BondType.TRIPLE,
}

def _is_bare_hydrogen_atom(atom) -> bool:
    """Plain 1H with exactly one bond, no isotope/charge/radical label."""
    return (atom.GetAtomicNum() == 1
            and not atom.GetIsotope()
            and not atom.GetFormalCharge()
            and not atom.GetNumRadicalElectrons()
            and atom.GetDegree() == 1)


# Functional groups that always attach to the parent by a double bond
_DOUBLE_BOND_GROUPS = {
    "oxo", "thioxo", "imino", "imido", "methylidene", "ethenylidene", "selenoxo"
}

_TRIPLE_BOND_GROUPS = {
    "ethynyl", "nitrido",
}

# ═══════════════════════════════════════════════════════════
#  SmilesBuilder
# ═══════════════════════════════════════════════════════════

class SmilesBuilder:
    """DecoderFragmentNode tree → SMILES."""

    def __init__(self, root: DecoderFragmentNode, mode: str = 'stereo'):
        self.root = root
        self.mode = mode
        self.mol = RWMol()
        # node → {locant(1-based): atom_idx in mol}
        self._locant_map: Dict[int, Dict[int, int]] = {}
        # node id → template
        self._templates: Dict[int, FragmentTemplate] = {}
        # node id → list of atom_idx added for that node
        self._node_atoms: Dict[int, List[int]] = {}
        # node id → list of (mol_idx, atom_symbol) tuples for atoms that
        # were adjacent to a `[*]` dummy in the encoder's raw-SMILES
        # fallback. The encoder marks splice points this way; when the
        # LAUGHS `via Cn` would otherwise resolve to a saturated interior
        # atom (encoder-side locant bug for B2-fallback fragments), we
        # prefer one of these splice atoms instead.
        self._splice_atoms: Dict[int, List[Tuple[int, str]]] = {}
        # node id → set of splice mol_idx already consumed by an earlier
        # connection on this node (rare: raw fragments with multiple
        # parent-side LAUGHS connections).
        self._splice_used: Dict[int, set] = {}
        # (node id, element) → previously chosen implicit parent anchor
        self._implicit_parent_anchors: Dict[Tuple[int, str], int] = {}
        # node id → explicit dangling bond annotation on the child-facing side
        self._raw_suffix_bonds: Dict[int, BondType] = {}
        self._desired_cip: Dict[int, str] = {}
        # Bond stereo to apply at the very end of build() — must run AFTER
        # `_correct_chiral_tags` because RDKit's
        # `AssignStereochemistry(..., cleanIt=True)` clears bond stereo info
        # along with atom stereo, undoing anything set earlier.
        self._desired_bond_stereo: Dict[Tuple[int, int], str] = {}
        # id(RingNotation) → ordered list of atom indices for each ring_part,
        # so ring-bond stereo can be resolved positionally even when a ring
        # token is a bare element symbol (no explicit locant).
        self._ring_part_atom_indices: Dict[int, List[int]] = {}

    @staticmethod
    def _stereo_to_bond_stereo(code: str):
        if code == 'E':
            return Chem.rdchem.BondStereo.STEREOE
        if code == 'Z':
            return Chem.rdchem.BondStereo.STEREOZ
        return None

    def _choose_bond_stereo_atoms(self, atom1_idx: int, atom2_idx: int):
        # Use the FULLY RDKit-perceived canonical ranks (matching what the
        # encoder reads from its sanitized input mol). The decoder's
        # builder mol may have unperceived aromaticity / valence state,
        # which yields different canonical ranks and hence a different
        # reference-atom pick. SMILES round-trip ensures both encoder and
        # decoder agree on the same ref atom for any given chemical bond.
        rank = self._canonical_ranks_via_roundtrip()
        if rank is None:
            self.mol.UpdatePropertyCache(strict=False)
            rank = Chem.CanonicalRankAtoms(self.mol)

        def best_neighbor(atom, exclude_idx):
            choices = [nbr.GetIdx() for nbr in atom.GetNeighbors() if nbr.GetIdx() != exclude_idx]
            if not choices:
                return None
            return max(choices, key=lambda idx: (rank[idx], idx))

        atom1 = self.mol.GetAtomWithIdx(atom1_idx)
        atom2 = self.mol.GetAtomWithIdx(atom2_idx)
        left = best_neighbor(atom1, atom2_idx)
        right = best_neighbor(atom2, atom1_idx)
        if left is None or right is None:
            return None
        return left, right

    def _canonical_ranks_via_roundtrip(self):
        """Return canonical ranks indexed by builder-mol atom idx, computed
        on the BARE canonical mol (no map nums, no stereo).

        Encoder and decoder run the SAME logic on the SAME canonical mol,
        so the same chemical atom gets the same rank on both sides. This
        avoids the tie-breaking inconsistency that would otherwise break
        E/Z round-trip on symmetric / pseudo-symmetric molecules where
        `CanonicalRankAtoms` falls back to input atom index — encoder
        and decoder would then pick different equivalent atoms as the
        canonical E/Z reference.

        FAST PATH: when there are NO TIES ANYWHERE in the molecule,
        direct `CanonicalRankAtoms` on a stripped copy is sufficient.
        Cheap and exact for the dominant case (most non-symmetric mols).

        SLOW PATH (fallback for cage / meso / symmetric structures):
        tagged roundtrip + substruct match aligns builder atoms with
        canonical-mol atom indices, giving consistent tie-breaking
        across encoder and decoder. The criterion must stay strict:
        a "ties only at stereo neighbours" check would let global ties
        elsewhere shift the tie-broken rank values asymmetrically
        between encoder mol and decoder builder mol, breaking
        chirality round-trip on cage adamantyl-type inputs.

        Returns None on failure (caller should fall back to direct ranks).
        """
        # Fast path: direct ranks. Cheap, exact for the no-ties case.
        try:
            stripped = Chem.Mol(self.mol)
            for a in stripped.GetAtoms():
                a.SetAtomMapNum(0)
            Chem.RemoveStereochemistry(stripped)
            ranks_notiebreak = list(
                Chem.CanonicalRankAtoms(stripped, breakTies=False)
            )
            if len(set(ranks_notiebreak)) == len(ranks_notiebreak):
                return list(Chem.CanonicalRankAtoms(stripped, breakTies=True))
        except Exception:
            pass
        # Slow path: tagged roundtrip + substruct match. Needed when ties
        # exist at stereo atom neighbours (cage adamantyl, meso polycycles).
        try:
            mol = self.mol
            n = mol.GetNumAtoms()
            # Save current map nums so we can restore them after.
            saved_maps = [mol.GetAtomWithIdx(i).GetAtomMapNum() for i in range(n)]
            try:
                # Step 1: tag every builder atom with its idx → roundtrip
                # → recover builder_idx → tagged_canonical_idx mapping.
                for i in range(n):
                    mol.GetAtomWithIdx(i).SetAtomMapNum(i + 1)
                tagged_smi = Chem.MolToSmiles(mol)
                tagged_mol = Chem.MolFromSmiles(tagged_smi)
                if tagged_mol is None:
                    return None
                builder_to_tagged = {
                    a.GetAtomMapNum() - 1: a.GetIdx()
                    for a in tagged_mol.GetAtoms()
                    if a.GetAtomMapNum() > 0
                }
            finally:
                for i, original in enumerate(saved_maps):
                    mol.GetAtomWithIdx(i).SetAtomMapNum(original)
            # Step 2: produce BARE canonical mol (no map nums, no stereo)
            # — same on encoder and decoder for identical chemistry.
            for a in tagged_mol.GetAtoms():
                a.SetAtomMapNum(0)
            Chem.RemoveStereochemistry(tagged_mol)
            bare_smi = Chem.MolToSmiles(tagged_mol)
            canon_mol = Chem.MolFromSmiles(bare_smi)
            if canon_mol is None:
                return None
            canon_ranks = list(Chem.CanonicalRankAtoms(canon_mol))
            # Step 3: align tagged_mol atoms → canon_mol atoms via
            # substructure match. Both mols represent the same chemistry,
            # so the match returns a deterministic permutation.
            match = canon_mol.GetSubstructMatch(tagged_mol)
            if not match or len(match) != tagged_mol.GetNumAtoms():
                # Fallback: direct CanonicalRankAtoms on tagged_mol.
                return [canon_ranks[builder_to_tagged[i]] if i in builder_to_tagged else 0
                        for i in range(n)]
            return [canon_ranks[match[builder_to_tagged[i]]] if i in builder_to_tagged else 0
                    for i in range(n)]
        except Exception:
            return None

    def _set_atom_stereo(self, atom_idx: int, code: str) -> bool:
        if self.mode == 'non':
            return False
        # Uppercase CIP (R/S) for genuine + meso-like stereocentres;
        # lowercase (r/s) for pseudo-asymmetric CIP centres. The
        # decoder reconstructs the right chiral tag by matching CIP
        # letters via the verifier search loop.
        if code not in ('R', 'S', 'r', 's'):
            return False
        self._desired_cip[atom_idx] = code
        return True

    def _set_atom_charge(self, atom_idx: int, charge) -> bool:
        """Set the formal charge on a builder-mol atom.

        Charges are part of the chemical identity (not a stereo descriptor)
        and apply in every mode.

        Additionally lock the H count on charged Ns by setting
        ``NoImplicit=True``. Two failure modes that motivated this:

        * ``[n+](R)`` (3-degree aromatic cation in a fused ring): a
          downstream `AssignStereochemistry(cleanIt=True)` triggers a
          kekulize-failed sanitize that "fixes" valence by adding 1
          implicit H, producing `[nH+]`.
        * ``[n-]`` (2-degree aromatic anion in a purine-like fused
          ring): the same sanitize path adds 1 implicit H, producing
          the chemically wrong `[nH-]`.

        The H count was already derived from the source SMILES
        bracket (`[n+]` / `[n-]` / `[N+]` → 0 H), so locking
        `NoImplicit=True` here preserves it. Aliphatic `[NH-]` /
        `[NH2-]` cases parsed from brackets already carry
        `NoImplicit=True` and an explicit H count, so this is a no-op
        for them.
        """
        if charge is None:
            return False
        try:
            atom = self.mol.GetAtomWithIdx(atom_idx)
        except Exception:
            return False
        atom.SetFormalCharge(int(charge))
        # Lock H count only on sp2-ish ring Ns whose charge changed.
        # We can't rely on `GetIsAromatic()` here — for many fused /
        # bridged systems aromaticity perception hasn't run yet, so it
        # returns False on Ns that DO end up aromatic (cefuroxime's
        # `c[n+](N-morph)[n-]o` 5-ring). Calling `SanitizeMol` to force
        # the perception breaks other fused systems (porphyrins,
        # indolizines: kekulize fails on the explicit C=C + aromatic
        # bonds, the partial sanitize corrupts the mol, and the round-
        # trip ends up saturated or invalid).
        #
        # Heuristic: a charged ring N is treated as "sp2-like and
        # probably aromatic" when it has at least one DOUBLE bond in
        # its neighbourhood. From there, lock-or-not is decided by the
        # sign of the charge and (for cations) the atom degree:
        #
        #   - anion (charge < 0): ALWAYS lock — the anion N donates
        #     its lone pair into the π system without needing any H
        #     (theophylline `[n-]`, cefuroxime `[n-]`, ...).
        #   - cation (charge > 0) + degree >= 3: lock — the N already
        #     has a substituent (or two), so its sp2 valence is full
        #     without H (pyridinium `[n+](R)`, cefuroxime `[n+]` with
        #     morpholine, ...).
        #   - cation (charge > 0) + degree == 2: DO NOT lock — sp2 N+
        #     with only two ring bonds needs an implicit H to fill its
        #     valence (`[nH+]` in pyridinium/imidazolium/pyrazolium).
        #     Locking here freezes H at 0 and produces a non-aromatic
        #     Kekulé `[N+]` on round-trip.
        #   - sp3 ring N+ / N- with NO double neighbour (piperidinium
        #     `[NH2+]`, spiro `[B-][NH2+]`): NOT locked — RDKit computes
        #     the correct implicit H from cation/anion valence rules.
        has_double_neighbour = any(
            bond.GetBondType() == Chem.BondType.DOUBLE
            for bond in atom.GetBonds()
        )
        if charge != 0 and atom.GetSymbol() == 'N' and atom.IsInRing():
            # Drop the ring-builder's "pyrrole-like" eager H on anion
            # Ns — anion donates its lone pair, no H needed.
            if charge < 0 and atom.GetNumExplicitHs() > 0:
                atom.SetNumExplicitHs(0)
            should_lock = (
                charge < 0
                or (has_double_neighbour and atom.GetDegree() >= 3)
            )
            if should_lock:
                atom.SetNoImplicit(True)
        return True

    def _set_atom_isotope(self, atom_idx: int, mass) -> bool:
        """Set the isotope mass number on a builder-mol atom. Active in
        every mode (isotope is chemical identity, not stereo).
        """
        if mass is None:
            return False
        try:
            atom = self.mol.GetAtomWithIdx(atom_idx)
        except Exception:
            return False
        atom.SetIsotope(int(mass))
        return True

    def _set_atom_radical(self, atom_idx: int, n) -> bool:
        """Set the number of unpaired (radical) electrons on a builder-mol
        atom. Active in every mode (radical state is chemical identity).

        Leaves implicit-H handling to RDKit: a radical consumes one
        valence slot that would otherwise become an implicit H, and
        RDKit's sanitizer accounts for that automatically. Forcing
        NoImplicit would strip the remaining H's (e.g. methyl radical
        ``[CH3]`` would collapse to ``[C]``).
        """
        if n is None:
            return False
        try:
            atom = self.mol.GetAtomWithIdx(atom_idx)
        except Exception:
            return False
        atom.SetNumRadicalElectrons(int(n))
        return True

    def _set_bond_stereo(self, atom1_idx: int, atom2_idx: int, code: str) -> bool:
        if self.mode == 'non':
            return False
        if self._stereo_to_bond_stereo(code) is None:
            return False
        bond = self.mol.GetBondBetweenAtoms(atom1_idx, atom2_idx)
        if bond is None:
            return False
        # Just record the desired stereo. Application is deferred until after
        # `_correct_chiral_tags`, because RDKit's repeated
        # `AssignStereochemistry(cleanIt=True)` calls there clear bond stereo.
        key = (atom1_idx, atom2_idx) if atom1_idx <= atom2_idx else (atom2_idx, atom1_idx)
        self._desired_bond_stereo[key] = code
        return True

    def _bond_cip_code(self, atom1_idx: int, atom2_idx: int) -> Optional[str]:
        """IUPAC CIP letter of a bond in the builder mol's CURRENT state.

        Evaluated on a sanitized copy so the label reflects perceived
        aromaticity/valence; atom indices are preserved by the copy.
        """
        try:
            probe = Chem.Mol(self.mol)
            Chem.SanitizeMol(probe)
            rdCIPLabeler.AssignCIPLabels(probe)
        except Exception:
            return None
        bond = probe.GetBondBetweenAtoms(atom1_idx, atom2_idx)
        if bond is None or not bond.HasProp('_CIPCode'):
            return None
        return bond.GetProp('_CIPCode')

    def _apply_desired_bond_stereo(self):
        """Apply the queued bond E/Z. Called once at the end of build().

        The LAUGHS letter is the IUPAC CIP descriptor, so we cannot map it
        onto STEREOE/STEREOZ directly: those are relative to whichever
        reference pair we hand to `SetStereoAtoms`, not to CIP priorities.
        Instead we anchor on an arbitrary valid reference pair, try both
        geometries, and keep the one the CIP labeller agrees with. Two
        candidates per bond, so this is exact and cheap — no search.
        """
        if not self._desired_bond_stereo:
            return
        Chem.FastFindRings(self.mol)
        ring_info = self.mol.GetRingInfo()
        for (a1, a2), code in self._desired_bond_stereo.items():
            bond = self.mol.GetBondBetweenAtoms(a1, a2)
            if bond is None:
                continue
            # A double bond inside a small ring cannot carry E/Z, and forcing
            # one to DOUBLE below would break sanitization for the whole
            # molecule — which would silently drop every other bond back to
            # the unverified fallback.
            min_ring = ring_info.MinBondRingSize(bond.GetIdx())
            if 0 < min_ring < 8:
                continue
            stereo_atoms = self._choose_bond_stereo_atoms(a1, a2)
            if stereo_atoms is None:
                continue
            left, right = stereo_atoms  # left is neighbor of a1, right of a2
            # RDKit requires SetStereoAtoms(begin_neighbor, end_neighbor)
            # where begin/end is determined by bond.GetBeginAtomIdx()/
            # GetEndAtomIdx(), NOT by the order we passed to
            # GetBondBetweenAtoms. Swap when needed.
            if bond.GetBeginAtomIdx() == a2:
                left, right = right, left
            bond.SetBondType(BondType.DOUBLE)
            bond.SetStereoAtoms(left, right)

            # Case-folded comparison: `rdCIPLabeler` writes lowercase e/z on
            # pseudo-asymmetric double bonds and the encoder upper-cases
            # before emitting. The case is a property of the molecule, not a
            # free choice, so folding loses nothing.
            target = (code or '').upper()
            candidates = (Chem.rdchem.BondStereo.STEREOE,
                          Chem.rdchem.BondStereo.STEREOZ)
            matched = False
            for candidate in candidates:
                bond.SetStereo(candidate)
                actual = self._bond_cip_code(a1, a2)
                if actual is not None and actual.upper() == target:
                    matched = True
                    break
            if not matched:
                # CIP declined to label the bond either way. Fall back to
                # reading the letter against the reference pair we chose.
                legacy = self._stereo_to_bond_stereo(target)
                bond.SetStereo(legacy if legacy is not None else candidates[0])

    def _resolve_standalone_locant(self, nid: int, locant_str: str):
        """Resolve a standalone-clause locant string like ``"C2"``, ``"N"``,
        or ``"Br"`` to the atom_idx in the builder mol for the fragment
        identified by ``nid``.

        - Numbered locants (``"C2"`` / ``"3"``) look up the fragment's
          locant map directly.
        - Bare element symbols (``"Br"``) — typical for single-atom
          template fragments (bromo, iodo, ammonia, …) where the writer
          emits the atom by element instead of a numbered locant — fall
          back to looking up an atom of that element in the fragment. We
          accept the match only when exactly one such atom exists, to
          avoid ambiguity.
        """
        import re
        if not locant_str:
            return None
        # `D` / `T` are how the encoder anchors a deuterium / tritium atom.
        # Lookup below is by element, for which both are hydrogen; which
        # isotope it is comes from the fragment name. Same normalisation as
        # `tree_builder._parse_locant_str` does for at/via locants.
        locant_str = re.sub(r'^[DT](?=\d*$)', 'H', locant_str)
        locants = self._locant_map.get(nid, {})
        m = re.match(r'^([A-Z][a-z]?)(\d+)$', locant_str)
        if m:
            element = m.group(1)
            number = int(m.group(2))
            # Two locant conventions coexist:
            #   (a) all-atom sequential — most templates, including
            #       branched ones like iso-propyl whose
            #       `_LOCANT_OVERRIDES` map locant 1 → first methyl,
            #       locant 2 → central C, locant 3 → second methyl.
            #   (b) per-element ordinal — symmetric templates where the
            #       encoder emits `at N1`/`at N2` to distinguish the two
            #       Ns of carbodiimide dianion `[N-]=C=[N-]` or the two
            #       Ns of urea, etc.
            #   (c) per-element PORT ordinal — functional groups where some
            #       atoms of that element cannot take a bond at all. The
            #       `phosphate` template has four oxygens but only three
            #       substitutable ones, so `O3` means the third oxygen that
            #       could carry something, not the third oxygen written.
            #       `_resolve_atom` already reads child attachments this way;
            #       reading standalone clauses the same way is what keeps
            #       `( at O3 charge+0 )` and `( at O3 methyl1 )` pointing at
            #       the same atom.
            #       Scoped to `phosphate` on purpose: applying it wherever a
            #       template has an unbondable atom of the same element also
            #       changed how secosteroid side chains resolve, costing six
            #       molecules across the stereo suites.
            template = self._templates.get(nid)
            if (template is not None and locants
                    and strip_suffix(template.name) == 'phosphate'):
                ports = self._functional_group_port_atoms(
                    template, locants, element)
                if 1 <= number <= len(ports):
                    return ports[number - 1]

            # Try the raw locant lookup first: if it lands on an atom of
            # the requested element, trust it (case a). If it points to
            # an atom of a different element, fall back to per-element
            # ordinal (case b).
            direct = locants.get(number)
            if direct is not None:
                try:
                    if self.mol.GetAtomWithIdx(direct).GetSymbol() == element:
                        return direct
                except Exception:
                    pass
            ca = self._node_atoms.get(nid, [])
            matches = [
                idx for idx in ca
                if self.mol.GetAtomWithIdx(idx).GetSymbol() == element
            ]
            if 1 <= number <= len(matches):
                return matches[number - 1]
            return direct
        if locant_str.isdigit():
            return locants.get(int(locant_str))
        # Bare element symbol fallback.
        if re.match(r'^[A-Z][a-z]?$', locant_str):
            ca = self._node_atoms.get(nid, [])
            matches = [
                idx for idx in ca
                if self.mol.GetAtomWithIdx(idx).GetSymbol() == locant_str
            ]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                # Multi-match: symmetric templates like carbodiimide
                # (N=C=N) have two equivalent Ns, and the encoder can
                # emit two `at N` clauses (`( at N charge-1 )` for one,
                # `( at N cyano )` for the other) expecting the decoder
                # to distribute them across distinct atoms. By this point
                # the cyano child has already bonded to one N (raising
                # its bond-order sum), so prefer the atom with the
                # MOST free valence remaining — that's the one the
                # encoder intended for the standalone annotation.
                best = self._pick_best_atom(matches, element=locant_str)
                if best is not None:
                    return best
        return None

    def _apply_stereo_annotations(self, node: DecoderFragmentNode):
        if self.mode == 'non':
            return

        nid = id(node)
        locants = self._locant_map.get(nid, {})

        # 1) standalone stereo (from "(at Cn _R)") — atoms on THIS node
        for locant_str, code in getattr(node, 'atom_stereo', {}).items():
            atom_idx = self._resolve_standalone_locant(nid, locant_str)
            if atom_idx is not None:
                self._set_atom_stereo(atom_idx, code)

        # 2) at_stereo — chirality on the PARENT's atom this child attaches at
        if node.at_stereo and node.connection and node.parent is not None:
            parent_nid = id(node.parent)
            parent_locants = self._locant_map.get(parent_nid, {})
            parent_loc = node.connection.parent_locant
            if parent_loc is not None:
                parent_atom_idx = parent_locants.get(parent_loc)
                if parent_atom_idx is not None:
                    self._set_atom_stereo(parent_atom_idx, node.at_stereo)
                else:
                    # parent has only one port → atom_idx is the single one
                    pa = self._node_atoms.get(parent_nid, [])
                    if len(pa) == 1:
                        self._set_atom_stereo(pa[0], node.at_stereo)

        # 2b) via_stereo — chirality on THIS child's via atom (chiral connection
        # atom on the child side, e.g. a chiral C of a pyrrolidinyl ring).
        if node.via_stereo and node.connection:
            c_loc = node.connection.child_locant
            c_idx = locants.get(c_loc) if c_loc is not None else None
            if c_idx is None:
                ca = self._node_atoms.get(nid, [])
                if len(ca) == 1:
                    c_idx = ca[0]
                # `via S _S` on a multi-atom raw-smiles fragment: no locant
                # number, fall back to looking up the atom by element. If
                # there's exactly one atom matching the via_element symbol,
                # use it.
                if c_idx is None and node.connection.child_element:
                    matches = [
                        idx for idx in ca
                        if self.mol.GetAtomWithIdx(idx).GetSymbol()
                        == node.connection.child_element
                    ]
                    if len(matches) == 1:
                        c_idx = matches[0]
            if c_idx is not None:
                self._set_atom_stereo(c_idx, node.via_stereo)

        # 3) inter_bond_stereo / fragment-level stereo on implicit-double-bond
        #    fragments (imine _E etc.) — set E/Z on the connecting bond.
        #    Also handle ROOT fragments where node.stereo alone carries the
        #    fragment's own internal E/Z (e.g. root `imine _E`).
        if (node.inter_bond_stereo or node.stereo):
            ez = node.inter_bond_stereo or node.stereo
            if ez in ('E', 'Z'):
                if node.connection and node.parent is not None:
                    parent_nid = id(node.parent)
                    parent_locants = self._locant_map.get(parent_nid, {})
                    p_loc = node.connection.parent_locant
                    c_loc = node.connection.child_locant
                    p_idx = parent_locants.get(p_loc) if p_loc is not None else None
                    if p_idx is None:
                        pa = self._node_atoms.get(parent_nid, [])
                        if len(pa) == 1:
                            p_idx = pa[0]
                    c_idx = locants.get(c_loc) if c_loc is not None else None
                    if c_idx is None:
                        ca = self._node_atoms.get(nid, [])
                        if ca:
                            c_idx = ca[0]
                else:
                    # Root fragment — no inter-fragment bond. Only internal
                    # double bonds are eligible (handled by the branch below).
                    p_idx = c_idx = None
                # For multi-atom functional-group fragments (imine, imino,
                # azo, hydrazono, ...) the stereo-carrying double bond is
                # INSIDE the fragment. Try to locate it among the fragment's
                # own atoms. For SINGLE-atom variants (imido, oxo, thioxo,
                # nitrido, selenoxo) the double bond is the inter-fragment
                # edge (parent = child), so fall through to the (p_idx,
                # c_idx) path.
                applied = False
                atoms = self._node_atoms.get(nid, [])
                # Ring fragments are excluded: the double bonds among their
                # own atoms are the ring's kekulé alternation, never the
                # carrier of a fragment-level E/Z. Landing the descriptor on
                # one of those forces an aromatic ring bond to DOUBLE, which
                # makes the CIP labeller refuse the whole molecule and takes
                # every other bond's verification down with it. For a ring
                # node the descriptor belongs to the attachment bond below.
                # A fragment attached by a DOUBLE bond is excluded too: there
                # the descriptor is about that bond, and `_add_bond` already
                # applied it. Searching the fragment's own atoms as well
                # mislabels an unrelated internal bond and leaves the real one
                # labelled twice, so a single `_E` shows up as two. The shape
                # reached the decoder for the first time when chains started
                # being named by content — a polyprenyl chain too long for one
                # name gets cut AT a double bond, giving
                # `( at C10 double _E hexenyl via C1 ( at C4 - C5 double ) )`.
                # A single-bonded child keeps the old reading, where the
                # descriptor does belong inside (`ethenyl _E`, `imine _E`).
                attached_by_double = (
                    node.connection is not None
                    and str(getattr(node.connection, 'bond_type', '')).upper()
                    .endswith('DOUBLE'))
                if (len(atoms) >= 2 and not node.ring_parts
                        and not attached_by_double):
                    for i in range(len(atoms)):
                        for j in range(i + 1, len(atoms)):
                            b = self.mol.GetBondBetweenAtoms(atoms[i], atoms[j])
                            if b is not None and b.GetBondType() == BondType.DOUBLE:
                                self._set_bond_stereo(atoms[i], atoms[j], ez)
                                applied = True
                                break
                        if applied:
                            break
                if not applied and p_idx is not None and c_idx is not None:
                    self._set_bond_stereo(p_idx, c_idx, ez)

        # 4) internal_bonds[i].stereo — E/Z on a chain's internal double bond
        for ib in getattr(node, 'internal_bonds', []):
            if not getattr(ib, 'stereo', None):
                continue
            a1 = locants.get(ib.locant1)
            a2 = locants.get(ib.locant2)
            if a1 is not None and a2 is not None:
                self._set_bond_stereo(a1, a2, ib.stereo)

        # 5) ring atom / ring bond stereo from ring_parts (ring { C1 _R C2 ... })
        for rp in getattr(node, 'ring_parts', []):
            # Per-ring-part positional atom-idx cache (filled by
            # _add_ring_from_notation / _add_extra_ring_parts). Falls back
            # to locant lookup when the cache is missing (e.g. fragments
            # built from a known template via _add_template_atoms).
            rp_idx_list = self._ring_part_atom_indices.get(id(rp), [])

            # ring atoms with stereo
            for i, ra in enumerate(rp.atoms):
                code = getattr(ra, 'stereo', None)
                if not code:
                    continue
                atom_idx = None
                if ra.locant is not None:
                    atom_idx = locants.get(ra.locant)
                if atom_idx is None and i < len(rp_idx_list):
                    atom_idx = rp_idx_list[i]
                if atom_idx is not None:
                    self._set_atom_stereo(atom_idx, code)

            # ring bonds with stereo (parallel to rp.bonds). Entry `i`
            # is the bond between atoms[i] and atoms[i+1]; the final
            # entry `i == len(atoms) - 1` is the RING-CLOSING bond
            # connecting atoms[last] back to atoms[0]. The closing
            # bond's stereo (e.g. ring-final `double _E` in macrocycle
            # LAUGHS like the C20 isoprenoid case) was previously
            # silently dropped — fold its endpoints in here too.
            bond_stereo_list = getattr(rp, 'bond_stereo', None) or []
            n_atoms = len(rp.atoms)
            for i, ez in enumerate(bond_stereo_list):
                if not ez:
                    continue
                j = (i + 1) % n_atoms  # wrap to close the ring
                # Resolve atom indices for positions i and j: prefer the
                # positional cache (covers bare-symbol tokens with no
                # explicit locant); fall back to locant lookup.
                a1 = a2 = None
                if i < len(rp_idx_list):
                    a1 = rp_idx_list[i]
                if j < len(rp_idx_list):
                    a2 = rp_idx_list[j]
                if a1 is None:
                    la = rp.atoms[i].locant
                    if la is not None:
                        a1 = locants.get(la)
                if a2 is None:
                    lb = rp.atoms[j].locant
                    if lb is not None:
                        a2 = locants.get(lb)
                if a1 is not None and a2 is not None:
                    self._set_bond_stereo(a1, a2, ez)

        for child in node.children:
            self._apply_stereo_annotations(child)

    def _apply_charge_annotations(self, node: DecoderFragmentNode):
        """Apply charge annotations onto formal charges.

        Mirrors `_apply_stereo_annotations` for the charge family:
          1. node.atom_charge         → per-atom on THIS node's locants
          2. node.at_charge           → parent atom this child attaches at
          3. node.via_charge          → child's own via atom
          4. node.charge              → fragment-level (central atom)
          5. RingAtom.charge entries  → ring atom formal charges
        """
        nid = id(node)
        locants = self._locant_map.get(nid, {})

        # 1) standalone charges from "(at Cn charge+1)" — atoms on THIS node
        for locant_str, val in getattr(node, 'atom_charge', {}).items():
            atom_idx = self._resolve_standalone_locant(nid, locant_str)
            if atom_idx is not None:
                self._set_atom_charge(atom_idx, val)

        # 2) at_charge — parent atom this child attaches at
        if node.at_charge is not None and node.connection and node.parent is not None:
            parent_nid = id(node.parent)
            parent_locants = self._locant_map.get(parent_nid, {})
            parent_loc = node.connection.parent_locant
            parent_elem = node.connection.parent_element
            applied = False
            if parent_loc is not None:
                parent_atom_idx = parent_locants.get(parent_loc)
                if parent_atom_idx is not None:
                    self._set_atom_charge(parent_atom_idx, node.at_charge)
                    applied = True
            if not applied:
                # Locate the parent-side endpoint of the actual bond
                # between this child and its parent. This bypasses
                # element/locant disambiguation, which fails for
                # raw-SMILES parents whose template has multiple atoms
                # of the same element (e.g. `smiles { [*][N]([*])=[NH] }`
                # has two Ns, so plain `at N charge+1` can't be resolved
                # by element alone). Whatever atom the bond actually
                # landed on IS the at-charge target.
                child_atoms = self._node_atoms.get(nid, [])
                parent_atom_set = set(self._node_atoms.get(parent_nid, []))
                bonded_parent_idx = None
                for c_idx in child_atoms:
                    if bonded_parent_idx is not None:
                        break
                    for b in self.mol.GetAtomWithIdx(c_idx).GetBonds():
                        other = b.GetOtherAtomIdx(c_idx)
                        if other in parent_atom_set:
                            bonded_parent_idx = other
                            break
                if bonded_parent_idx is not None:
                    self._set_atom_charge(bonded_parent_idx, node.at_charge)
                    applied = True
            if not applied:
                pa = self._node_atoms.get(parent_nid, [])
                if len(pa) == 1:
                    self._set_atom_charge(pa[0], node.at_charge)
                    applied = True
                if not applied and parent_elem:
                    matches = [
                        idx for idx in pa
                        if self.mol.GetAtomWithIdx(idx).GetSymbol() == parent_elem
                    ]
                    if len(matches) == 1:
                        self._set_atom_charge(matches[0], node.at_charge)

        # 3) via_charge — THIS child's via atom
        if node.via_charge is not None and node.connection:
            c_loc = node.connection.child_locant
            c_idx = locants.get(c_loc) if c_loc is not None else None
            if c_idx is None:
                ca = self._node_atoms.get(nid, [])
                # Locate via-atom from the actual parent-child bond.
                # For raw-SMILES fragments where the template has
                # multiple atoms of the same element (e.g.
                # `smiles { [*][N]([*])=[NH] }` has two Ns), `via N
                # charge+1` cannot be disambiguated by element alone —
                # but the bond placement is unambiguous, so the
                # child-side endpoint of that bond IS the via atom.
                if node.parent is not None:
                    parent_atoms = set(
                        self._node_atoms.get(id(node.parent), [])
                    )
                    for c_atom_idx in ca:
                        if c_idx is not None:
                            break
                        for b in self.mol.GetAtomWithIdx(c_atom_idx).GetBonds():
                            if b.GetOtherAtomIdx(c_atom_idx) in parent_atoms:
                                c_idx = c_atom_idx
                                break
                if c_idx is None and len(ca) == 1:
                    c_idx = ca[0]
                # Element fallback for bare-symbol via tokens (e.g.
                # `via C mass11` on a multi-atom template like imino):
                # if exactly one atom of the via-element exists, use it.
                if c_idx is None and node.connection.child_element:
                    matches = [
                        idx for idx in ca
                        if self.mol.GetAtomWithIdx(idx).GetSymbol()
                        == node.connection.child_element
                    ]
                    if len(matches) == 1:
                        c_idx = matches[0]
            if c_idx is not None:
                self._set_atom_charge(c_idx, node.via_charge)

        # 4) fragment-level charge → first atom (template's central atom)
        if node.charge is not None:
            atoms = self._node_atoms.get(nid, [])
            if atoms:
                self._set_atom_charge(atoms[0], node.charge)

        # 5) ring atom charges
        for rp in getattr(node, 'ring_parts', []):
            rp_idx_list = self._ring_part_atom_indices.get(id(rp), [])
            for i, ra in enumerate(rp.atoms):
                ch = getattr(ra, 'charge', None)
                if ch is None:
                    continue
                atom_idx = None
                if ra.locant is not None:
                    atom_idx = locants.get(ra.locant)
                if atom_idx is None and i < len(rp_idx_list):
                    atom_idx = rp_idx_list[i]
                if atom_idx is not None:
                    self._set_atom_charge(atom_idx, ch)

        for child in node.children:
            self._apply_charge_annotations(child)

    def _apply_isotope_annotations(self, node: DecoderFragmentNode):
        """Apply mass<N> annotations onto atom isotopes. Mirrors
        ``_apply_charge_annotations`` for the isotope family:
          1. node.atom_isotope         → per-atom on THIS node's locants
          2. node.at_isotope           → parent atom this child attaches at
          3. node.via_isotope          → child's own via atom
          4. node.isotope              → fragment-level (central atom)
          5. RingAtom.isotope          → ring atom mass numbers
        """
        nid = id(node)
        locants = self._locant_map.get(nid, {})

        # 1) standalone per-atom isotopes from "(at Cn mass13)"
        for locant_str, val in getattr(node, 'atom_isotope', {}).items():
            atom_idx = self._resolve_standalone_locant(nid, locant_str)
            if atom_idx is not None:
                self._set_atom_isotope(atom_idx, val)

        # 2) at_isotope — parent atom this child attaches at
        if node.at_isotope is not None and node.connection and node.parent is not None:
            parent_nid = id(node.parent)
            parent_locants = self._locant_map.get(parent_nid, {})
            parent_loc = node.connection.parent_locant
            parent_elem = node.connection.parent_element
            applied = False
            if parent_loc is not None:
                parent_atom_idx = parent_locants.get(parent_loc)
                if parent_atom_idx is not None:
                    self._set_atom_isotope(parent_atom_idx, node.at_isotope)
                    applied = True
            if not applied:
                # Locate the parent-side endpoint of the actual bond
                # between this child and its parent — unambiguous even
                # when the parent template has multiple atoms of the
                # same element.
                child_atoms = self._node_atoms.get(nid, [])
                parent_atom_set = set(self._node_atoms.get(parent_nid, []))
                bonded_parent_idx = None
                for c_idx in child_atoms:
                    if bonded_parent_idx is not None:
                        break
                    for b in self.mol.GetAtomWithIdx(c_idx).GetBonds():
                        other = b.GetOtherAtomIdx(c_idx)
                        if other in parent_atom_set:
                            bonded_parent_idx = other
                            break
                if bonded_parent_idx is not None:
                    self._set_atom_isotope(bonded_parent_idx, node.at_isotope)
                    applied = True
            if not applied:
                pa = self._node_atoms.get(parent_nid, [])
                if len(pa) == 1:
                    self._set_atom_isotope(pa[0], node.at_isotope)
                    applied = True
                # Element fallback for bare-symbol `at` tokens on multi-atom
                # parents (e.g. `at C mass11` on imine = C=N — pick the C).
                if not applied and parent_elem:
                    matches = [
                        idx for idx in pa
                        if self.mol.GetAtomWithIdx(idx).GetSymbol() == parent_elem
                    ]
                    if len(matches) == 1:
                        self._set_atom_isotope(matches[0], node.at_isotope)

        # 3) via_isotope — THIS child's via atom
        if node.via_isotope is not None and node.connection:
            c_loc = node.connection.child_locant
            c_idx = locants.get(c_loc) if c_loc is not None else None
            if c_idx is None:
                ca = self._node_atoms.get(nid, [])
                # Locate via-atom from the actual parent-child bond.
                # Element fallback fails when the child has multiple
                # atoms of the same element (e.g. `iso-propyl via C
                # mass11` — three Cs, can't pick by element alone) but
                # the bond placement is unambiguous: the child-side
                # endpoint of that bond IS the via atom.
                if node.parent is not None:
                    parent_atoms = set(
                        self._node_atoms.get(id(node.parent), [])
                    )
                    for c_atom_idx in ca:
                        if c_idx is not None:
                            break
                        for b in self.mol.GetAtomWithIdx(c_atom_idx).GetBonds():
                            if b.GetOtherAtomIdx(c_atom_idx) in parent_atoms:
                                c_idx = c_atom_idx
                                break
                if c_idx is None and len(ca) == 1:
                    c_idx = ca[0]
                # Element fallback for bare-symbol via tokens.
                if c_idx is None and node.connection.child_element:
                    matches = [
                        idx for idx in ca
                        if self.mol.GetAtomWithIdx(idx).GetSymbol()
                        == node.connection.child_element
                    ]
                    if len(matches) == 1:
                        c_idx = matches[0]
            if c_idx is not None:
                self._set_atom_isotope(c_idx, node.via_isotope)

        # 4) fragment-level isotope → first atom (template's central atom)
        if node.isotope is not None:
            atoms = self._node_atoms.get(nid, [])
            if atoms:
                self._set_atom_isotope(atoms[0], node.isotope)

        # 5) ring atom isotopes
        for rp in getattr(node, 'ring_parts', []):
            rp_idx_list = self._ring_part_atom_indices.get(id(rp), [])
            for i, ra in enumerate(rp.atoms):
                m = getattr(ra, 'isotope', None)
                if m is None:
                    continue
                atom_idx = None
                if ra.locant is not None:
                    atom_idx = locants.get(ra.locant)
                if atom_idx is None and i < len(rp_idx_list):
                    atom_idx = rp_idx_list[i]
                if atom_idx is not None:
                    self._set_atom_isotope(atom_idx, m)

        for child in node.children:
            self._apply_isotope_annotations(child)

    def _apply_radical_annotations(self, node: DecoderFragmentNode):
        """Apply radical<N> annotations onto atom unpaired-electron counts.
        Same shape as ``_apply_charge_annotations`` / ``_apply_isotope_annotations``:
          1. node.atom_radical         → per-atom on THIS node's locants
          2. node.at_radical           → parent atom this child attaches at
          3. node.via_radical          → child's own via atom
          4. node.radical              → fragment-level (central atom)
          5. RingAtom.radical          → ring atom radical counts
        """
        nid = id(node)
        locants = self._locant_map.get(nid, {})

        # 1) standalone per-atom radicals from "(at Cn radical1)"
        for locant_str, val in getattr(node, 'atom_radical', {}).items():
            atom_idx = self._resolve_standalone_locant(nid, locant_str)
            if atom_idx is not None:
                self._set_atom_radical(atom_idx, val)

        # 2) at_radical — parent atom this child attaches at
        if node.at_radical is not None and node.connection and node.parent is not None:
            parent_nid = id(node.parent)
            parent_locants = self._locant_map.get(parent_nid, {})
            parent_loc = node.connection.parent_locant
            parent_elem = node.connection.parent_element
            applied = False
            if parent_loc is not None:
                parent_atom_idx = parent_locants.get(parent_loc)
                if parent_atom_idx is not None:
                    self._set_atom_radical(parent_atom_idx, node.at_radical)
                    applied = True
            if not applied:
                # Bond-endpoint fallback: parent-side endpoint of the
                # actual parent-child bond.
                child_atoms = self._node_atoms.get(nid, [])
                parent_atom_set = set(self._node_atoms.get(parent_nid, []))
                bonded_parent_idx = None
                for c_idx in child_atoms:
                    if bonded_parent_idx is not None:
                        break
                    for b in self.mol.GetAtomWithIdx(c_idx).GetBonds():
                        other = b.GetOtherAtomIdx(c_idx)
                        if other in parent_atom_set:
                            bonded_parent_idx = other
                            break
                if bonded_parent_idx is not None:
                    self._set_atom_radical(bonded_parent_idx, node.at_radical)
                    applied = True
            if not applied:
                pa = self._node_atoms.get(parent_nid, [])
                if len(pa) == 1:
                    self._set_atom_radical(pa[0], node.at_radical)
                    applied = True
                if not applied and parent_elem:
                    matches = [
                        idx for idx in pa
                        if self.mol.GetAtomWithIdx(idx).GetSymbol() == parent_elem
                    ]
                    if len(matches) == 1:
                        self._set_atom_radical(matches[0], node.at_radical)

        # 3) via_radical — THIS child's via atom
        if node.via_radical is not None and node.connection:
            c_loc = node.connection.child_locant
            c_idx = locants.get(c_loc) if c_loc is not None else None
            if c_idx is None:
                ca = self._node_atoms.get(nid, [])
                # Bond-endpoint fallback: child-side endpoint of the
                # actual parent-child bond.
                if node.parent is not None:
                    parent_atoms = set(
                        self._node_atoms.get(id(node.parent), [])
                    )
                    for c_atom_idx in ca:
                        if c_idx is not None:
                            break
                        for b in self.mol.GetAtomWithIdx(c_atom_idx).GetBonds():
                            if b.GetOtherAtomIdx(c_atom_idx) in parent_atoms:
                                c_idx = c_atom_idx
                                break
                if c_idx is None and len(ca) == 1:
                    c_idx = ca[0]
                # Fallback to element-symbol lookup for multi-atom raw
                # fragments (e.g. `via S radical1` on `smiles{[S][O]}`).
                if c_idx is None and node.connection.child_element:
                    matches = [
                        idx for idx in ca
                        if self.mol.GetAtomWithIdx(idx).GetSymbol()
                        == node.connection.child_element
                    ]
                    if len(matches) == 1:
                        c_idx = matches[0]
            if c_idx is not None:
                self._set_atom_radical(c_idx, node.via_radical)

        # 4) fragment-level radical → first atom (template's central atom)
        if node.radical is not None:
            atoms = self._node_atoms.get(nid, [])
            if atoms:
                self._set_atom_radical(atoms[0], node.radical)

        # 5) ring atom radicals
        for rp in getattr(node, 'ring_parts', []):
            rp_idx_list = self._ring_part_atom_indices.get(id(rp), [])
            for i, ra in enumerate(rp.atoms):
                r = getattr(ra, 'radical', None)
                if r is None:
                    continue
                atom_idx = None
                if ra.locant is not None:
                    atom_idx = locants.get(ra.locant)
                if atom_idx is None and i < len(rp_idx_list):
                    atom_idx = rp_idx_list[i]
                if atom_idx is not None:
                    self._set_atom_radical(atom_idx, r)

        for child in node.children:
            self._apply_radical_annotations(child)


    def _new_cip_codes(self, mol) -> Dict[int, str]:
        """Run the NEW RDKit CIP labeller and return ``{atom_idx: code}``
        for valid CIP designations only. Codes are 'R'/'S' (true CIP) or
        'r'/'s' (pseudo-asymmetric — meso / symmetric polycycle parity).

        Atoms with no real CIP (returned as 'Tet_CW'/'Tet_CCW' by RDKit)
        are excluded; those are graph-only stereocentres whose chirality
        carries no chemical meaning.
        """
        out: Dict[int, str] = {}
        try:
            centres = Chem.FindMolChiralCenters(
                mol,
                includeUnassigned=True,
                useLegacyImplementation=False,
            )
        except Exception:
            return out
        for idx, code in centres:
            if code in ('R', 'S', 'r', 's'):
                out[idx] = code
        return out

    def _correct_chiral_tags(self):
        """Adjust ChiralTag to match desired CIP codes.

        Three-tier strategy:

        1. **Fast path (default)** — closed-form parity assignment.
           Each desired R/S maps to a unique CW/CCW tag via canonical-
           rank-sorted neighbour parity. Sets all tags in
           O(N) Python + 1 AssignStereochemistry + 1 verify. Skipped
           when any desired is lowercase r/s, because pseudo-asymmetric
           CIP values are coupled across centres and cannot be derived
           atom-by-atom.

        2. **Exhaustive 2^N** (N ≤ 6) — when fast path is skipped or
           its verify fails. Required for cage polycyclics where local
           hill-climb gets stuck on its all-CW seed: r/s labels only
           materialise once neighbouring centres are set, so no single-
           atom flip improves wrong_count until the whole combination
           is reached.

        3. **Hill climb** (N > 6) — seed all-CW, batch-flip atoms whose
           CIP is the literal opposite of desired (resolves peptides in
           one pass), then iterate per-atom flips until convergent.

        After every tier, `_apply_graph_only_stereo_fallback` runs to
        lock down graph-only Tet_CW/Tet_CCW atoms (centres with no CIP
        at all, like the quaternary C of 1-substituted adamantane).
        """
        if not self._desired_cip:
            return

        # Sanitize before stereo correction so atom hybridization is set.
        # Without this, RDKit's `AssignStereochemistry(cleanIt=True)` rejects
        # sp3 nitrogens (hybridization is UNSPECIFIED on the incrementally-
        # built RWMol) and clears their chirality tag — even when we set it
        # to CW/CCW immediately before. After sanitize, the N's hybridization
        # is SP3 and its chirality tag survives the assignment pass.
        try:
            Chem.SanitizeMol(self.mol)
        except Exception:
            pass

        CW = Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW
        CCW = Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW

        def assign():
            Chem.AssignStereochemistry(self.mol, force=True, cleanIt=True)

        def wrong_count(codes=None):
            """CIP-letter exact match for every desired entry.

            Single verifier for all stereo descriptors — uppercase R/S
            (genuine + meso-like) and lowercase r/s (pseudo-asymmetric)
            all encode IUPAC CIP letters, so a single dict lookup
            against ``Chem.FindMolChiralCenters`` is sufficient.
            """
            if codes is None:
                codes = self._new_cip_codes(self.mol)
            return sum(
                1 for idx, desired in self._desired_cip.items()
                if codes.get(idx) != desired
            )

        # Canonical ranks are derived from the STEREO-STRIPPED bare canonical
        # mol, so they don't change across the 2^N combo enumeration below.
        # Caching once here turns ~32 K roundtrip-SMILES recomputations into
        # one — the dominant stereo-decode cost on cage / multi-stereocentre
        # inputs (>700× speedup observed on CHEMBL-derived samples).
        cached_ranks_holder: list = []

        def get_cached_ranks():
            if not cached_ranks_holder:
                cached_ranks_holder.append(self._canonical_ranks_via_roundtrip())
            return cached_ranks_holder[0]

        def wrong_count_roundtrip():
            """CIP after a SMILES roundtrip — what RDKit will actually
            output. The NEW CIP labeller can disagree with the builder-mol
            CIP for complex polycyclic systems (e.g. cage amines): the
            builder reports R while the same molecule re-parsed reports S.
            We need to converge on the configuration whose ROUND-TRIP
            CIP matches `desired`, since the round-trip is what the user
            sees in the output SMILES.
            """
            try:
                # Tag with map nums for correspondence, roundtrip, then
                # strip map nums on the testing copy so CIP is clean.
                for i, idx in enumerate(desired_atoms):
                    self.mol.GetAtomWithIdx(idx).SetAtomMapNum(i + 1)
                try:
                    smi = Chem.MolToSmiles(self.mol)
                finally:
                    for idx in desired_atoms:
                        self.mol.GetAtomWithIdx(idx).SetAtomMapNum(0)
                rp = Chem.MolFromSmiles(smi)
                if rp is None:
                    return wrong_count()
                map_to_rp = {
                    a.GetAtomMapNum() - 1: a.GetIdx()
                    for a in rp.GetAtoms()
                    if a.GetAtomMapNum() > 0
                }
                for a in rp.GetAtoms():
                    a.SetAtomMapNum(0)
                rp_codes = self._new_cip_codes(rp)
                wrong = 0
                for i, idx in enumerate(desired_atoms):
                    rp_idx = map_to_rp.get(i)
                    if rp_idx is None:
                        continue
                    if rp_codes.get(rp_idx) != self._desired_cip[idx]:
                        wrong += 1
                return wrong
            except Exception:
                return wrong_count()

        desired_atoms = list(self._desired_cip)

        # Small N: exhaustive 2^N enumeration. 2^9 = 512 combos is still
        # cheap, and exhaustive matters for molecules with several
        # pseudo-asymmetric centres (r/s): RDKit's new CIP labeller only
        # returns 'r'/'s' once neighbouring centres are set correctly, so
        # the hill-climb path gets stuck on its initial all-CW seed (no
        # single-atom flip reduces `wrong_count` until the right
        # combination is reached). Enumeration sidesteps that
        # chicken-and-egg problem.
        UN = Chem.rdchem.ChiralType.CHI_UNSPECIFIED

        # ── Fast path: direct parity-based assignment ──────────────────
        # For atoms whose desired is uppercase R/S, the required chiral
        # tag is a closed-form function of (desired letter, canonical-
        # rank neighbour parity). Set every tag analytically, run
        # ONE assign + ONE verify; when it works (the dominant case —
        # graph parity already matches the encoder's stored R/S), we
        # replace 2^N exhaustive enumeration (or 24N hill-climb) with
        # O(N) Python + 2 RDKit calls. This is the structural win:
        # FindMolChiralCenters cost — which dominates the previous
        # path and scales poorly with molecule size — drops from
        # tens-to-thousands of calls per molecule to a single one.
        #
        # We skip the fast path when any desired is lowercase r/s
        # because pseudo-asymmetric CIP values are inherently coupled
        # across centres (RDKit assigns them only once the surrounding
        # configuration is determined), so they cannot be derived atom-
        # by-atom from parity alone — those still need the iterative
        # search below. On verify failure we likewise fall through.
        #
        # Attempting it anyway was measured and REJECTED: the verify costs
        # one `_new_cip_codes` call, which on the molecules that actually
        # hurt (symmetric bis-carbamates and the like) is ~0.5 s all by
        # itself, and it never succeeded for lowercase input. Net effect on
        # a 4,000-molecule sample was zero, and the worst-case molecule got
        # ~0.5 s slower.
        has_lowercase = any(
            d in ('r', 's') for d in self._desired_cip.values()
        )
        cached_ranks_for_fast = get_cached_ranks()
        if not has_lowercase and cached_ranks_for_fast is not None:
            for idx, desired in self._desired_cip.items():
                atom = self.mol.GetAtomWithIdx(idx)
                nbr_idxs = [n.GetIdx() for n in atom.GetNeighbors()]
                if len(nbr_idxs) < 3:
                    atom.SetChiralTag(CW)
                    continue
                sorted_nbrs = sorted(
                    nbr_idxs, key=lambda i: (cached_ranks_for_fast[i], i)
                )
                parity = self._permutation_parity(nbr_idxs, sorted_nbrs)
                # Set the tag that makes the canonical-rank graph
                # parity equal to the desired letter. For genuine
                # stereocentres CIP and graph parity coincide, so a
                # single verify confirms the configuration. For meso-
                # like centres they differ and the verify will fail,
                # falling through to exhaustive CIP search.
                canonical_is_cw = (desired == 'R')
                raw_is_cw = canonical_is_cw ^ bool(parity)
                atom.SetChiralTag(CW if raw_is_cw else CCW)
            assign()
            if wrong_count() == 0:
                return

        # Exhaustive enumeration cost is 2^N × (AssignStereochemistry +
        # FindMolChiralCenters). At N=15 that's 32 K heavy CIP calls — a
        # single peptide can take 20+ s. Hill-climb handles peptide-class
        # inputs (all true-CIP centres, no chicken-and-egg) in a few
        # passes through the N atoms; exhaustive only matters for
        # pseudo-asymmetric cage systems where a single-atom flip can't
        # reduce wrong_count until the right combination is reached, and
        # those have small N (the canonical 1-substituted-adamantane case
        # is N=4). Keep exhaustive for N ≤ 6 — 2^6 = 64 combos, fast
        # enough to be cheap and covers the cage cases comfortably.
        if len(desired_atoms) <= 6:
            # Pass 1: find a combo whose builder-mol CIP exactly matches
            # the stored IUPAC letters. Cage / pseudo-asymmetric cases
            # often have multiple combos that all satisfy this — Pass 2
            # below picks the one whose ROUND-TRIPPED CIP also matches.
            best_combo = None
            best_wrong = None
            zero_combos = []
            n_combos = 1 << len(desired_atoms)
            # Cap how many zero-combos we collect for the Pass 2 tiebreaker.
            # When N is large (10+ atoms → 1024+ combos), the typical
            # cage / multi-stereocentre molecule has dozens of equally
            # CIP-satisfying combos. The Pass 2 tiebreaker only needs a
            # handful to pick the round-trip-CIP-correct one; collecting
            # all of them just to throw away the rest is wasteful, and
            # continuing to iterate past the cap lets us short-circuit
            # the worst case (N=15 → 32 K iterations).
            ZERO_COMBO_CAP = 8
            for combo in range(n_combos):
                # Reset to UNSPECIFIED before each combo so AssignStereo's
                # cleanIt behaviour doesn't carry state across iterations.
                # Without this, tags set in a previous combo can bias the
                # outcome of the current one (RDKit's AssignStereochemistry
                # uses existing tags as hints for pseudo-asymmetric centres,
                # which makes the same combo produce different post-assign
                # tags depending on iteration order — and Pass 1's "apply
                # best combo" at the end lands in yet another state).
                for idx in desired_atoms:
                    self.mol.GetAtomWithIdx(idx).SetChiralTag(UN)
                for i, idx in enumerate(desired_atoms):
                    tag = CW if (combo >> i) & 1 else CCW
                    self.mol.GetAtomWithIdx(idx).SetChiralTag(tag)
                assign()
                w = wrong_count(codes=self._new_cip_codes(self.mol))
                if best_wrong is None or w < best_wrong:
                    best_wrong = w
                    best_combo = combo
                if w == 0:
                    zero_combos.append(combo)
                    if len(zero_combos) >= ZERO_COMBO_CAP:
                        break

            # Pass 2: if multiple combos satisfy the builder-mol CIP (which
            # happens for cage-like polycyclic systems where the NEW CIP
            # labeller is ambiguous and reports the same code for the
            # molecule and its enantiomer), pick the one whose ROUND-TRIPPED
            # CIP also matches `desired` — that's the chirality the user
            # actually sees in the output SMILES.
            if best_wrong == 0 and len(zero_combos) > 1:
                for combo in zero_combos:
                    for i, idx in enumerate(desired_atoms):
                        tag = CW if (combo >> i) & 1 else CCW
                        self.mol.GetAtomWithIdx(idx).SetChiralTag(tag)
                    assign()
                    if wrong_count_roundtrip() == 0:
                        best_combo = combo
                        break

            # Apply the best combo found. Reset to UNSPECIFIED first so
            # the final state matches the state evaluated during the loop
            # (which also starts from UNSPECIFIED) — without this, the
            # combo's post-assign tags depend on whatever the loop's last
            # iteration left behind.
            for idx in desired_atoms:
                self.mol.GetAtomWithIdx(idx).SetChiralTag(UN)
            for i, idx in enumerate(desired_atoms):
                tag = CW if (best_combo >> i) & 1 else CCW
                self.mol.GetAtomWithIdx(idx).SetChiralTag(tag)
            assign()
            # Same graph-only-stereocentre fallback as the >6 path: atoms
            # whose CIP labeller returns nothing (Tet_CW/Tet_CCW pseudo-
            # asymmetric / equivalent-substituent centres) cannot be
            # distinguished by `wrong_count`, so the 2^N enumeration's
            # "best combo" picks an arbitrary direction for them. Apply
            # the encoder's CW=R / CCW=S convention to lock them down.
            self._apply_graph_only_stereo_fallback()
            return

        # Larger N: seed all CW, then iterate try-both-directions per atom.
        for idx in desired_atoms:
            self.mol.GetAtomWithIdx(idx).SetChiralTag(CW)
        assign()
        best_wrong = wrong_count()
        if best_wrong == 0:
            return

        # Fast path: batch-flip all atoms whose current CIP is the literal
        # opposite of the desired (R↔S, r↔s). For peptides and most
        # molecules with INDEPENDENT true-CIP centres this resolves the
        # configuration in one pass — turning ~2N FindMolChiralCenters
        # calls into 2 (one pre, one post). When centres are coupled
        # (pseudo-asymmetric chicken-and-egg), batch-flip may not converge
        # — fall through to the iterative hill-climb below.
        OPPOSITE = {'R': 'S', 'S': 'R', 'r': 's', 's': 'r'}
        codes_pre = self._new_cip_codes(self.mol)
        flipped_any = False
        for idx, desired in self._desired_cip.items():
            current = codes_pre.get(idx)
            if current == desired:
                continue
            if OPPOSITE.get(current) != desired:
                continue
            atom = self.mol.GetAtomWithIdx(idx)
            atom.SetChiralTag(
                CCW if atom.GetChiralTag() == CW else CW
            )
            flipped_any = True
        if flipped_any:
            assign()
            w_after_batch = wrong_count()
            if w_after_batch < best_wrong:
                best_wrong = w_after_batch
            if best_wrong == 0:
                return

        for _ in range(12):
            improved_in_pass = False
            for idx in desired_atoms:
                atom = self.mol.GetAtomWithIdx(idx)
                original_tag = atom.GetChiralTag()
                best_local_tag = original_tag
                best_local_wrong = best_wrong
                # Try BOTH CW and CCW (not just the toggle). When the tag
                # has been cleared by AssignStereochemistry, "toggle" can
                # only ever reach one direction, missing valid configs.
                for trial_tag in (CW, CCW):
                    if trial_tag == original_tag:
                        continue
                    atom.SetChiralTag(trial_tag)
                    assign()
                    trial_wrong = wrong_count()
                    if trial_wrong < best_local_wrong:
                        best_local_wrong = trial_wrong
                        best_local_tag = trial_tag
                # Commit the best tag found for this atom.
                atom.SetChiralTag(best_local_tag)
                assign()
                if best_local_wrong < best_wrong:
                    best_wrong = best_local_wrong
                    improved_in_pass = True
                    if best_wrong == 0:
                        return
            if not improved_in_pass:
                break

        # Final fallback for atoms still wrong because RDKit returns no
        # real CIP for them ('Tet_CW'/'Tet_CCW' — graph-only stereocentres
        # like the quaternary C of 1-substituted adamantane). Apply the
        # encoder's CW=R / CCW=S convention directly. This is order-
        # dependent and not always right, but preserves parity for the
        # common atom-order alignment.
        self._apply_graph_only_stereo_fallback()

    def _apply_graph_only_stereo_fallback(self):
        """Lock down chiral tags for atoms with no real CIP code.

        Pseudo-asymmetric / graph-only centres (RDKit returns Tet_CW /
        Tet_CCW for them) cannot be distinguished by the CIP-driven
        enumeration above — both tag directions report the same
        `wrong_count`, so the optimiser's choice is arbitrary. The
        encoder writes these atoms using a parity-corrected R/S based
        on canonical-rank-sorted neighbours (`R ↔ CW in canonical
        order`, `S ↔ CCW in canonical order`). Apply the same convention
        here so atoms whose decoder-side neighbour-index order differs
        from the encoder's still round-trip to the right physical
        chirality.
        """
        CW = Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW
        CCW = Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
        codes = self._new_cip_codes(self.mol)
        ranks = self._canonical_ranks_via_roundtrip()
        for idx, desired in self._desired_cip.items():
            if codes.get(idx) == desired:
                continue
            if desired not in ('R', 'S'):
                continue
            atom = self.mol.GetAtomWithIdx(idx)
            canonical_is_cw = (desired == 'R')
            nbr_idxs = [n.GetIdx() for n in atom.GetNeighbors()]
            if ranks is not None and len(nbr_idxs) >= 3:
                sorted_nbrs = sorted(nbr_idxs, key=lambda i: (ranks[i], i))
                parity = self._permutation_parity(nbr_idxs, sorted_nbrs)
                raw_is_cw = canonical_is_cw ^ bool(parity)
            else:
                raw_is_cw = canonical_is_cw
            atom.SetChiralTag(CW if raw_is_cw else CCW)

    @staticmethod
    def _permutation_parity(src: list, dst: list) -> int:
        """Adjacent-swap parity to transform `src` into `dst`. 0 even, 1 odd."""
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

    def build(self) -> str:
        """Build SMILES from tree."""
        # A lone smiles{} node is returned as is — but only when there are no
        # standalone annotations on the raw atoms. ``smiles { [Cs] }
        # ( at Cs charge+1 )`` must NOT short-circuit, otherwise the
        # charge+1 charge is silently dropped and ``[Cs+]`` round-trips
        # to ``[Cs]``. Same logic for stereo / isotope / radical / charge
        # / fragment-level isotope / fragment-level charge.
        if self.root.raw_smiles and not self.root.children:
            no_root_annotations = (
                not self.root.atom_charge
                and not self.root.atom_stereo
                and not self.root.atom_isotope
                and not self.root.atom_radical
                and self.root.charge is None
                and self.root.isotope is None
                and self.root.radical is None
                and self.root.stereo is None
            )
            if no_root_annotations:
                return self.root.raw_smiles

        self._add_fragment(self.root)
        self._connect_tree(self.root)
        self._apply_internal_bonds(self.root)
        # Isotope first (independent of valence), then radical and charge
        # BEFORE aromaticity perception (`_fix_aromatic_nitrogens_global`)
        # and stereo, because RDKit's valence/aromaticity model depends on
        # both unpaired-electron count and formal charge.
        self._apply_isotope_annotations(self.root)
        self._apply_radical_annotations(self.root)
        self._apply_charge_annotations(self.root)
        self._settle_template_charged_oxygens()
        self._fix_aromatic_nitrogens_global()
        self._apply_stereo_annotations(self.root)
        self._correct_chiral_tags()
        # Round-trip sanity check: regenerate SMILES, re-parse, and if any
        # desired CIP comes out wrong (typical when CIP perception differs
        # between the builder mol and the round-tripped canonical form —
        # e.g. when a neighbor ring aromatizes only after parse), flip the
        # offending chiral tags and retry. Done BEFORE bond stereo apply
        # so the AssignStereochemistry(cleanIt=True) inside this loop can't
        # wipe the bond E/Z info.
        self._verify_and_fix_via_roundtrip()
        # Bond stereo MUST run LAST — both `_correct_chiral_tags` and
        # `_verify_and_fix_via_roundtrip` call
        # `AssignStereochemistry(cleanIt=True)` which clears bond stereo.
        self._apply_desired_bond_stereo()
        return self._to_smiles()

    def _settle_template_charged_oxygens(self) -> None:
        """Settle the oxygens of a fragment whose template builds them charged.

        `phosphate` writes its three oxygens as [O-] and `nitro` writes one,
        because that is what each name means; the encoder then states only the
        exceptions. Two of those it does NOT state, because both are derivable
        here:

        * an oxygen that took a substituent is neutral — a second bond leaves
          no room for the charge, and saying so would put `charge+0` on 55% of
          all phosphate oxygens; and
        * an oxygen the encoder DID mark `charge+0` is a hydroxyl, but the
          template wrote it as a bracket `[O-]`, which carries NoImplicit, so
          clearing the charge alone would leave a bare `[O]` radical.
        """
        for nid, template in self._templates.items():
            if template is None or strip_suffix(
                    template.name) not in TEMPLATE_CHARGED_FRAGMENTS:
                continue
            for atom_idx in self._node_atoms.get(nid, []):
                atom = self.mol.GetAtomWithIdx(atom_idx)
                if atom.GetAtomicNum() != 8:
                    continue
                if atom.GetFormalCharge() == -1 and atom.GetDegree() >= 2:
                    atom.SetFormalCharge(0)
                elif atom.GetFormalCharge() == 0 and atom.GetDegree() == 1:
                    # A `charge+0` oxygen is a hydroxyl. The template wrote it
                    # as a bracket `[O-]`, which carries NoImplicit, so
                    # dropping the charge alone leaves a bare `[O]` radical —
                    # hand the H count back to the sanitizer.
                    atom.SetNoImplicit(False)
                    atom.SetNumExplicitHs(0)

    def _verify_and_fix_via_roundtrip(self):
        """If any desired CIP comes out wrong after a SMILES round-trip
        (typical for polycyclic systems where aromaticity perception flips
        a neighbor's priority), flip the offending chiral tag in the builder
        mol and retry.

        Uses atom map nums to track builder↔round-tripped atom
        correspondence — but we STRIP the map nums in the test SMILES
        before re-parsing, because map nums themselves affect CIP ranking
        and would distort the verification.
        """
        if not self._desired_cip:
            return
        # Save original map nums and tag desired-CIP atoms with 1-based ids.
        original_map_nums = {}
        for idx in self._desired_cip:
            atom = self.mol.GetAtomWithIdx(idx)
            original_map_nums[idx] = atom.GetAtomMapNum()
            atom.SetAtomMapNum(idx + 1)

        try:
            for _ in range(6):
                try:
                    # Generate SMILES WITH map nums to preserve correspondence,
                    # then strip them for the parse that we actually score
                    # against (map nums perturb CIP).
                    mapped_smi = Chem.MolToSmiles(self.mol)
                    test_mapped = Chem.MolFromSmiles(mapped_smi)
                    if test_mapped is None:
                        return
                    # Strip map nums on the clean mol used for CIP scoring.
                    for a in test_mapped.GetAtoms():
                        a.SetAtomMapNum(0)
                    # Use the NEW CIP labeller so lowercase 'r'/'s'
                    # (pseudo-asymmetric meso / symmetric polycycle parity)
                    # are checked alongside true CIP 'R'/'S'.
                    rp_codes = self._new_cip_codes(test_mapped)
                    # Re-derive the correspondence by re-parsing with map
                    # nums (those define which builder atom each is).
                    test_with_map = Chem.MolFromSmiles(mapped_smi)
                    if test_with_map is None:
                        return
                except Exception:
                    return
                builder_to_rp_idx = {}
                for a in test_with_map.GetAtoms():
                    mn = a.GetAtomMapNum()
                    if mn > 0:
                        builder_to_rp_idx[mn - 1] = a.GetIdx()
                flipped = 0
                for builder_idx, desired in self._desired_cip.items():
                    rp_idx = builder_to_rp_idx.get(builder_idx)
                    if rp_idx is None:
                        continue
                    actual = rp_codes.get(rp_idx)
                    # Skip atoms with no CIP at all in the round-tripped
                    # mol — those are purely graph-level pseudo-centres
                    # without chemical meaning, and flipping their tags
                    # would just introduce arbitrary configuration.
                    if actual is None:
                        continue
                    if actual == desired:
                        continue
                    b_atom = self.mol.GetAtomWithIdx(builder_idx)
                    new_tag = (
                        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
                        if b_atom.GetChiralTag() == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW
                        else Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW
                    )
                    b_atom.SetChiralTag(new_tag)
                    flipped += 1
                if flipped == 0:
                    return
                Chem.AssignStereochemistry(self.mol, force=True, cleanIt=True)
        finally:
            for idx, original in original_map_nums.items():
                self.mol.GetAtomWithIdx(idx).SetAtomMapNum(original)

    # ── Fragment → Mol atoms ──────────────────────────────

    def _add_fragment(self, node: DecoderFragmentNode):
        """Add the atoms of a node (and its children) to the mol, depth-first."""
        nid = id(node)

        # raw SMILES
        if node.raw_smiles:
            self._add_raw_smiles(node)
        elif (
            strip_suffix(node.name) == "imino"
            and node.via_locant is None
            and not node.children
        ):
            self._add_terminal_imino(node)
        elif node.ring_parts:
            tpl = get_template(node.name)
            if tpl is not None:
                # Known ring (benzene etc.) → use its template, then add fused/bridged parts
                self._templates[nid] = tpl
                self._add_template_atoms(node, tpl)
                # fused/bridged/spiro ring_parts that follow the template
                if node.ring_parts:
                    self._add_extra_ring_parts(node)
            else:
                # Unknown ring → build its atoms from ring_parts
                self._add_ring_from_notation(node)
        else:
            tpl = get_template(node.name)
            if tpl is None:
                tpl = get_template(node.original_name)
            if tpl is None:
                # Unknown fragment: raise
                raise ValueError(f"Unknown laughs fragment: {node.name}")
            self._templates[nid] = tpl
            self._add_template_atoms(node, tpl)

        # Recurse into the children.
        for child in node.children:
            self._add_fragment(child)

    def _add_terminal_imino(self, node: DecoderFragmentNode):
        """Add a one-port terminal imino leaf.

        ``imino`` without ``via`` is defined as terminal ``=NH``. We model it
        using the same atom properties RDKit assigns to raw ``N`` so it behaves
        like the old ``smiles { =N }`` path, without emitting ambiguous partial
        raw SMILES in the encoder output.
        """
        nid = id(node)
        frag_mol = Chem.MolFromSmiles("N")
        if frag_mol is None:
            idx = self.mol.AddAtom(Atom(7))
            self._node_atoms[nid] = [idx]
            self._locant_map[nid] = {1: idx}
            return

        atom = frag_mol.GetAtomWithIdx(0)
        new_idx = self.mol.AddAtom(Atom(atom.GetAtomicNum()))
        new_atom = self.mol.GetAtomWithIdx(new_idx)
        new_atom.SetFormalCharge(atom.GetFormalCharge())
        new_atom.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
        new_atom.SetNumExplicitHs(atom.GetNumExplicitHs())
        new_atom.SetNoImplicit(atom.GetNoImplicit())
        self._node_atoms[nid] = [new_idx]
        self._locant_map[nid] = {1: new_idx}

    def _add_template_atoms(self, node: DecoderFragmentNode, tpl: FragmentTemplate):
        """Parse the template SMILES, add its atoms to the mol and set up the locant map."""
        nid = id(node)
        frag_mol = Chem.MolFromSmiles(tpl.smiles)
        if frag_mol is None:
            # Template SMILES failed to parse: fall back to a single carbon
            idx = self.mol.AddAtom(Atom(6))
            self._node_atoms[nid] = [idx]
            self._locant_map[nid] = {1: idx}
            return

        # Add atoms
        atom_indices = []
        for atom in frag_mol.GetAtoms():
            new_idx = self.mol.AddAtom(Atom(atom.GetAtomicNum()))
            # Copy formal charge / isotope / radical / explicit H —
            # required for templates that bake those into the SMILES
            # (deuterium = [2H], ammonium = [NH4+], oxyl = [O]•, ...).
            new_atom = self.mol.GetAtomWithIdx(new_idx)
            new_atom.SetFormalCharge(atom.GetFormalCharge())
            if atom.GetIsotope() != 0:
                new_atom.SetIsotope(atom.GetIsotope())
            if atom.GetNumRadicalElectrons() != 0:
                # The template's parsed radical count assumes the atom is
                # disconnected (e.g. [O] alone parses to rad=2). Once we
                # bond it to its parent, the bond consumes 1 valence slot
                # → rad must be reduced accordingly. For the typical
                # single-bond port (1 connection in this template), the
                # radical count becomes max(0, rad_parsed - n_ports).
                n_ports = sum(
                    1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 0
                )
                # n_ports may be 0 if the template wasn't written with
                # dummy atoms; in that case fall back to the parsed rad
                # minus 1 (assume single attachment to parent).
                adjust = n_ports if n_ports > 0 else 1
                new_rad = max(0, atom.GetNumRadicalElectrons() - adjust)
                new_atom.SetNumRadicalElectrons(new_rad)
            # Always copy the template's H-state. Bracketed atoms like
            # ``[Se]`` / ``[Si]`` / ``[O]`` parse with explicit_H=0 BUT
            # NoImplicit=True — the brackets are an explicit "this atom has
            # exactly this many H, do not add more" instruction. The previous
            # ``if explicit_H != 0`` gate missed those cases, so the new
            # atom kept NoImplicit=False and RDKit's later implicit-H
            # computation could pick a non-zero count (e.g. selenoxo's
            # ``=Se`` was being written back as ``=[SeH]``).
            new_atom.SetNumExplicitHs(atom.GetNumExplicitHs())
            new_atom.SetNoImplicit(atom.GetNoImplicit())
            # Lone explicit hydrogens (deuterium / tritium templates) must
            # not collect implicit H neighbors — otherwise bare `deuterium`
            # decodes as the HD diatomic molecule [2HH] instead of just [2H].
            if atom.GetAtomicNum() == 1:
                new_atom.SetNoImplicit(True)
                new_atom.SetNumExplicitHs(0)
            atom_indices.append(new_idx)

        self._node_atoms[nid] = atom_indices

        # Internal bonds (the bond structure of the template SMILES)
        for bond in frag_mol.GetBonds():
            begin = atom_indices[bond.GetBeginAtomIdx()]
            end = atom_indices[bond.GetEndAtomIdx()]
            self.mol.AddBond(begin, end, bond.GetBondType())

        # Locant map: atoms[i] → locant (i+1)
        # min(), since the mol may have fewer atoms than template.atoms
        #
        # Branched alkyl templates (iso-propyl, tert-butyl) use a per-template
        # override because their template SMILES puts the central C at atom 0
        # (so default attachment still resolves correctly) while the encoder
        # numbers locants such that the methyls are C1 / C3 (/ C4) and the
        # central is C2 — see _LOCANT_OVERRIDES in templates.py.
        from .templates import get_locant_override
        override = get_locant_override(node.name) if hasattr(node, 'name') else None
        locants: Dict[int, int] = {}
        if override is not None and len(override) == len(atom_indices):
            for locant_minus_one, atom_pos in enumerate(override):
                if 0 <= atom_pos < len(atom_indices):
                    locants[locant_minus_one + 1] = atom_indices[atom_pos]
        else:
            for i, mol_idx in enumerate(atom_indices):
                locants[i + 1] = mol_idx   # locant 1 = atoms[0]
        self._locant_map[nid] = locants

    def _add_raw_smiles(self, node: DecoderFragmentNode):
        """smiles{...}: parse the raw SMILES and add it to the mol."""
        nid = id(node)
        raw = (node.raw_smiles or "").strip()

        # Bare element symbols inside smiles{...} should be treated as a
        # single atom fragment (e.g. "Se", "P", "N") instead of attempting
        # to parse them as full SMILES and falling back to carbon.
        if raw in ELEMENT_SYMBOLS:
            atomic_num = atomic_number_for_symbol(raw)
            idx = self.mol.AddAtom(Atom(atomic_num))
            self._node_atoms[nid] = [idx]
            self._locant_map[nid] = {1: idx}
            return

        # Always parse with sanitize=False. The raw SMILES emitted by
        # the encoder's B2 / unknown fallback typically contains splice
        # atoms that are intentionally under-valent (e.g. `[C@H]1...`
        # at the splice end of a cage carries explicit H=1 plus only
        # 2 ring bonds; the missing 3rd bond is the parent attachment
        # added later in `build()`). The default sanitization "fixes"
        # such atoms by clearing chirality, dropping the explicit H,
        # and marking a radical — destroying the splice atom's stereo
        # before we get a chance to plug in the parent bond. The final
        # sanitize at the end of `build()` runs in the fully-bonded
        # context and perceives valence correctly.
        try:
            frag_mol = Chem.MolFromSmiles(raw, sanitize=False)
        except Exception:
            frag_mol = None

        if frag_mol is None:
            # Partial SMILES carrying a bond mark, e.g. "N=", "=N", "=[N-]"
            prefix_bond_char = None
            suffix_bond_char = None
            stripped = raw
            if stripped.startswith(('=', '#')):
                prefix_bond_char = stripped[0]
                stripped = stripped[1:]
            if stripped.endswith(('=', '#')):
                suffix_bond_char = stripped[-1]
                stripped = stripped[:-1]

            frag_mol = Chem.MolFromSmiles(stripped) if stripped else None
            if frag_mol is not None:
                # Parsed: add the atoms and remember the bond mark
                atom_indices = []
                for atom in frag_mol.GetAtoms():
                    new_idx = self.mol.AddAtom(Atom(atom.GetAtomicNum()))
                    new_atom = self.mol.GetAtomWithIdx(new_idx)
                    new_atom.SetFormalCharge(atom.GetFormalCharge())
                    new_atom.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
                    new_atom.SetNumExplicitHs(atom.GetNumExplicitHs())
                    new_atom.SetNoImplicit(atom.GetNoImplicit())
                    # Isotope is chemical identity, not stereo — must be
                    # copied so `smiles { [32PH]=[O] }` keeps the [32P]
                    # label after the parent fragment gets children.
                    if atom.GetIsotope() != 0:
                        new_atom.SetIsotope(atom.GetIsotope())
                    atom_indices.append(new_idx)
                self._node_atoms[nid] = atom_indices
                for bond in frag_mol.GetBonds():
                    begin = atom_indices[bond.GetBeginAtomIdx()]
                    end = atom_indices[bond.GetEndAtomIdx()]
                    self.mol.AddBond(begin, end, bond.GetBondType())
                locants = {i + 1: idx for i, idx in enumerate(atom_indices)}
                self._locant_map[nid] = locants
                # Leading bond annotations belong to the parent-facing side
                # (e.g. smiles { =N }), while trailing ones belong to the
                # child-facing side (e.g. smiles { N= }).
                if prefix_bond_char and node.connection:
                    bt = 'DOUBLE' if prefix_bond_char == '=' else 'TRIPLE'
                    node.connection = ConnectionInfo(
                        parent_element=node.connection.parent_element,
                        parent_locant=node.connection.parent_locant,
                        child_element=node.connection.child_element,
                        child_locant=node.connection.child_locant,
                        bond_type=bt,
                    )
                if suffix_bond_char:
                    self._raw_suffix_bonds[nid] = (
                        BondType.DOUBLE if suffix_bond_char == '=' else BondType.TRIPLE
                    )
                return

            # Last-resort fallback
            idx = self.mol.AddAtom(Atom(6))
            self._node_atoms[nid] = [idx]
            self._locant_map[nid] = {1: idx}
            return

        # The encoder strips `[*]` dummies from raw SMILES output. The
        # splice atoms (atoms that gain a bond from outside this
        # fragment, i.e. the parent edge and each child's parent-side
        # attachment) are still under-bonded at this point — e.g. the
        # cage `[N]1[CH2]...[N]2` has both Ns at degree 2, awaiting a
        # 3rd bond from the parent / a child. We intentionally do NOT
        # sanitize here: the final sanitize at the end of `build()`
        # runs after every parent / child edge is in place and will
        # perceive each atom's valence in its real final environment.
        # In the meantime, RDKit's bracket-derived `NoImplicit=True`
        # state is preserved through copy, so atoms like `[Se-]` keep
        # their H=0 instead of acquiring a spurious implicit H once
        # bonds settle.
        #
        # We still record splice atoms here so
        # `_resolve_atom`'s safety-net override works when the encoder
        # emits an ambiguous `via X` for a raw fragment. The splice
        # locants are derived from the LAUGHS connection clauses:
        # `node.connection.child_locant` (parent edge) and each
        # `child.connection.parent_locant`.
        splice_frag_idxs: List[Tuple[int, str]] = []
        real_atom_idxs = [a.GetIdx() for a in frag_mol.GetAtoms()
                          if a.GetAtomicNum() != 0]
        splice_locants: set = set()
        if node.connection and node.connection.child_locant is not None:
            splice_locants.add(node.connection.child_locant)
        for child in getattr(node, 'children', []) or []:
            child_conn = getattr(child, 'connection', None)
            if child_conn and child_conn.parent_locant is not None:
                splice_locants.add(child_conn.parent_locant)
        for loc in splice_locants:
            if 1 <= loc <= len(real_atom_idxs):
                frag_idx = real_atom_idxs[loc - 1]
                splice_frag_idxs.append(
                    (frag_idx, frag_mol.GetAtomWithIdx(frag_idx).GetSymbol())
                )

        atom_indices = []
        for atom in frag_mol.GetAtoms():
            new_idx = self.mol.AddAtom(Atom(atom.GetAtomicNum()))
            new_atom = self.mol.GetAtomWithIdx(new_idx)
            new_atom.SetFormalCharge(atom.GetFormalCharge())
            new_atom.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
            new_atom.SetNumExplicitHs(atom.GetNumExplicitHs())
            new_atom.SetNoImplicit(atom.GetNoImplicit())
            if atom.GetIsotope() != 0:
                new_atom.SetIsotope(atom.GetIsotope())
            # Preserve chirality from the raw SMILES — when the encoder
            # falls back to `smiles { [C@] ... }` notation (cage / meso
            # stereo cases), the @/@@ markers must survive the rebuild,
            # otherwise the whole point of the raw-smiles fallback is
            # lost and the molecule comes back achiral.
            if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                new_atom.SetChiralTag(atom.GetChiralTag())
            atom_indices.append(new_idx)

        self._node_atoms[nid] = atom_indices
        if splice_frag_idxs:
            self._splice_atoms[nid] = [
                (atom_indices[frag_idx], sym)
                for frag_idx, sym in splice_frag_idxs
            ]

        for bond in frag_mol.GetBonds():
            begin = atom_indices[bond.GetBeginAtomIdx()]
            end = atom_indices[bond.GetEndAtomIdx()]
            self.mol.AddBond(begin, end, bond.GetBondType())

        locants = {i + 1: idx for i, idx in enumerate(atom_indices)}
        self._locant_map[nid] = locants

    # ── Ring notation → Mol ───────────────────────────────

    def _add_ring_from_notation(self, node: DecoderFragmentNode):
        """Add a node's ring atoms to the mol from its ring_parts.

        Strategy:
          - aromatic ring_part → AROMATIC bond + aromatic atom flag
          - non-aromatic ring_part → Kekulé bond (valence-safe)
          Adjacent bridgeheads are already bonded → skip duplicates (GetBondBetweenAtoms).
        """
        nid = id(node)
        atom_indices = []
        locants = {}
        locant_to_idx = {}
        next_auto_locant = 1
        first_rp_indices = None
        # Every locant this node spells out ANYWHERE, reserved up front.
        #
        # Auto-numbering used to avoid only the locants already handed out plus
        # the ones written in the block being read, which left it free to take
        # a number a LATER block spells out. When that happened the later
        # block's `C13` found 13 already bound and silently reused that atom
        # instead of making a new one, collapsing the ring system. The
        # encoder numbers a ring system as a whole and not in emission order —
        # a cage can spell N17/C16 in its third block and N12/C13 in its
        # fourth — so the collision is reachable whenever an unnumbered atom
        # comes before a lower-numbered one. Reserving the whole node's
        # locants first makes an omitted number unable to steal a spelled-out
        # one; the value it lands on instead is arbitrary, which is fine
        # because nothing refers to an atom whose number was omitted.
        node_reserved = {
            ra.locant
            for part in node.ring_parts
            for ra in part.atoms
            if ra.locant is not None
        }
        for rp in node.ring_parts:
            rp_arom = self._ring_part_is_aromatic_in_node(node, rp)
            ring_atom_indices = []

            # Explicit locants in this ring_part, so auto-numbering does not collide with them
            _rp_reserved = {ra.locant for ra in rp.atoms if ra.locant is not None}

            for ra in rp.atoms:
                if ra.locant is not None and ra.locant in locant_to_idx:
                    idx = locant_to_idx[ra.locant]
                    ring_atom_indices.append(idx)
                    atom_obj = self.mol.GetAtomWithIdx(idx)
                    if rp_arom and ra.symbol in AROMATIC_RING_SYMBOLS:
                        atom_obj.SetIsAromatic(True)
                    # Apply this ring_part's charge annotation immediately
                    # so the valence-safety check below can budget for the
                    # extra slot a positive charge unlocks (e.g. aromatic
                    # N+ tolerates 4 bonds whereas neutral N caps at 3).
                    if ra.charge is not None and atom_obj.GetFormalCharge() == 0:
                        atom_obj.SetFormalCharge(int(ra.charge))
                    continue

                atomic_num = atomic_number_for_symbol(ra.symbol)
                new_idx = self.mol.AddAtom(Atom(atomic_num))
                atom_indices.append(new_idx)
                ring_atom_indices.append(new_idx)

                if rp_arom and ra.symbol in AROMATIC_RING_SYMBOLS:
                    self.mol.GetAtomWithIdx(new_idx).SetIsAromatic(True)
                if ra.charge is not None:
                    self.mol.GetAtomWithIdx(new_idx).SetFormalCharge(int(ra.charge))

                if ra.locant is not None:
                    locants[ra.locant] = new_idx
                    locant_to_idx[ra.locant] = new_idx
                else:
                    while next_auto_locant in locants or next_auto_locant in locant_to_idx or next_auto_locant in _rp_reserved:
                        next_auto_locant += 1
                    locants[next_auto_locant] = new_idx
                    locant_to_idx[next_auto_locant] = new_idx
                    next_auto_locant += 1

            # Cache the positional atom index for this ring_part so the
            # bond-stereo applier in `_apply_stereo_annotations` can resolve
            # `bond_stereo[i]` to (atoms[i], atoms[i+1]) even when one of
            # those tokens is a bare element with no explicit locant.
            self._ring_part_atom_indices[id(rp)] = list(ring_atom_indices)

            # Ring bonds
            # bridged: a path (chain) — bond first atom → last atom in order, no wrap-around
            # ring/fused/spiro: a cycle (last atom wraps to the first)
            n_ring = len(ring_atom_indices)
            is_bridge = (rp.ring_type == 'bridged')
            bond_count = n_ring - 1 if is_bridge else n_ring
            for i in range(bond_count):
                a1 = ring_atom_indices[i]
                a2 = ring_atom_indices[(i + 1) % n_ring]

                if self.mol.GetBondBetweenAtoms(a1, a2) is not None:
                    # Existing bond → upgrade it if the ring is aromatic
                    if rp_arom:
                        bond = self.mol.GetBondBetweenAtoms(a1, a2)
                        at1 = self.mol.GetAtomWithIdx(a1)
                        at2 = self.mol.GetAtomWithIdx(a2)
                        if at1.GetIsAromatic() and at2.GetIsAromatic():
                            bond.SetBondType(BondType.AROMATIC)
                            bond.SetIsAromatic(True)
                    continue

                if rp_arom:
                    at1 = self.mol.GetAtomWithIdx(a1)
                    at2 = self.mol.GetAtomWithIdx(a2)
                    if at1.GetIsAromatic() and at2.GetIsAromatic():
                        self.mol.AddBond(a1, a2, BondType.AROMATIC)
                    else:
                        self.mol.AddBond(a1, a2, BondType.SINGLE)
                else:
                    bond_spec = rp.bonds[i] if i < len(rp.bonds) else None
                    if bond_spec == 'double':
                        at1 = self.mol.GetAtomWithIdx(a1)
                        at2 = self.mol.GetAtomWithIdx(a2)
                        # Formal-charge-aware valence ceiling: a positive
                        # charge raises the bond budget by 1 (N+ → 4), a
                        # negative charge lowers it (O- → 1) — and for
                        # electron-deficient group 13 the two swap round
                        # (borate B- → 4). Without this adjustment, double-bond
                        # markers on charged ring atoms silently degrade to
                        # single bonds and the ring loses aromaticity (e.g.
                        # quinolinium N+ reading as [NH+] with implicit H).
                        max1 = bond_budget_for_atom(at1.GetAtomicNum(), at1.GetFormalCharge())
                        max2 = bond_budget_for_atom(at2.GetAtomicNum(), at2.GetFormalCharge())
                        cur1 = sum(int(b.GetBondTypeAsDouble()) for b in at1.GetBonds())
                        cur2 = sum(int(b.GetBondTypeAsDouble()) for b in at2.GetBonds())
                        if cur1 + 2 <= max1 and cur2 + 2 <= max2:
                            self.mol.AddBond(a1, a2, BondType.DOUBLE)
                        else:
                            self.mol.AddBond(a1, a2, BondType.SINGLE)
                    elif bond_spec == 'triple':
                        self.mol.AddBond(a1, a2, BondType.TRIPLE)
                    else:
                        self.mol.AddBond(a1, a2, BondType.SINGLE)

            # Aromatic ring: use the bond pattern to find a pyrrole-type N and give it an explicit H
            if rp_arom and not is_bridge and n_ring in (5, 6):
                self._set_pyrrole_h_from_bonds(ring_atom_indices, rp)

            if first_rp_indices is None:
                first_rp_indices = ring_atom_indices[:]

        # If a non-aromatic main ring shares bridgeheads with an aromatic fused
        # ring, those bridgeheads became aromatic → make the remaining atoms aromatic too,
        # provided every C is already aromatic (shared with the fused ring) and the rest are only N/O/S.
        if len(node.ring_parts) > 1 and first_rp_indices is not None:
            first_rp = node.ring_parts[0]
            # Only consider promoting a non-aromatic 5-member main ring to
            # aromatic when the main ring is an all-carbon ring. Promoting
            # heterocyclic 5-rings (containing N/O/S/etc.) based on fused
            # neighbor aromaticity can incorrectly set aromatic flags and
            # later cause kekulization failures.
            if (
                len(first_rp_indices) == 5
                and not self._ring_part_is_aromatic_in_node(node, first_rp)
            ):
                # require the main ring to be all-carbon before promotion
                try:
                    all_carbon_main = all(
                        self.mol.GetAtomWithIdx(idx).GetSymbol() == 'C'
                        for idx in first_rp_indices
                    )
                except Exception:
                    all_carbon_main = False
                if not all_carbon_main:
                    # skip the promotion for heterocyclic 5-rings
                    pass
                else:
                    all_c_arom = True
                    rest_can_arom = True
                    for idx in first_rp_indices:
                        atom = self.mol.GetAtomWithIdx(idx)
                        sym = atom.GetSymbol()
                        if sym == 'C':
                            if not atom.GetIsAromatic():
                                all_c_arom = False
                                break
                        elif sym not in AROMATIC_RING_SYMBOLS:
                            rest_can_arom = False
                            break
                    if all_c_arom and rest_can_arom:
                        for idx in first_rp_indices:
                            atom = self.mol.GetAtomWithIdx(idx)
                            if atom.GetSymbol() in AROMATIC_RING_SYMBOLS:
                                atom.SetIsAromatic(True)
                        n_first = len(first_rp_indices)
                        for i in range(n_first):
                            a1 = first_rp_indices[i]
                            a2 = first_rp_indices[(i + 1) % n_first]
                            bond = self.mol.GetBondBetweenAtoms(a1, a2)
                            if bond is not None:
                                at1 = self.mol.GetAtomWithIdx(a1)
                                at2 = self.mol.GetAtomWithIdx(a2)
                                if at1.GetIsAromatic() and at2.GetIsAromatic():
                                    bond.SetBondType(BondType.AROMATIC)
                                    bond.SetIsAromatic(True)
                        self._set_pyrrole_h_from_bonds(first_rp_indices, first_rp)

        self._node_atoms[nid] = atom_indices
        self._locant_map[nid] = locants

    def _set_pyrrole_h_from_bonds(self, ring_atom_indices, rp):
        """Find the pyrrole-type N from the double-bond positions in the ring notation.

        An N not adjacent to any double bond donates its lone pair → set [nH].
        If an S/O/Se/P heteroatom already donates its lone pair, the N needs no H.
        """
        n = len(ring_atom_indices)
        _LP_DONORS = {'S', 'O', 'Se', 'P'}  # lone-pair donors (no H needed)
        for j in range(n):
            outgoing = rp.bonds[j] if j < len(rp.bonds) else None
            incoming = rp.bonds[(j - 1) % n] if (j - 1) % n < len(rp.bonds) else None
            if outgoing == 'double' or incoming == 'double':
                continue
            # This atom is in no double bond → it donates a lone pair
            mol_idx = ring_atom_indices[j]
            atom_obj = self.mol.GetAtomWithIdx(mol_idx)
            sym = atom_obj.GetSymbol()
            if sym in _LP_DONORS:
                # S/O etc. donate a lone pair by themselves → nothing to do
                return
            if sym == 'N':
                # Already-substituted or bridgehead nitrogens should stay neutral
                # aromatic [n], not pyrrole-like [nH].
                if atom_obj.GetDegree() > 2:
                    return
                atom_obj.SetNumExplicitHs(1)
                atom_obj.SetNoImplicit(True)
                return

    @staticmethod
    def _ring_atom_touches_multiple_bond(rp, idx: int) -> bool:
        bonds = list(rp.bonds)
        if not bonds:
            return False
        left = bonds[(idx - 1) % len(bonds)]
        right = bonds[idx] if idx < len(bonds) else None
        return left in ('double', 'triple') or right in ('double', 'triple')

    @staticmethod
    def _max_consecutive_single_like_bonds(rp) -> int:
        bonds = list(rp.bonds)
        if not bonds:
            return len(rp.atoms)

        def is_single_like(value) -> bool:
            return value not in ('double', 'triple')

        # Cyclic run calculation: duplicate list to capture wrap-around, but cap at n.
        doubled = bonds + bonds
        best = 0
        current = 0
        for value in doubled:
            if is_single_like(value):
                current += 1
                if current > best:
                    best = current
            else:
                current = 0
        return min(best, len(bonds))

    @staticmethod
    def _all_ring_nitrogens_touch_double_bond(rp) -> bool:
        for idx, atom in enumerate(rp.atoms):
            if atom.symbol != 'N':
                continue
            if not SmilesBuilder._ring_atom_touches_multiple_bond(rp, idx):
                return False
        return True

    @staticmethod
    def _ring_atom_multiple_bond_count(rp, idx: int) -> int:
        bonds = list(rp.bonds)
        if not bonds:
            return 0
        count = 0
        left = bonds[(idx - 1) % len(bonds)]
        right = bonds[idx] if idx < len(bonds) else None
        if left in ('double', 'triple'):
            count += 1
        if right in ('double', 'triple'):
            count += 1
        return count

    def _ring_part_is_aromatic_in_node(self, node: DecoderFragmentNode, rp) -> bool:
        base = self._ring_part_is_aromatic(rp)
        if not base:
            return False

        symbols = {ra.symbol for ra in rp.atoms}
        n_double = sum(1 for b in rp.bonds if b == 'double')
        if (
            rp.ring_type != 'fused'
            or len(rp.atoms) != 6
            or symbols - {'C', 'N'}
            or n_double != 2
        ):
            return True

        no_double_locants = []
        for idx, atom in enumerate(rp.atoms):
            if self._ring_atom_touches_multiple_bond(rp, idx):
                continue
            if atom.locant is None:
                return False
            no_double_locants.append(atom.locant)

        if not no_double_locants:
            return True

        aromatic_neighbor_locants = set()
        for other in node.ring_parts:
            if other is rp:
                continue
            if not self._ring_part_is_aromatic(other):
                continue
            aromatic_neighbor_locants.update(
                ra.locant for ra in other.atoms if ra.locant is not None
            )

        return all(loc in aromatic_neighbor_locants for loc in no_double_locants)

    @staticmethod
    def _ring_part_is_aromatic(rp) -> bool:
        """Heuristic: is this ring_part aromatic?

        Rules:
          - no double-bond markers → non-aromatic (piperazine etc.)
          - 6-ring: three doubles → aromatic, otherwise non-aromatic
          - 5-ring C/N: two doubles → aromatic (tetrazole, imidazole etc.)
          - 5-ring + O/S + doubles → aromatic (furan, thiophene)
          - 6-ring + O/S → non-aromatic (pyran etc.)
        """
        n_double = sum(1 for b in rp.bonds if b == 'double')
        if n_double == 0:
            return False
        n = len(rp.atoms)
        symbols = {ra.symbol for ra in rp.atoms}

        if n == 6:
            # 6-ring all-C: a standalone ring needs 3 doubles (benzene),
            #               and so does a fused one.
            # The encoder writes benzenoid fused all-carbon rings with an
            # explicit alternating pattern, so a fused carbocycle with only
            # 2 doubles is quinone-like / partially saturated and must stay
            # non-aromatic.
            # 6-ring C/N mix: 2+ doubles → aromatic (pyridine, pyrimidine etc.)
            if symbols <= {'C'}:
                if n_double != 3:
                    return False
                # Benzene-like all-carbon 6-rings must be fully alternating.
                # Cross-conjugated/cumulenic rings (e.g. C1=CC=C=C=C1) are
                # valid non-aromatic carbocycles and must stay explicit.
                return all(
                    SmilesBuilder._ring_atom_multiple_bond_count(rp, idx) == 1
                    for idx in range(len(rp.atoms))
                )
            if symbols <= {'C', 'N'}:
                # In a Kekulé-written aromatic aza-ring, each ring nitrogen
                # must participate in at least one ring double bond. If a ring
                # nitrogen is surrounded by only single ring bonds, the ring is
                # typically a partially saturated fused heterocycle rather than
                # a pyridine-like aromatic system.
                if not SmilesBuilder._all_ring_nitrogens_touch_double_bond(rp):
                    return False
                if rp.ring_type == 'fused' and n_double >= 2:
                    # Fused aza-rings can be aromatic with two explicit doubles,
                    # but not when a long saturated run remains.
                    if SmilesBuilder._max_consecutive_single_like_bonds(rp) > 2:
                        return False
                    return True
                # Standalone 6-membered aza-rings need a full pyridine-like
                # alternating pattern; two explicit doubles are not enough.
                return n_double >= 3
            return False

        if n == 5:
            # 5-ring aromaticity: 2 doubles (4π) + lone pair donor (2π) = 6π
            # lone pair donor = heteroatom NOT in any double bond
            if symbols <= {'C', 'N', 'O', 'S', 'Se'} and n_double >= 2:
                # Reject cumulated double bonds (e.g. N=S=C). When any atom
                # has BOTH adjacent ring bonds = double, the ring contains
                # a hypervalent cumulene center and cannot be aromatic.
                nb = len(rp.bonds)
                for j in range(len(rp.atoms)):
                    left = rp.bonds[(j - 1) % nb] if nb > 0 else None
                    right = rp.bonds[j] if j < nb else None
                    if left == 'double' and right == 'double':
                        return False
                hetero = {'N', 'O', 'S', 'Se'}
                for j, ra in enumerate(rp.atoms):
                    if ra.symbol not in hetero:
                        continue
                    # Neither bond at atom j is double → it is a lone-pair donor
                    left = rp.bonds[(j - 1) % nb] if nb > 0 else None
                    right = rp.bonds[j] if j < nb else None
                    if left != 'double' and right != 'double':
                        return True
                return False
            return False

        return False

    def _add_extra_ring_parts(self, node: DecoderFragmentNode):
        """Add fused/bridged/spiro ring atoms after a named (template) ring.

        Reuses the template's locant_map so the bridgehead atoms are shared.
        Uses alternating Kekulé bonds (instead of AROMATIC).
        """
        nid = id(node)
        atom_indices = list(self._node_atoms.get(nid, []))
        locants = dict(self._locant_map.get(nid, {}))
        locant_to_idx = dict(locants)
        next_auto_locant = max(locants.keys(), default=0) + 1
        # Make template atoms aromatic where they are bridgeheads shared with an aromatic ring_part
        aromatic_rps = [rp for rp in node.ring_parts
                        if self._ring_part_is_aromatic_in_node(node, rp)]
        if aromatic_rps:
            # Make the atoms at the referenced locants aromatic
            referenced_locs = set()
            for rp in aromatic_rps:
                for ra in rp.atoms:
                    if ra.locant is not None and ra.locant in locant_to_idx:
                        referenced_locs.add(ra.locant)
            for loc in referenced_locs:
                mol_idx = locant_to_idx[loc]
                atom = self.mol.GetAtomWithIdx(mol_idx)
                if atom.GetSymbol() in AROMATIC_RING_SYMBOLS:
                    atom.SetIsAromatic(True)
            # Of the template's existing bonds, switch only those between aromatic bridgeheads to AROMATIC
            for loc_i in locants.values():
                for loc_j in locants.values():
                    if loc_i < loc_j:
                        bond = self.mol.GetBondBetweenAtoms(loc_i, loc_j)
                        if bond is not None:
                            a1 = self.mol.GetAtomWithIdx(loc_i)
                            a2 = self.mol.GetAtomWithIdx(loc_j)
                            if a1.GetIsAromatic() and a2.GetIsAromatic():
                                bond.SetBondType(BondType.AROMATIC)
                                bond.SetIsAromatic(True)

        for rp in node.ring_parts:
            rp_arom = self._ring_part_is_aromatic_in_node(node, rp)
            ring_atom_indices = []

            # Explicit locants in this ring_part, so auto-numbering does not collide with them
            _rp_reserved = {ra.locant for ra in rp.atoms if ra.locant is not None}

            for ra in rp.atoms:
                if ra.locant is not None and ra.locant in locant_to_idx:
                    idx = locant_to_idx[ra.locant]
                    ring_atom_indices.append(idx)
                    if rp_arom and ra.symbol in AROMATIC_RING_SYMBOLS:
                        self.mol.GetAtomWithIdx(idx).SetIsAromatic(True)
                    continue

                atomic_num = atomic_number_for_symbol(ra.symbol)
                new_idx = self.mol.AddAtom(Atom(atomic_num))
                atom_indices.append(new_idx)
                ring_atom_indices.append(new_idx)

                if rp_arom and ra.symbol in AROMATIC_RING_SYMBOLS:
                    self.mol.GetAtomWithIdx(new_idx).SetIsAromatic(True)

                if ra.locant is not None:
                    locants[ra.locant] = new_idx
                    locant_to_idx[ra.locant] = new_idx
                else:
                    while next_auto_locant in locant_to_idx or next_auto_locant in _rp_reserved:
                        next_auto_locant += 1
                    locants[next_auto_locant] = new_idx
                    locant_to_idx[next_auto_locant] = new_idx
                    next_auto_locant += 1

            # Cache positional atom indices for ring-bond stereo lookup
            # (see _ring_part_atom_indices comment in __init__).
            self._ring_part_atom_indices[id(rp)] = list(ring_atom_indices)

            # Bonds
            # bridged: a path (no wrap-around); ring/fused/spiro: a cycle
            n_ring = len(ring_atom_indices)
            is_bridge = (rp.ring_type == 'bridged')
            bond_count = n_ring - 1 if is_bridge else n_ring
            for i in range(bond_count):
                a1 = ring_atom_indices[i]
                a2 = ring_atom_indices[(i + 1) % n_ring]
                if self.mol.GetBondBetweenAtoms(a1, a2) is not None:
                    if rp_arom:
                        bond = self.mol.GetBondBetweenAtoms(a1, a2)
                        at1 = self.mol.GetAtomWithIdx(a1)
                        at2 = self.mol.GetAtomWithIdx(a2)
                        if at1.GetIsAromatic() and at2.GetIsAromatic():
                            bond.SetBondType(BondType.AROMATIC)
                            bond.SetIsAromatic(True)
                    continue
                if rp_arom:
                    at1 = self.mol.GetAtomWithIdx(a1)
                    at2 = self.mol.GetAtomWithIdx(a2)
                    if at1.GetIsAromatic() and at2.GetIsAromatic():
                        self.mol.AddBond(a1, a2, BondType.AROMATIC)
                    else:
                        self.mol.AddBond(a1, a2, BondType.SINGLE)
                else:
                    bond_spec = rp.bonds[i] if i < len(rp.bonds) else None
                    if bond_spec == 'double':
                        self.mol.AddBond(a1, a2, BondType.DOUBLE)
                    elif bond_spec == 'triple':
                        self.mol.AddBond(a1, a2, BondType.TRIPLE)
                    else:
                        self.mol.AddBond(a1, a2, BondType.SINGLE)

            # Aromatic ring: use the bond pattern to find a pyrrole-type N
            if rp_arom and not is_bridge and n_ring in (5, 6):
                self._set_pyrrole_h_from_bonds(ring_atom_indices, rp)

        self._node_atoms[nid] = atom_indices
        self._locant_map[nid] = locants

    def _fix_aromatic_nitrogens_global(self):
        """Fix aromatic N in 5-rings across the whole mol (called after connecting).

        At most one pyrrole-type N per 5-ring gets an explicit H. If a substituted
        N (degree >= 3) already plays the pyrrole role, no H is needed.
        """
        # First, clean obviously invalid aromatic [nH] assignments on substituted
        # nitrogens. In fused systems RDKit may no longer expose the original
        # 5-member ring directly, so this cannot rely only on ring-size checks.
        for atom in self.mol.GetAtoms():
            if (
                atom.GetSymbol() == 'N'
                and atom.GetIsAromatic()
                and atom.GetNumExplicitHs() > 0
                and atom.GetDegree() >= 3
            ):
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)

        Chem.FastFindRings(self.mol)
        ri = self.mol.GetRingInfo()
        rings = ri.AtomRings()

        fixed_rings: set = set()
        for ring in rings:
            if len(ring) not in (5, 6):
                continue
            ring_key = tuple(sorted(ring))
            if ring_key in fixed_rings:
                continue
            # Does the ring contain an aromatic N?
            arom_n_in_ring = [
                mol_idx for mol_idx in ring
                if (self.mol.GetAtomWithIdx(mol_idx).GetSymbol() == 'N'
                    and self.mol.GetAtomWithIdx(mol_idx).GetIsAromatic())
            ]
            if not arom_n_in_ring:
                continue
            # If ring building already gave some N an explicit H, only clean up
            has_explicit_h = any(
                self.mol.GetAtomWithIdx(idx).GetNumExplicitHs() > 0
                for idx in arom_n_in_ring
            )
            if has_explicit_h:
                # N that reached degree >= 3 through a substituent → drop its explicit H (the substituted N plays the pyrrole role)
                for idx in arom_n_in_ring:
                    atom = self.mol.GetAtomWithIdx(idx)
                    if atom.GetNumExplicitHs() > 0 and atom.GetDegree() >= 3:
                        atom.SetNumExplicitHs(0)
                        atom.SetNoImplicit(False)
                fixed_rings.add(ring_key)
                continue
            # 6-ring: [nH] is set only during ring building (no fallback here)
            if len(ring) == 6:
                fixed_rings.add(ring_key)
                continue
            # From here on: fallback for 5-rings only
            # A lone-pair-donating heteroatom (S, O, Se, P) in the ring means the N needs no H
            _LP_DONORS = {'S', 'O', 'Se', 'P'}
            has_lp_donor = any(
                self.mol.GetAtomWithIdx(mol_idx).GetSymbol() in _LP_DONORS
                and self.mol.GetAtomWithIdx(mol_idx).GetIsAromatic()
                for mol_idx in ring
            )
            if has_lp_donor:
                fixed_rings.add(ring_key)
                continue
            # An aromatic N that already has degree >= 3 fills the pyrrole role → no H needed
            has_substituted_n = any(
                self.mol.GetAtomWithIdx(idx).GetDegree() >= 3
                for idx in arom_n_in_ring
            )
            if has_substituted_n:
                fixed_rings.add(ring_key)
                continue
            # An aromatic [n-] already donates its lone pair for the
            # ring's π count without an H — treat it the same way as a
            # substituted pyrrole-type N. Without this, theophylline-
            # style purines (`[n-]` in the fused 5-ring) get a spurious
            # `[nH-]` and fail RDKit's valence check on round-trip.
            has_anionic_n = any(
                self.mol.GetAtomWithIdx(idx).GetFormalCharge() < 0
                for idx in arom_n_in_ring
            )
            if has_anionic_n:
                fixed_rings.add(ring_key)
                continue
            # Add an explicit H to the first degree-2 N only
            for mol_idx in arom_n_in_ring:
                atom = self.mol.GetAtomWithIdx(mol_idx)
                if atom.GetDegree() == 2 and atom.GetFormalCharge() == 0:
                    atom.SetNumExplicitHs(1)
                    atom.SetNoImplicit(True)
                    fixed_rings.add(ring_key)
                    break

    @staticmethod
    def _has_free_valence(atom) -> bool:
        """Check whether the atom can take one more bond.

        Formal charge shifts the available valence (e.g. neutral N has
        max valence 3 but [N+] tolerates 4 — the cation has one fewer
        lone-pair electron and one more bond). Without this correction,
        a positively charged N at valence 3 (e.g. the central
        sulfilimine-like N of `[*][N]([*])=[NH]` after the charge+1
        annotation lands) is flagged as having no free valence, and
        `_get_reusable_parent_anchor` fails to reuse it for a second
        `at N` clause — the next attachment hops to the `=NH` atom
        and the round-trip topology changes."""
        max_v = max_valence_for_atomic_num(atom.GetAtomicNum())
        max_v += atom.GetFormalCharge()
        cur_v = int(sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()))
        return cur_v < max_v

    @staticmethod
    def _bond_order_sum(atom) -> float:
        return sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())

    def _is_balanced_homo_bifunctional_linker(self, node: DecoderFragmentNode) -> bool:
        """Return True for symmetric two-atom single-bond linkers such as NN/OO/SS.

        These fragments are the rare cases where an unspecified parent-side port
        should be balanced across equivalent atoms instead of always using the
        template anchor. For most other fragments, unspecified ports should keep
        the canonical template order to avoid moving attachments onto side atoms.
        """
        if node.fragment_type != "functional_group" or node.raw_smiles or node.ring_parts:
            return False

        atom_indices = self._node_atoms.get(id(node), [])
        if len(atom_indices) != 2:
            return False

        atom_a = self.mol.GetAtomWithIdx(atom_indices[0])
        atom_b = self.mol.GetAtomWithIdx(atom_indices[1])
        if atom_a.GetSymbol() != atom_b.GetSymbol():
            return False

        bond = self.mol.GetBondBetweenAtoms(atom_indices[0], atom_indices[1])
        if bond is None or bond.GetBondType() != BondType.SINGLE:
            return False

        return True

    def _pick_best_atom(
        self,
        atom_indices: List[int],
        element: Optional[str] = None,
    ) -> Optional[int]:
        """Choose the most plausible connection atom from a local fragment.

        When LAUGHS omits `at`/`via`, the original implementation always picked
        the first atom in template order. That works for single-port fragments
        but breaks symmetric multi-atom linkers such as hydrazino (`NN`):
        after one side is connected, the second attachment should prefer the
        less-used atom rather than reusing the first nitrogen.
        """
        candidates = []
        for mol_idx in atom_indices:
            atom = self.mol.GetAtomWithIdx(mol_idx)
            if element and atom.GetSymbol() != element:
                continue
            candidates.append(mol_idx)

        if not candidates:
            return None

        def sort_key(mol_idx: int) -> tuple:
            atom = self.mol.GetAtomWithIdx(mol_idx)
            return (
                0 if self._has_free_valence(atom) else 1,
                atom.GetDegree(),
                self._bond_order_sum(atom),
                1 if atom.GetIsAromatic() and atom.GetDegree() >= 3 else 0,
                mol_idx,
            )

        return min(candidates, key=sort_key)

    def _has_explicit_child_multiple_bond(self, node: DecoderFragmentNode) -> bool:
        """Return True when a child subtree already consumes a multiple bond.

        Single-atom unsaturated linkers such as ``methylidene`` should only receive
        an implicit default double bond when no other side of that fragment is
        already explicitly committed to a multiple bond. Otherwise the fragment is
        over-promoted into a cumulene-like center (``C=C=C``) instead of the
        intended conjugated alkene pattern (``C-C=C`` or ``C=C-C``).
        """
        for child in node.children:
            conn = child.connection
            if conn and conn.bond_type in ("DOUBLE", "double", "TRIPLE", "triple"):
                return True
        return False

    def _parent_has_at_charge(self, parent: DecoderFragmentNode) -> bool:
        """True if any child applies a *non-zero* `at` charge to this parent.

        A `( at C charge+1 ... )` clause on a methylidene3/ethenylidene parent
        means the parent's central atom is a carbocation, not a vinylyl;
        a `( at C charge-1 ... )` clause means it's a carbanion. In both
        cases the central C is sp2 with THREE single bonds (the formal
        charge supplies the missing valence slot), so bonds to subsequent
        children must stay single — otherwise auto-double-bonding emits
        `=[C+]/=[C-]` cumulene-like SMILES that exceeds C's valence.
        """
        for child in parent.children:
            at_charge = getattr(child, 'at_charge', None)
            if at_charge is not None and at_charge != 0:
                return True
        return False

    def _count_element_candidates(
        self,
        node: DecoderFragmentNode,
        tpl: Optional[FragmentTemplate],
        element: str,
        locants: Dict[int, int],
        atoms_list: List[int],
    ) -> int:
        if tpl:
            return sum(
                1 for i, sym in enumerate(tpl.atoms)
                if sym == element and (i + 1) in locants
            )
        return sum(
            1 for mol_idx in atoms_list
            if self.mol.GetAtomWithIdx(mol_idx).GetSymbol() == element
        )

    def _functional_group_port_atoms(
        self,
        tpl: FragmentTemplate,
        locants: Dict[int, int],
        element: str,
    ) -> List[int]:
        """Return connection-capable atoms for a repeated functional-group element.

        Encoder-side locants like ``O1/O2/O3`` on functional groups refer to the
        Nth *available port* of that element, not the raw template atom index.
        For example, ``phosphate`` has four oxygens in the template but only three
        connection-capable single-bond oxygens; the ``=O`` oxygen must not be
        counted toward O-locants.
        """
        frag_mol = Chem.MolFromSmiles(tpl.smiles, sanitize=False)
        if frag_mol is None:
            return []

        port_atoms: List[int] = []
        for atom_idx, atom in enumerate(frag_mol.GetAtoms()):
            loc = atom_idx + 1
            if loc not in locants:
                continue
            if atom.GetSymbol() != element:
                continue

            max_valence = max_valence_for_atomic_num(atom.GetAtomicNum())
            bond_order_sum = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
            if bond_order_sum < max_valence:
                port_atoms.append(locants[loc])

        return port_atoms

    def _get_reusable_parent_anchor(
        self,
        node: DecoderFragmentNode,
        element: Optional[str],
        tpl: Optional[FragmentTemplate],
        locants: Dict[int, int],
        atoms_list: List[int],
    ) -> Optional[int]:
        if not element:
            return None

        if self._is_balanced_homo_bifunctional_linker(node):
            return None

        if self._count_element_candidates(node, tpl, element, locants, atoms_list) < 2:
            return None

        key = (id(node), element)
        reused = self._implicit_parent_anchors.get(key)
        if reused is None:
            return None

        atom = self.mol.GetAtomWithIdx(reused)
        if atom.GetSymbol() != element:
            return None
        if not self._has_free_valence(atom):
            return None
        return reused

    # ── Connecting the tree ───────────────────────────────

    def _connect_tree(self, node: DecoderFragmentNode):
        """Create the parent-child bonds depth-first."""
        for child in node.children:
            self._connect_parent_child(node, child)
            self._connect_tree(child)

    def _connect_parent_child(
        self,
        parent: DecoderFragmentNode,
        child: DecoderFragmentNode,
    ):
        """Create one parent-child bond."""
        conn = child.connection
        bond_type = _BOND_MAP.get(conn.bond_type, BondType.SINGLE) if conn else BondType.SINGLE

        # An explicit inter-fragment bond type is used as is
        explicit = (conn and conn.bond_type not in ("SINGLE", "single"))

        if not explicit:
            raw_suffix_bond = self._raw_suffix_bonds.get(id(parent))
            parent_has_explicit_multiple = bool(
                parent.connection and parent.connection.bond_type not in ("SINGLE", "single")
            )
            if raw_suffix_bond is not None and not parent_has_explicit_multiple:
                bond_type = raw_suffix_bond
                explicit = True

        if not explicit:
            # Groups with an implicit bond order, e.g. oxo, thioxo (heuristic fallback)
            child_base = child.name.split()[0] if child.name else ''
            # methylidene2 → methylidene (strip trailing digits)
            child_base_stripped = child_base.rstrip('0123456789')

            if child_base_stripped in _TRIPLE_BOND_GROUPS:
                if not self._has_explicit_child_multiple_bond(child):
                    bond_type = BondType.TRIPLE

            # ketenimine attached via C: the cumulene C end. The external
            # bond is DOUBLE if the parent atom still has spare valence
            # for it. Otherwise stay SINGLE — typical for aromatic/saturated
            # parents that already exhaust their valence ceiling.
            if child_base_stripped == 'ketenimine':
                via_elem = conn.child_element if conn else None
                if via_elem == 'C' and not self._has_explicit_child_multiple_bond(child):
                    parent_idx = self._resolve_atom(parent, conn, is_parent=True)
                    if parent_idx is not None:
                        parent_atom = self.mol.GetAtomWithIdx(parent_idx)
                        max_v = max_valence_for_atomic_num(parent_atom.GetAtomicNum())
                        cur_v = sum(b.GetBondTypeAsDouble() for b in parent_atom.GetBonds())
                        if (not parent_atom.GetIsAromatic()
                                and cur_v + 2 <= max_v):
                            bond_type = BondType.DOUBLE

            if child_base_stripped in _DOUBLE_BOND_GROUPS:
                # Charged-carbon guard: when methylidene3 (`[C;X3;H0]`) carries
                # a non-zero explicit charge — `via C charge+1` /
                # `via C charge-1` or fragment `charge<±N>` —
                # it is NOT a vinylidene (=CR2) but a charged sp2 carbon:
                #   • carbenium [C+](R)(R')(R'')  with charge +1
                #   • carbanion [C-](R)(R')(R'')  with charge -1
                # In either case the central C is sp2 with THREE single
                # bonds (the formal charge supplies the missing valence
                # slot). The bond to its parent must stay single;
                # auto-double-bonding pushes the atom past its valence
                # ceiling and produces ``=[C+](N)N`` / ``=[C-](C)C`` style
                # invalid SMILES.
                child_via_charge = getattr(child, 'via_charge', None)
                child_self_charge = getattr(child, 'charge', None)
                child_is_carbocation = (
                    child_base_stripped == 'methylidene'
                    and (
                        (child_via_charge is not None and child_via_charge != 0)
                        or (child_self_charge is not None and child_self_charge != 0)
                    )
                )
                # methylidene/ethenylidene with a ring child → decide which side gets the double bond
                if child_base_stripped in ('methylidene', 'ethenylidene') and child.children:
                    if self._has_explicit_child_multiple_bond(child):
                        # The unsaturated carbon already commits one side to a
                        # multiple bond downstream, so the unspecified parent side
                        # must stay single to avoid spurious cumulenes.
                        pass
                    elif child_is_carbocation:
                        # See guard comment above.
                        pass
                    else:
                        # Nothing downstream claimed the double bond, so it is
                        # the bond to the parent. That is the notation's rule,
                        # not a guess: an unsaturated carbon carries exactly
                        # one double bond, and `double` is written only when it
                        # points somewhere other than the parent.
                        #
                        # This used to check whether the ring children were all
                        # saturated and stay SINGLE otherwise, which was an
                        # attempt to infer the direction back when the encoder
                        # wrote `double` on the parent side too and this branch
                        # only ran on strings that had said nothing either way.
                        # It guessed "toward the ring child" for an unsaturated
                        # ring and produced a cumulene — `C(=C=C2...)` — for
                        # every exocyclic alkene hanging off one aromatic
                        # system onto another.
                        #
                        # `_dbl_toward_parent` is what stops the ring-child
                        # rule further down from double-bonding that side too.
                        bond_type = BondType.DOUBLE
                        child._dbl_toward_parent = True
                else:
                    if not self._has_explicit_child_multiple_bond(child) and not child_is_carbocation:
                        bond_type = BondType.DOUBLE

            # Parent is methylidene/ethenylidene and the child is a ring → double bond
            parent_base = parent.name.split()[0] if parent.name else ''
            parent_base_stripped = parent_base.rstrip('0123456789')
            if parent_base_stripped in ('methylidene', 'ethenylidene') and child.ring_parts:
                # Check if child already has explicit double bond from inter_bond
                if not (conn and conn.bond_type in ("DOUBLE",)):
                    if (
                        not getattr(parent, '_dbl_toward_parent', False)
                        and not self._has_explicit_child_multiple_bond(parent)
                        # `methylidene3 ( at C charge+1 ... )` describes a
                        # triarylmethyl carbocation [C+](R)(R')(R''): the
                        # central C is sp2 with THREE single bonds (the
                        # positive charge supplies the missing valence
                        # slot). Without this guard we'd auto-double-bond
                        # every aryl child and end up with =[C+]=...=...
                        # which exceeds C+'s valence ceiling.
                        and not self._parent_has_at_charge(parent)
                    ):
                        bond_type = BondType.DOUBLE
        else:
            # Explicit bond: set _dbl_toward_parent flag for methylidene/ethenylidene
            child_base = child.name.split()[0] if child.name else ''
            child_base_stripped = child_base.rstrip('0123456789')
            if child_base_stripped in ('methylidene', 'ethenylidene') and bond_type == BondType.DOUBLE:
                child._dbl_toward_parent = True

        parent_idx = self._resolve_atom(parent, conn, is_parent=True)
        child_idx = self._resolve_atom(child, conn, is_parent=False)

        if parent_idx is not None and child_idx is not None:
            self.mol.AddBond(parent_idx, child_idx, bond_type)
            if child.at_stereo:
                self._set_atom_stereo(parent_idx, child.at_stereo)
            bond_stereo = child.inter_bond_stereo or child.stereo
            if bond_type == BondType.DOUBLE and bond_stereo in ('E', 'Z'):
                self._set_bond_stereo(parent_idx, child_idx, bond_stereo)
            # Apply child.at_charge eagerly (before resolving sibling
            # children) so the parent atom's effective max valence
            # reflects the pending charge. Without this, a sibling
            # `at N` clause on a fragment like `smiles { [N]=[NH] }`
            # (= aminoguanidinium) sees the first `at N`'s target atom
            # at valence 3-of-3 and `_has_free_valence` rejects it as
            # full — pushing the second attachment onto the `=NH`,
            # which scrambles the topology. The deferred
            # `_apply_charge_annotations` pass remains the canonical
            # place to set charges; this eager pass is just a hint to
            # the resolver and the canonical pass will re-set the same
            # value as a no-op.
            if child.at_charge is not None:
                self._set_atom_charge(parent_idx, child.at_charge)

    def _pick_splice_atom(
        self,
        node: DecoderFragmentNode,
        element: Optional[str],
    ) -> Optional[int]:
        """Pick a splice atom for a raw-SMILES fragment node, preferring
        unused splice atoms whose element matches the LAUGHS connection.

        Reuse rule: when exactly ONE splice atom matches the requested
        element, return it without marking it as consumed. Raw
        fragments often have multiple dummies adjacent to a single
        real atom (one per cut bond), so several LAUGHS connections
        on the same element naturally land on the same splice atom.
        Marking it "used" would push subsequent `at N` / `via N`
        connections onto a non-splice N (e.g. the `=NH` in
        `[*][N]([*])=[NH]`), which corrupts topology.

        Returns ``None`` when no splice atom is recorded or all
        matching candidates have been consumed.
        """
        nid = id(node)
        splice = self._splice_atoms.get(nid)
        if not splice:
            return None

        if element:
            matches = [idx for idx, sym in splice if sym == element]
            if len(matches) == 1:
                return matches[0]
            if matches:
                used = self._splice_used.setdefault(nid, set())
                for idx in matches:
                    if idx not in used:
                        used.add(idx)
                        return idx
                return matches[0]

        used = self._splice_used.setdefault(nid, set())
        for idx, _sym in splice:
            if idx not in used:
                used.add(idx)
                return idx
        return None

    def _resolve_atom(
        self,
        node: DecoderFragmentNode,
        conn: Optional[ConnectionInfo],
        is_parent: bool,
    ) -> Optional[int]:
        """Pick the atom index on this node for a ConnectionInfo.

        at locant → parent side, via locant → child side.
        Without a locant, the first atom matching the element symbol;
        failing that, the first atom.
        """
        nid = id(node)
        locants = self._locant_map.get(nid, {})
        atoms_list = self._node_atoms.get(nid, [])
        tpl = self._templates.get(nid)

        if not atoms_list:
            return None

        if conn is None:
            return atoms_list[0]

        # at for the parent, via for the child
        if is_parent:
            element = conn.parent_element
            locant_num = conn.parent_locant
        else:
            element = conn.child_element
            locant_num = conn.child_locant

        # Splice-atom handling for raw-SMILES nodes.
        #
        # Two failure modes the encoder produces on `smiles { ... }`
        # fragments motivate this:
        #
        # 1) "Wrong locant" — for B2-fallback cage fragments the encoder
        #    emits `via Cn` pointing at an interior atom (a saturated
        #    CH2 in the middle of the cage) rather than the splice C
        #    marked by an adjacent `[*]`. Letting the locant lookup
        #    win here causes a valence overflow at the splice.
        #
        # 2) "Correct locant" — for multi-N raw fragments like
        #    `[*][N]([*])=[N][*]` with explicit `at N1`/`at N2` clauses,
        #    BOTH Ns are splice atoms and the locants identify which
        #    one each child attaches to. The previous unconditional
        #    splice override consumed splice atoms in round-robin
        #    order, ignoring the locants — flipping which N each
        #    child landed on.
        #
        # Rule: if the locant lookup lands on a splice atom AND that
        # atom's element matches the LAUGHS element token, trust it
        # (case 2). If it lands on a non-splice atom, lands on an atom
        # whose element disagrees with the token (e.g. `at N1` but
        # locants[1] is a C — cage fragments number their FIRST ring
        # atom as locant 1 regardless of element), or no locant was
        # given, fall back to picking a splice atom by element
        # (case 1 and bare-element `at N` shorthand).
        if nid in self._splice_atoms:
            splice_set = {idx for idx, _sym in self._splice_atoms[nid]}
            locant_idx = None
            if locant_num is not None and locant_num in locants:
                locant_idx = locants[locant_num]
            if locant_idx is not None and locant_idx in splice_set:
                locant_sym = self.mol.GetAtomWithIdx(locant_idx).GetSymbol()
                if not element or locant_sym == element:
                    return locant_idx
            spliced = self._pick_splice_atom(node, element)
            if spliced is not None:
                return spliced

        # 1) A locant number is looked up directly (sequential numbering),
        #    except when an element is given and does not match the atom at that
        #    locant: then count atoms of that element (e.g. urea's N2 → 2nd N)
        if (
            locant_num is not None
            and element
            and tpl
            and node.fragment_type == 'functional_group'
        ):
            port_atoms = self._functional_group_port_atoms(tpl, locants, element)
            if len(port_atoms) >= locant_num:
                return port_atoms[locant_num - 1]

        if locant_num is not None and locant_num in locants:
            mol_idx = locants[locant_num]
            if element and tpl:
                # Element of the template atom at that locant
                tpl_sym = tpl.atoms[locant_num - 1] if locant_num <= len(tpl.atoms) else None
                if tpl_sym == element:
                    return mol_idx
                # Element mismatch → take the Nth atom of that element
                count = 0
                for i, sym in enumerate(tpl.atoms):
                    loc = i + 1
                    if sym == element and loc in locants:
                        count += 1
                        if count == locant_num:
                            return locants[loc]
                # Fallback: if still not found, use the sequential locant
                return mol_idx
            return mol_idx

        # 1.5) element-only attachment without locant:
        #      if a previous connection already chose an implicit anchor of the
        #      same element for this node, reuse it. This preserves writer
        #      behavior where repeated bare `at N` / `via N` denotes the same
        #      already-selected port rather than hopping to another atom.
        if locant_num is None:
            reused = self._get_reusable_parent_anchor(node, element, tpl, locants, atoms_list)
            if reused is not None:
                return reused

        # 1.7) canonical-anchor fast path for chain templates without a
        # locant. `atoms_list[0]` is the template's chemically meaningful
        # default attachment atom (e.g. the central CH for iso-propyl,
        # the central C for tert-butyl) — when the LAUGHS gives just
        # `via C` (or `at C`) without a number, the encoder is asking
        # for that canonical anchor. The element-matching fallback at
        # path 2 used to break this for iso-propyl/tert-butyl: it
        # builds candidates in locant order and `_pick_best_atom`
        # prefers the lowest-degree atom (= a terminal methyl) over
        # the higher-degree central C, decoding `iso-propyl via C` as
        # n-propyl. Use atoms_list[0] directly when its element
        # matches.
        if locant_num is None and element and tpl and atoms_list:
            anchor_idx = atoms_list[0]
            if self.mol.GetAtomWithIdx(anchor_idx).GetSymbol() == element:
                key = (nid, element)
                self._implicit_parent_anchors.setdefault(key, anchor_idx)
                return anchor_idx

        # 2) Match by element symbol (no locant number: "at N", "via C", ...).
        #    If several atoms share the element, prefer one with free valence.
        if element and tpl:
            matching_atoms = []
            for i, sym in enumerate(tpl.atoms):
                loc = i + 1
                if sym == element and loc in locants:
                    mol_idx = locants[loc]
                    matching_atoms.append(mol_idx)
            best_match = self._pick_best_atom(matching_atoms, element=element)
            if best_match is not None:
                if locant_num is None and element:
                    key = (nid, element)
                    self._implicit_parent_anchors.setdefault(key, best_match)
                return best_match

        # 2b) No template: match in the mol by locant order
        if element and not tpl:
            matching_atoms = [locants[loc_num] for loc_num in sorted(locants.keys())]
            best_match = self._pick_best_atom(matching_atoms, element=element)
            if best_match is not None:
                if locant_num is None and element:
                    key = (nid, element)
                    self._implicit_parent_anchors.setdefault(key, best_match)
                return best_match

        # 3) Search the mol directly by element (avoiding aromatic bridgeheads)
        if element:
            best_match = self._pick_best_atom(atoms_list, element=element)
            if best_match is not None:
                if locant_num is None and element:
                    key = (nid, element)
                    self._implicit_parent_anchors.setdefault(key, best_match)
                return best_match

        # 4) fallback:
        #    - parent side: preserve canonical template anchor except for
        #      symmetric homobifunctional linkers (NN/OO/SS), where the less-used
        #      equivalent atom is the chemically appropriate default.
        #    - child side : preserve template-defined default attachment order
        if is_parent and self._is_balanced_homo_bifunctional_linker(node):
            return self._pick_best_atom(atoms_list)
        return atoms_list[0]

    # ── Internal bonds ────────────────────────────────────

    def _apply_internal_bonds(self, node: DecoderFragmentNode):
        """Apply internal double/triple bonds (depth-first)."""
        nid = id(node)
        locants = self._locant_map.get(nid, {})

        if node.internal_bonds:
            # Reset the template's existing unsaturated bonds to SINGLE
            # (e.g. butene C=CCC with at C3 - C4 double → drop the C1 - C2 double)
            mol_indices = set(locants.values())
            for bond in self.mol.GetBonds():
                a = bond.GetBeginAtomIdx()
                b = bond.GetEndAtomIdx()
                if a in mol_indices and b in mol_indices:
                    if bond.GetBondType() in (BondType.DOUBLE, BondType.TRIPLE):
                        bond.SetBondType(BondType.SINGLE)

        for ib in node.internal_bonds:
            idx1 = locants.get(ib.locant1)
            idx2 = locants.get(ib.locant2)
            if idx1 is not None and idx2 is not None:
                bt = _BOND_MAP.get(ib.bond_type, BondType.DOUBLE)
                # Existing bond → change its bond order
                existing = self.mol.GetBondBetweenAtoms(idx1, idx2)
                if existing:
                    existing.SetBondType(bt)
                    bond = existing
                else:
                    self.mol.AddBond(idx1, idx2, bt)
                    bond = self.mol.GetBondBetweenAtoms(idx1, idx2)
                
                if self.mode == 'stereo' and getattr(ib, 'stereo', None) in ('E', 'Z') and bt == BondType.DOUBLE:
                    self._set_bond_stereo(idx1, idx2, ib.stereo)

        for child in node.children:
            self._apply_internal_bonds(child)

    # ── SMILES output ─────────────────────────────────────

    @staticmethod
    def _condense_hydrogen_molecule(mol):
        """Fold a free H–H component into RDKit's `[HH]` spelling.

        The encoder expands `[HH]` into two real atoms so H2 can be named
        `hydrogen ( at H hydrogen )`, but RDKit keeps `[HH]` and `[H][H]`
        distinct in canonical SMILES. Isotope-labelled pairs are left alone:
        `[2HH]` means HD, not D2.
        """
        pairs = []
        for atom in mol.GetAtoms():
            if not _is_bare_hydrogen_atom(atom):
                continue
            nbr = atom.GetNeighbors()[0]
            if not _is_bare_hydrogen_atom(nbr):
                continue
            if atom.GetIdx() < nbr.GetIdx():
                pairs.append((atom.GetIdx(), nbr.GetIdx()))
        if not pairs:
            return mol
        rw = Chem.RWMol(mol)
        for keep_idx, drop_idx in sorted(pairs, key=lambda p: -p[1]):
            keep = rw.GetAtomWithIdx(keep_idx)
            rw.RemoveAtom(drop_idx)
            keep.SetNoImplicit(True)
            keep.SetNumExplicitHs(1)
        return rw.GetMol()

    def _to_smiles(self) -> str:
        """RWMol → canonical SMILES, with fallbacks if conversion fails."""
        # Attempt 1
        try:
            mol = self._condense_hydrogen_molecule(self.mol.GetMol())
            self._strip_aromatic_bond_stereo(mol)
            Chem.AssignStereochemistry(mol, force=True)
            smi = Chem.MolToSmiles(mol)
            if smi:
                return smi
        except Exception:
            pass

        # Attempt 2 (currently identical to attempt 1)
        try:
            mol = self._condense_hydrogen_molecule(self.mol.GetMol())
            self._strip_aromatic_bond_stereo(mol)
            Chem.AssignStereochemistry(mol, force=True)
            smi = Chem.MolToSmiles(mol)
            if smi:
                return smi
        except Exception:
            pass

        # Attempt 3: without aromatic bond-stereo stripping
        try:
            mol = self._condense_hydrogen_molecule(self.mol.GetMol())
            Chem.AssignStereochemistry(mol, force=True)
            smi = Chem.MolToSmiles(mol)
            return smi if smi else ''
        except Exception:
            return ''

    @staticmethod
    def _strip_aromatic_bond_stereo(mol) -> None:
        """Remove E/Z markers from bonds that became aromatic after sanitize.

        The builder may set bond stereo on an internal ring DOUBLE bond
        (e.g. the kekulized C=C of a squaraine-like 4-ring). Sanitize then
        promotes that bond to AROMATIC, but the stale STEREOE/STEREOZ
        flag stays attached. The next AssignStereochemistry pass treats
        the aromatic+stereo combo as inconsistent and silently wipes
        *every* bond's stereo, including the exocyclic C=N markers we
        actually want to keep. Clearing the aromatic-bond stereo first
        keeps the exocyclic ones intact.
        """
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return
        for bond in mol.GetBonds():
            if bond.GetIsAromatic() and bond.GetStereo() != Chem.BondStereo.STEREONONE:
                bond.SetStereo(Chem.BondStereo.STEREONONE)


# ═══════════════════════════════════════════════════════════
#  Convenience functions
# ═══════════════════════════════════════════════════════════

def build_smiles(laughs_text: str, mode: str = 'stereo') -> str:
    tree = build_tree(laughs_text)
    return SmilesBuilder(tree, mode=mode).build()
