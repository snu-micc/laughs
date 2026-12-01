import itertools
import re
from typing import List, Optional, Dict, Tuple
from rdkit import Chem
from .structures import FragmentSystem
from .patterns import to_child_name, to_parent_name, charge_token, template_charged_atoms, TEMPLATE_CHARGED_FRAGMENTS, FOLD_WORDS, SYMMETRIC_LINKERS, MULTI_PORT_FUNCTIONAL_GROUPS, IMPLICIT_DOUBLE_BOND, IMPLICIT_TRIPLE_BOND
from .utils import strip_suffix


# A child clause whose `at` anchor carries atom annotations, e.g.
# `at C1 charge-1 methyl1` or `at C1 mass13 radical1 methyl1`.
#
# The single-child shortcut further down drops a redundant `at C<n>` prefix so
# `at C1 methyl1` renders as plain `methyl1`. It does that by keeping
# everything after the second token, which is right only when nothing but the
# fragment name follows. With annotations in between, the anchor goes and they
# are left dangling — `charge-1 methyl1` — a shape nothing else in the notation
# produces. Matching here keeps the parens and the anchor for those.
_AT_CLAUSE_ANNOTATION_RE = re.compile(
    r'^at [A-Z][a-z]?\d*\s+(?:charge[+-]\d+|mass\d+|radical\d+|_[RSEZrs]\b)'
)

# A CARBON anchor: `at C`, `at C1`, `at C12`. The lookahead is what keeps it
# off the two-letter elements that merely begin with C — Ca, Cd, Ce, Cf, Cl,
# Cm, Cn, Co, Cr, Cs, Cu. A plain `startswith("at C")` test let all of those
# through, which is why `ClCl` came out as `chloro chloro` with its anchor
# stripped while `FF`, `BrBr` and `II` kept theirs.
_AT_CARBON_ANCHOR_RE = re.compile(r'^at C\d*(?=\s|$)')


def _has_diverse_port_types(frag_smiles: str) -> bool:
    """Check if fragment has multiple non-O element types among heavy atoms.

    Returns True for fragments like amide (N, C) where position matters,
    False for carbonyl (C only, O excluded), sulfonyl (S only), etc.
    """
    mol = Chem.MolFromSmiles(frag_smiles, sanitize=False)
    if mol is None:
        return False
    non_o_elements = set()
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum > 1 and anum != 8:  # exclude H, dummy, and O
            non_o_elements.add(anum)
    return len(non_o_elements) > 1


class LAUGHSWriter:
    # Single-atom molecule names handled by `_try_single_atom`. Fold and
    # symmetric-linker patterns no longer need their own special cases —
    # the general bare-fold rule in `_write_node` produces the same compact
    # output once root selection picks the central node (via the T1.5 degree
    # tiebreaker in `FragmentSystem._build_tree`).
    SINGLE_ATOM_NAMES = {
        'methane',           # CH4
        'ammonia',           # NH3
        'water',             # H2O
        'hydrogen sulfide',  # H2S
        'phosphine',         # PH3
    }

    # Fragment base names whose template already encodes the atom's isotope
    # in the name itself. For these, the writer must NOT re-emit a mass<N>
    # annotation — the decoder rebuilds the isotope from the template.
    _ISOTOPE_IMPLICIT_FRAGMENTS = {
        'deuterium',  # [2H]
        'tritium',    # [3H]
    }

    # Fragment base names whose template already carries an unpaired
    # electron in the name itself. Suppresses radical<N> double-emission.
    _RADICAL_IMPLICIT_FRAGMENTS = {
        'oxyl',  # R-O•
    }

    # `-ylidene` name -> the `-yl` name for the same fragment.
    #
    # A `-ylidene` name says the fragment hangs off its parent by the double
    # bond, which is why IMPLICIT_DOUBLE_BOND lets it drop the `double` token.
    # When the double bond runs to a CHILD instead — or the fragment is the
    # root and so has no parent bond at all — that claim does not hold, and
    # the `-yl` name is the one that describes the parent bond. The `double`
    # then sits in the child's clause, the same shape every other fragment
    # already uses:
    #
    #     methyl3 ( carboxylic ) ( methyl1 ) ( double cyclopentyl )
    #     cyclohexane                       ( double cyclohexyl )
    #
    # Each pair shares one decoder template, so the rebuilt molecule is
    # identical either way and the H count follows from the bonds. Only the
    # name changes, keeping `-yl` to mean "single bond to the parent"
    # everywhere it appears.
    _YLIDENE_TO_YL = {
        'methylidene1': 'methyl1',
        'methylidene2': 'methyl2',
        'methylidene3': 'methyl3',
        'ethenylidene': 'ethenyl',
    }

    # Two-carbon unsaturated fragments. With only two atoms there is exactly
    # one bond between them, so `( at C1 - C2 double )` names the only bond the
    # fragment has and says nothing the name did not — and the decoder
    # templates (`C=C`, `C#C`) already carry it. The clause is dropped; any
    # E/Z rides after the fragment name instead, the slot the parent-bond rule
    # already uses (`ethenyl _E`).
    #
    # Three carbons and up keep the clause: `butene` really can be C1-C2 or
    # C2-C3 depending on the molecule and where the locants start.
    _TWO_ATOM_UNSATURATED = {'ethenyl', 'ethynyl', 'ethenylidene'}

    # Fragment base names whose template already encodes the charge in the
    # name itself. For these, the writer must NOT re-emit a cation/anion
    # annotation — the decoder rebuilds the charge from the template.
    _CHARGE_IMPLICIT_FRAGMENTS = {
        # Cations (heterocycles)
        'pyridinium', 'pyrylium', 'thiopyrylium',
        # Anions (oxoacids)
        'sulfonate', 'carboxylate', 'nitrate',
        # every azide form bakes its charges into the template
        'azide', 'azido', 'azide_ion',
        # Simple anionic substituents
        'oxido', 'sulfido', 'oxide', 'sulfide',
        # Ammonium series + iminium
        'ammonium', 'ammonium1', 'ammonium2', 'ammonium3', 'ammonium4',
        'iminium',
        # Onium cations
        'oxonium', 'sulfonium', 'phosphonium', 'iodonium', 'diazonium',
        # N=N=X linear cumulenes (zwitterion overall neutral but with charges)
        'azide', 'diazo',
        # `nitro` is deliberately absent: its template charges are the DEFAULT
        # its atoms are compared against (see `template_charged_atoms`), so a
        # protonated one can say `charge+0` on the oxygen.
        # Isocyanide [N+]#[C-] — template encodes both formal charges
        'isocyano',
        # Counter ions (Tier 1+2). Metals are absent on purpose: they are
        # named by element now (`magnesium`, `iron`, …) and an element name
        # says nothing about oxidation state, so their charge always travels
        # as a separate `charge<±N>` annotation.
        'chloride', 'bromide', 'iodide', 'fluoride', 'hydroxide',
        'hexafluorophosphate', 'tetrafluoroborate', 'triflate', 'proton', 'hydride',
    }

    @staticmethod
    def _charge_token(charge: int) -> str:
        """Render a signed integer charge as a LAUGHS ``charge<±N>`` token.

        Sign and magnitude are always explicit. A zero renders as `charge+0`,
        which only reaches the output for template-charged fragments — every
        other caller stops before this when there is nothing to say.
        """
        return charge_token(charge, explicit_zero=True)

    @staticmethod
    def _isotope_token(mass) -> str:
        """Render an isotope mass number as a LAUGHS ``mass<N>`` token.

        Returns '' for falsy values (None / 0)."""
        if not mass:
            return ''
        return f"mass{int(mass)}"

    @staticmethod
    def _radical_token(n) -> str:
        """Render a radical (unpaired electron) count as ``radical<N>``.

        Returns '' for falsy values (None / 0). Magnitude always explicit
        (radical1 for the typical mono-radical)."""
        if not n:
            return ''
        return f"radical{int(n)}"

    def __init__(self, fragment_system: FragmentSystem, mode: str = 'stereo'):
        self.fs = fragment_system
        self.mode = mode
        self._allow_raw_fallback = True
        # Tracks atoms whose stereo descriptor has already been emitted, so
        # subsequent mentions don't repeat it (first-mention rule).
        # Keys: (fragment_name, local_atom_idx).
        self._stereo_emitted: set = set()
        # Tracks bonds whose stereo has already been emitted.
        # Keys: (fragment_name, lo_atom_idx, hi_atom_idx) for in-fragment
        # bonds, or (parent_name, child_name, parent_idx, child_idx) for
        # inter-fragment bonds.
        self._bond_stereo_emitted: set = set()
        # Tracks atoms whose cation/anion descriptor has already been
        # emitted, so each charge is described exactly once
        # (first-mention rule). Keys: (fragment_name, local_atom_idx).
        self._charge_emitted: set = set()
        # Tracks atoms whose mass<N> descriptor has already been emitted.
        # Same first-mention rule as charge / stereo.
        self._isotope_emitted: set = set()
        # Tracks atoms whose radical<N> descriptor has already been
        # emitted. Same first-mention rule.
        self._radical_emitted: set = set()

    # ── Stereo helpers (active only in mode='stereo') ────────────────

    def _consume_atom_stereo(self, frag_name: str,
                             atom_idx: int) -> Optional[str]:
        """Return 'R'/'S' for the atom on FIRST mention, else None.

        Uses the ORIGINAL-molecule CIP code (cached on FragmentSystem at
        construction time) keyed by the local→orig mapping each FragmentNode
        builds from atom-map nums. This avoids the fragment-local vs whole-
        molecule CIP mismatch that breaks decoder round-trip when dummy
        substituents shift priority ordering.
        """
        if self.mode != 'stereo':
            return None
        key = (frag_name, atom_idx)
        if key in self._stereo_emitted:
            return None
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None:
            return None
        orig_idx = frag_node._local_to_orig.get(atom_idx)
        if orig_idx is None:
            return None
        code = self.fs._original_cip.get(orig_idx)
        # Accept any IUPAC CIP designation: uppercase R/S for genuine
        # AND meso-like stereocentres (the encoder now emits the same
        # NEW-CIP letter for both — the decoder reconstructs the right
        # chiral tag via CIP exact matching), or lowercase r/s for
        # pseudo-asymmetric centres.
        if code not in ('R', 'S', 'r', 's'):
            return None
        self._stereo_emitted.add(key)
        return code

    def _consume_atom_radical(self, frag_name: str,
                               atom_idx: int) -> Optional[int]:
        """Return the # unpaired electrons on the atom on FIRST mention,
        otherwise None. Suppressed when the owning fragment's base name
        already encodes the radical state (e.g. ``oxyl`` template has
        ``[O]•`` baked in), and for bare unattached atoms (see below)."""
        key = (frag_name, atom_idx)
        if key in self._radical_emitted:
            return None
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None:
            return None
        base = strip_suffix(frag_node.name)
        if base in self._RADICAL_IMPLICIT_FRAGMENTS:
            return None
        n = getattr(frag_node, '_original_radical', {}).get(atom_idx)
        if not n:
            return None
        if self._is_bare_atom(frag_node, atom_idx):
            return None
        self._radical_emitted.add(key)
        return int(n)

    @staticmethod
    def _is_bare_atom(frag_node, atom_idx: int) -> bool:
        """True for an atom with NO neighbours at all and no hydrogens —
        a lone `[Na]`, `[C]`, `[Xe]`, `[Fe+3]` standing as its own component.

        Every such atom is named by its element (`sodium`, `carbon`, `xenon`,
        …) and so rebuilds from a bracket-atom template, `[Na]` from `[Na]`.
        RDKit fills a bracket atom's unused valence slots with "radical"
        electrons on its own, and it fills the rebuilt atom exactly as it
        filled the source one. Emitting `radical<N>` is therefore lossless to
        drop — verified: `sodium` and `sodium ( at Na radical1 )` both decode
        to `[Na]` with rad=1.

        Worth dropping because the number is not an unpaired-electron count.
        It is the count of unfilled valence slots, which happens to match for
        Na/N/O/Cl/Zn but not for Mg (3s², 0 unpaired, RDKit says 2), Al (1 vs
        3), C (2 vs 4) or Fe (4 vs 0). Silence is honest; the figure was not.

        The hydrogen guard is what keeps this tied to element names. `[CH3]`
        is also neighbour-less, but it is a methyl radical, not an element —
        it is named `methane`, whose template rebuilds CH4, so its
        `radical1` is the only thing that makes the H count come out right.
        """
        mol = getattr(frag_node, 'mol', None)
        if mol is None:
            return False
        try:
            atom = mol.GetAtomWithIdx(atom_idx)
        except Exception:
            return False
        if atom.GetDegree() != 0:
            return False
        return atom.GetTotalNumHs() == 0

    def _build_ring_radical_dict(self, frag_name: str) -> Dict[int, int]:
        """Build ``{local_atom_idx: n_radicals}`` for a ring fragment
        honoring first-mention. Skips template-implicit fragments.

        Every other atom is claimed, attachment ports included. Placing the
        annotation inside the ring block is the preference, and the block
        writer pops what it can render; whatever it could not place comes
        back via `_unclaim_unused_ring_annotations` for the at/via edge path
        or, failing that, a standalone residual clause. Claiming everything
        is what makes the preference hold for all four block shapes —
        ``ring``, ``fused``, ``bridged``, ``spiro`` — without the caller
        having to predict which of them will render the atom."""
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None or frag_node.mol is None:
            return {}
        base = strip_suffix(frag_node.name)
        if base in self._RADICAL_IMPLICIT_FRAGMENTS:
            return {}

        attachment_atoms: set = set()
        if self.fs.tree.has_node(frag_name):
            for _parent, child in self.fs.tree.out_edges(frag_name):
                edge_data = self.fs.tree.edges[frag_name, child]
                source_conn = edge_data.get('source_connection') or {}
                idx = source_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)
            for parent, _child in self.fs.tree.in_edges(frag_name):
                edge_data = self.fs.tree.edges[parent, frag_name]
                target_conn = edge_data.get('target_connection') or {}
                idx = target_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)

        result: Dict[int, int] = {}
        original = getattr(frag_node, '_original_radical', {})
        for local_idx, n in original.items():
            if not n:
                continue
            key = (frag_name, local_idx)
            if key in self._radical_emitted:
                continue
            self._radical_emitted.add(key)
            result[local_idx] = int(n)
        return result

    def _consume_atom_isotope(self, frag_name: str,
                               atom_idx: int) -> Optional[int]:
        """Return the mass number on the atom on FIRST mention, otherwise
        None. Suppressed when the owning fragment's base name already
        encodes the isotope (``deuterium``/``tritium``)."""
        key = (frag_name, atom_idx)
        if key in self._isotope_emitted:
            return None
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None:
            return None
        base = strip_suffix(frag_node.name)
        if base in self._ISOTOPE_IMPLICIT_FRAGMENTS:
            return None
        mass = getattr(frag_node, '_original_isotope', {}).get(atom_idx)
        if not mass:
            return None
        self._isotope_emitted.add(key)
        return int(mass)

    # Anchor of a formatted clause: `( at C3 - C4 double )` → ('C', 3).
    # A two-atom anchor sorts on the FIRST atom, which is where the clause
    # starts reading.
    _CLAUSE_ANCHOR_RE = re.compile(r'^\(\s*at\s+([A-Z][a-z]?)(\d+)\b')

    @classmethod
    def _order_by_locant(cls, clauses: List[str]) -> List[str]:
        """Put a fragment's sibling clauses in locant order.

        The three kinds of clause are built by separate passes — internal
        bonds, residual atom annotations, then children — and concatenating
        the passes made the CATEGORY the primary sort key, so a stereo or
        charge clause on a high-numbered atom came out ahead of a substituent
        on a low-numbered one (`( at C3 _S ) ( at C2 oxo )`). The reader has
        no way to guess that boundary; the locants are the only order the
        notation shows.

        Clauses without a numbered anchor (`( ether methyl1 )`, fold forms)
        hold their slots — only the numbered ones are rearranged, among the
        positions they already occupy — so this reorders and never reshuffles
        what it does not understand.
        """
        slots = [i for i, c in enumerate(clauses)
                 if cls._CLAUSE_ANCHOR_RE.match(c)]
        if len(slots) < 2:
            return clauses
        ordered = sorted(
            (clauses[i] for i in slots),
            key=lambda c: (int(cls._CLAUSE_ANCHOR_RE.match(c).group(2)),
                           cls._CLAUSE_ANCHOR_RE.match(c).group(1)))
        out = list(clauses)
        for slot, clause in zip(slots, ordered):
            out[slot] = clause
        return out

    def _build_residual_atom_clauses(self, frag_name: str) -> List[str]:
        """For atoms in this fragment that still have unconsumed isotope /
        radical / charge / stereo annotations after the edge/ring emission
        paths have run, emit standalone
        ``(at <locant> mass<N> radical<R> cation<M> _R|_S)`` clauses so
        the decoder can apply them.

        Skips template-implicit fragments. Ring fragments DO run through
        here: the ring writer handles its own atoms via the per-atom dicts
        only when it renders an explicit `ring { … }` block, and hands back
        whatever it could not place (see
        `_unclaim_unused_ring_annotations`) — those land here.

        Stereo coverage is essential for functional-group fragments whose
        central atom is itself a stereocenter (e.g. chiral phosphate
        ester `CCO[P@@](=O)(...)`): no child connects "via P", so the
        edge-emission path never asks about P's chirality, and without
        this residual path the `_S` would be silently dropped.
        """
        out: List[str] = []
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None or frag_node.mol is None:
            return out
        # Ring fragments emitted via the explicit `ring { ... }` / fused
        # writer claim their per-atom isotope / charge / radical / stereo
        # through `_build_ring_*_dict`, which marks them as consumed in
        # the same `_isotope_emitted` / `_charge_emitted` / ... tracking
        # sets that the residual path consults. So this method runs for
        # ring fragments too — but is a no-op when the per-dict path has
        # already consumed everything. The point of running it is the
        # OTHER ring case: when the writer falls into the compact-name
        # branch (e.g. root `benzene` or child `phenyl via C1`) instead
        # of the explicit ring path, no per-dict consumption happens and
        # the residual path is the only opportunity to emit per-atom
        # annotations on the ring's interior atoms (e.g. uniformly
        # 14C-labelled benzene `[14c]1[14cH][14cH][14cH][14cH][14cH]1`).
        # Make sure per-atom locants are computed so the multi-port /
        # same-element-multi-annotation fallback in
        # `_compute_locants_impl` can assign sequential numbers (e.g.
        # `N1`/`N2` on carbodiimide dianion `[N-]=C=[N-]`). Calling
        # `compute_locants` is idempotent and harmless even on
        # fragments where it would otherwise stay a no-op.
        # Flag template-charged atoms FIRST: `compute_locants` reads the flag
        # when handing out per-element locants.
        template_charged = self._mark_template_charged_atoms(frag_node)
        try:
            frag_node.compute_locants()
        except Exception:
            pass

        original_iso = getattr(frag_node, '_original_isotope', {}) or {}
        original_rad = getattr(frag_node, '_original_radical', {}) or {}
        original_chg = getattr(frag_node, '_original_charge', {}) or {}
        # Local-atom-idx → CIP code for any atom in this fragment whose
        # original-mol counterpart has a recorded CIP. Only meaningful in
        # stereo mode; non-stereo encoding never populates this anyway.
        atoms_with_stereo: Dict[int, str] = {}
        if self.mode == 'stereo' and getattr(frag_node, '_local_to_orig', None):
            for local_idx, orig_idx in frag_node._local_to_orig.items():
                cip = self.fs._original_cip.get(orig_idx)
                if cip in ('R', 'S', 'r', 's'):
                    atoms_with_stereo[local_idx] = cip

        if (not original_iso and not original_rad and not original_chg
                and not atoms_with_stereo and not template_charged):
            return out

        candidate_atoms = sorted(
            set(original_iso.keys())
            | set(original_rad.keys())
            | set(original_chg.keys())
            | set(atoms_with_stereo.keys())
            | template_charged
        )
        for local_idx in candidate_atoms:
            iso = self._consume_atom_isotope(frag_name, local_idx)
            rad = self._consume_atom_radical(frag_name, local_idx)
            chg = self._consume_atom_charge(frag_name, local_idx)
            ster = self._consume_atom_stereo(frag_name, local_idx)
            if iso is None and rad is None and chg is None and ster is None:
                continue
            port = self._get_port_notation(frag_name, local_idx)
            tokens = [f"at {port}"]
            if iso is not None:
                tokens.append(self._isotope_token(iso))
            if chg is not None:
                tokens.append(self._charge_token(chg))
            if rad is not None:
                tokens.append(self._radical_token(rad))
            if ster is not None:
                tokens.append(f"_{ster}")
            out.append(f"( {' '.join(tokens)} )")
        return out

    def _build_ring_isotope_dict(self, frag_name: str) -> Dict[int, int]:
        """Build ``{local_atom_idx: mass}`` for a ring fragment honoring
        first-mention. Skips template-implicit fragments; attachment ports
        are claimed like any other atom — see `_build_ring_radical_dict`.
        """
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None or frag_node.mol is None:
            return {}
        base = strip_suffix(frag_node.name)
        if base in self._ISOTOPE_IMPLICIT_FRAGMENTS:
            return {}

        attachment_atoms: set = set()
        if self.fs.tree.has_node(frag_name):
            for _parent, child in self.fs.tree.out_edges(frag_name):
                edge_data = self.fs.tree.edges[frag_name, child]
                source_conn = edge_data.get('source_connection') or {}
                idx = source_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)
            for parent, _child in self.fs.tree.in_edges(frag_name):
                edge_data = self.fs.tree.edges[parent, frag_name]
                target_conn = edge_data.get('target_connection') or {}
                idx = target_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)

        result: Dict[int, int] = {}
        original = getattr(frag_node, '_original_isotope', {})
        for local_idx, mass in original.items():
            if not mass:
                continue
            key = (frag_name, local_idx)
            if key in self._isotope_emitted:
                continue
            self._isotope_emitted.add(key)
            result[local_idx] = int(mass)
        return result

    def _consume_atom_charge(self, frag_name: str,
                              atom_idx: int) -> Optional[int]:
        """Return the signed formal charge on the atom on FIRST mention,
        otherwise None.

        Charge is suppressed entirely when the owning fragment's base name
        already encodes the charge in the template (e.g. ``ammonium``,
        ``sulfonate``, ``pyridinium``). For those, the decoder reproduces
        the charge from the template and a duplicate token would double up.

        Always active (charges are part of chemistry, not stereo) — does
        not depend on ``self.mode``.
        """
        key = (frag_name, atom_idx)
        if key in self._charge_emitted:
            return None
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None:
            return None
        base = strip_suffix(frag_node.name)
        if base in self._CHARGE_IMPLICIT_FRAGMENTS:
            # Suppress: the template name fully describes the charge.
            return None
        charge = int(getattr(frag_node, '_original_charge', {}).get(atom_idx) or 0)
        default = self._template_atom_charge(frag_node, atom_idx)
        if charge == default:
            # Nothing to say: the decoder's template already builds it this way.
            return None
        self._charge_emitted.add(key)
        return charge

    def _mark_template_charged_atoms(self, frag_node) -> set:
        """Atoms this fragment's decoder template builds already charged."""
        return set(template_charged_atoms(frag_node.name, frag_node.mol))

    def _template_atom_charge(self, frag_node, atom_idx: int) -> int:
        """Charge the decoder template gives this atom before annotations."""
        return template_charged_atoms(
            frag_node.name, frag_node.mol).get(atom_idx, 0)

    def _build_ring_charge_dict(self, frag_name: str) -> Dict[int, int]:
        """Build ``{local_atom_idx: signed_charge}`` for a ring fragment
        honoring first-mention. Returns an empty dict when the fragment
        has no charges OR its template already encodes them (see
        ``_CHARGE_IMPLICIT_FRAGMENTS``).

        Attachment ports are claimed like any other atom, so the ring block
        gets first refusal on the annotation and the ``attach_charge`` /
        ``via_charge`` edge path only sees what the block could not render —
        see `_build_ring_radical_dict`.
        """
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None or frag_node.mol is None:
            return {}
        base = strip_suffix(frag_node.name)
        if base in self._CHARGE_IMPLICIT_FRAGMENTS:
            return {}

        attachment_atoms: set = set()
        if self.fs.tree.has_node(frag_name):
            for _parent, child in self.fs.tree.out_edges(frag_name):
                edge_data = self.fs.tree.edges[frag_name, child]
                source_conn = edge_data.get('source_connection') or {}
                idx = source_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)
            for parent, _child in self.fs.tree.in_edges(frag_name):
                edge_data = self.fs.tree.edges[parent, frag_name]
                target_conn = edge_data.get('target_connection') or {}
                idx = target_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)

        result: Dict[int, int] = {}
        original = getattr(frag_node, '_original_charge', {})
        for local_idx, charge in original.items():
            if charge == 0:
                continue
            key = (frag_name, local_idx)
            if key in self._charge_emitted:
                continue
            self._charge_emitted.add(key)
            result[local_idx] = int(charge)
        return result

    def _consume_fragment_internal_stereo(self, frag_name: str) -> Optional[str]:
        """Return 'E'/'Z' for a fragment's internal double bond between two
        real atoms, else None. Used for implicit-double-bond fragments like
        ``imine`` where the C=N is inside the fragment (not the inter-edge).
        First-mention enforced per (frag_name, lo, hi).
        """
        if self.mode != 'stereo':
            return None
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None or frag_node.mol is None:
            return None
        for bond in frag_node.mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            pa = frag_node.mol.GetAtomWithIdx(a)
            pb = frag_node.mol.GetAtomWithIdx(b)
            if pa.GetAtomicNum() == 0 or pb.GetAtomicNum() == 0:
                continue
            oa = frag_node._local_to_orig.get(a)
            ob = frag_node._local_to_orig.get(b)
            if oa is None or ob is None:
                continue
            orig_key = tuple(sorted((oa, ob)))
            ez = self.fs._original_bond_stereo.get(orig_key)
            if ez not in ('E', 'Z'):
                continue
            lo, hi = sorted((a, b))
            emit_key = (frag_name, lo, hi)
            if emit_key in self._bond_stereo_emitted:
                continue
            self._bond_stereo_emitted.add(emit_key)
            return ez
        return None

    def _unclaim_unused_ring_stereo(
        self, frag_name: str, ring_atom_stereo: Dict[int, str]
    ) -> None:
        """Restore first-mention rights for atoms whose stereo was claimed
        by `_build_ring_stereo_dicts` but never popped by the ring writer.

        The ring writer pops `ring_atom_stereo[idx]` whenever it actually
        emits the stereo token inline. Atoms left in the dict after the
        write call are atoms whose inline locant never appeared in any
        rendered ring block — for those, the `attach_stereo` path on the
        child edge must remain available to emit the stereo. Without this
        unclaim, the atom is marked emitted but no token ever made it to
        the LAUGHS output, silently dropping chirality on round-trip.
        """
        if not ring_atom_stereo:
            return
        for local_idx in list(ring_atom_stereo.keys()):
            self._stereo_emitted.discard((frag_name, local_idx))

    def _unclaim_unused_ring_annotations(
        self,
        frag_name: str,
        ring_atom_charge: Dict[int, int],
        ring_atom_isotope: Dict[int, int],
        ring_atom_radical: Dict[int, int],
    ) -> None:
        """The isotope / radical / charge counterpart of
        `_unclaim_unused_ring_stereo`.

        Same mechanism, same reason. `_build_ring_*_dict` claims each
        annotation under the first-mention rule, and the ring writer pops the
        ones it renders inline. Anything still in a dict afterwards belongs to
        an atom that never got an atom-token slot — which happens whenever the
        ring it lives in is rendered as a compact pattern name (`cyclopentane`,
        `piperidine`, …) instead of an explicit `ring { … }` block. Those names
        have nowhere to hang an annotation.

        Handing first-mention rights back lets the edge paths (`at`/`via`) or,
        failing those, `_build_residual_atom_clauses` emit the annotation as a
        standalone `( at C1 radical1 charge-1 )` clause. Without this the atom
        is marked emitted while no token ever reaches the output, so
        `[C-]1CCCC1` encoded to a bare `cyclopentane` and came back as plain
        cyclopentane — the charge gone with no error raised anywhere.
        """
        for local_idx in list(ring_atom_charge or {}):
            self._charge_emitted.discard((frag_name, local_idx))
        for local_idx in list(ring_atom_isotope or {}):
            self._isotope_emitted.discard((frag_name, local_idx))
        for local_idx in list(ring_atom_radical or {}):
            self._radical_emitted.discard((frag_name, local_idx))

    @staticmethod
    def _collect_inline_ring_atoms(frag_node) -> set:
        """Return the set of local atom indices that the ring writer
        renders inline in a non-root block (fused / bridged / spiro).

        Atoms in the root ring are reached only through the compact
        pattern name (``cyclohexane``, ``benzene``, …) which has no
        atom-token slots. Atoms in any non-root ring DO appear in an
        explicit ``fused {...}`` / ``bridged {...}`` / ``spiro {...}``
        block where stereo can be attached to the atom token.

        Returns an empty set when the fragment has no ring system or
        only a single (root) ring — i.e. no inline slots exist.
        """
        rs = getattr(frag_node, 'ring_system', None)
        if rs is None or not getattr(rs, 'ring_nodes', None):
            return set()
        root_rid = getattr(rs, 'root', None)
        inline: set = set()
        for rid, ring_node in rs.ring_nodes.items():
            if rid == root_rid:
                continue
            atoms = getattr(ring_node, 'atoms', None) or ()
            inline.update(atoms)
        # Spiro rings reached through SpiroInfo are non-root too.
        for spiro in getattr(rs, 'spiros', None) or ():
            for rid in (getattr(spiro, 'fused_ring_ids', None) or ()):
                ring_node = rs.ring_nodes.get(rid)
                if ring_node is not None:
                    inline.update(getattr(ring_node, 'atoms', None) or ())
            for rid in (getattr(spiro, 'bridged_ring_ids', None) or ()):
                ring_node = rs.ring_nodes.get(rid)
                if ring_node is not None:
                    inline.update(getattr(ring_node, 'atoms', None) or ())
        return inline

    def _build_ring_stereo_dicts(
        self, frag_name: str
    ) -> Tuple[Dict[int, str], Dict[Tuple[int, int], str]]:
        """Build (atom_stereo, bond_stereo) for a ring fragment, honoring
        first-mention. Atoms/bonds whose stereo has already been emitted
        elsewhere (e.g. on attachment) are omitted from the returned dicts.
        Returns ({}, {}) when not in stereo mode.

        Skips an attachment-point atom only when it has NO inline ring slot
        — that is, when the atom appears only in the root ring (which is
        rendered as a compact pattern name without atom listing, e.g.
        ``cyclohexane``). For attachment atoms that ALSO appear in a non-
        root ring block (``fused {...}``, ``bridged {...}``, ``spiro {...}``),
        the inline slot is the FIRST literal occurrence of the locant in
        the LAUGHS output, so we claim the stereo here and let the
        attach-stereo path skip it later (via the first-mention guard in
        ``_consume_atom_stereo``). Without this, atoms like the bridgehead
        C1 of a fused-ring scaffold get their ``_R``/``_S`` rendered later
        in ``( at C1 _R … )`` instead of inline in ``fused { C1 _R … }``
        — producing the inconsistency where ring-only atoms (C2) carry
        stereo inside the block but bridgehead/attachment atoms (C1)
        carry it outside.
        """
        if self.mode != 'stereo':
            return {}, {}
        frag_node = self.fs.get_node(frag_name)
        if frag_node is None or frag_node.mol is None:
            return {}, {}

        attachment_atoms: set = set()
        if self.fs.tree.has_node(frag_name):
            # Out-edges: atoms where children attach (handled by attach_stereo
            # when writing each child).
            for _parent, child in self.fs.tree.out_edges(frag_name):
                edge_data = self.fs.tree.edges[frag_name, child]
                source_conn = edge_data.get('source_connection') or {}
                idx = source_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)
            # In-edge: this fragment's own via-port to its parent (handled by
            # via_stereo when the parent writes this fragment as a child).
            for parent, _child in self.fs.tree.in_edges(frag_name):
                edge_data = self.fs.tree.edges[parent, frag_name]
                target_conn = edge_data.get('target_connection') or {}
                idx = target_conn.get('local_atom_idx')
                if idx is not None:
                    attachment_atoms.add(idx)

        # Atoms that the ring system renders inline in a non-root block
        # (fused / bridged / spiro). An attachment atom in this set is
        # safe to claim — its stereo will be emitted in the ring block.
        inline_ring_atoms = self._collect_inline_ring_atoms(frag_node)

        atom_stereo: Dict[int, str] = {}
        for atom in frag_node.mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                continue
            local_idx = atom.GetIdx()
            if local_idx in attachment_atoms and local_idx not in inline_ring_atoms:
                continue
            code = self._consume_atom_stereo(frag_name, local_idx)
            if code:
                atom_stereo[local_idx] = code

        bond_stereo: Dict[Tuple[int, int], str] = {}
        for bond in frag_node.mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            pa = frag_node.mol.GetAtomWithIdx(a)
            pb = frag_node.mol.GetAtomWithIdx(b)
            if pa.GetAtomicNum() == 0 or pb.GetAtomicNum() == 0:
                continue
            oa = frag_node._local_to_orig.get(a)
            ob = frag_node._local_to_orig.get(b)
            if oa is None or ob is None:
                continue
            orig_key = tuple(sorted((oa, ob)))
            ez = self.fs._original_bond_stereo.get(orig_key)
            if ez not in ('E', 'Z'):
                continue
            bond_key_local = tuple(sorted((a, b)))
            emit_key = (frag_name, bond_key_local[0], bond_key_local[1])
            if emit_key in self._bond_stereo_emitted:
                continue
            self._bond_stereo_emitted.add(emit_key)
            bond_stereo[bond_key_local] = ez

        return atom_stereo, bond_stereo

    def _consume_inter_bond_stereo(self, parent_name: str, child_name: str,
                                   parent_atom_idx: int,
                                   child_atom_idx: int) -> Optional[str]:
        """Return 'E'/'Z' for the inter-fragment double bond, else None.

        Looks up the bond in the ORIGINAL molecule by translating both ends
        (parent's atom + child's atom) to their original atom indices. If
        the parent-side port is a DUMMY (no _local_to_orig entry, common for
        functional-group fragments like ``imino`` where the C is just a
        port), recover the original-mol parent atom by walking from the
        child's real atom in the original molecule.
        """
        if self.mode != 'stereo':
            return None
        key = (parent_name, child_name, parent_atom_idx, child_atom_idx)
        if key in self._bond_stereo_emitted:
            return None
        parent_node = self.fs.get_node(parent_name)
        child_node = self.fs.get_node(child_name)
        if parent_node is None or child_node is None:
            return None
        po = parent_node._local_to_orig.get(parent_atom_idx)
        co = child_node._local_to_orig.get(child_atom_idx)
        if co is None:
            return None
        if po is None:
            # Parent atom is a dummy port. Recover real parent atom by
            # finding co's neighbor in the original mol that belongs to the
            # parent's real-atom set.
            orig_mol = getattr(self.fs, '_original_mol', None)
            if orig_mol is None:
                return None
            parent_orig_set = set(parent_node._local_to_orig.values())
            candidates = [
                n.GetIdx() for n in orig_mol.GetAtomWithIdx(co).GetNeighbors()
                if n.GetIdx() in parent_orig_set
            ]
            if len(candidates) != 1:
                return None
            po = candidates[0]
        orig_key = tuple(sorted((po, co)))
        ez = self.fs._original_bond_stereo.get(orig_key)
        if ez not in ('E', 'Z'):
            return None
        self._bond_stereo_emitted.add(key)
        return ez

    @staticmethod
    def _is_terminal_imino_node(frag_node) -> bool:
        return strip_suffix(frag_node.name) == "imino" and frag_node.n_connections == 1

    @staticmethod
    def _normalize_raw_fragment_display(raw: str, strip_decorators: bool = True) -> str:
        raw = (raw or "").strip()
        if not raw:
            return raw

        # Strip atom map nums (`[C:5]` → `[C]`, `[NH4+:2]` → `[NH4+]`) used
        # internally for local→orig tracking in stereo mode. These are not
        # part of the chemistry and must not leak into the LAUGHS output.
        raw = re.sub(r':(\d+)\]', ']', raw)

        # Strip charge / isotope from atom brackets. The writer separately
        # emits `charge<±N>` / `mass<N>` tokens via the at/via
        # decorator path (sourced from `_original_charge` / `_original_isotope`
        # on the fragment node), so leaving the same info inside the raw
        # SMILES double-applies it on roundtrip — e.g. azoxy `[N+]=[N]` plus
        # `at N2 charge+1` decoded to `[N+]=[N+]` instead of `[N+]=N`. Keep
        # H counts intact (those are baked into the SMILES and have no
        # separate annotation path).
        #
        # `strip_decorators=False` disables this for whole-molecule B2
        # fallback (LAUGHS is the bare `smiles { ... }` block, no
        # at/via decorator clauses): there is no separate cation/anion
        # emission to double up against, so stripping the charges would
        # silently drop them from the round-trip (e.g. quaternary
        # ammonium `[N+]` decoded as neutral `[N]` → over-valent).
        if strip_decorators:
            def _strip_atom_decorators(match: 're.Match') -> str:
                content = match.group(1)
                # Drop trailing formal charge: `+`, `-`, `++`, `--`, `+2`, `-3`...
                content = re.sub(r'[+\-]+\d*$', '', content)
                # Drop leading isotope digits: `13C`, `2H`, `235U`...
                content = re.sub(r'^\d+', '', content)
                return f'[{content}]'

            raw = re.sub(r'\[([^\[\]]+)\]', _strip_atom_decorators, raw)

        # Raw fragments carry `[*]` placeholder dummies that the
        # fragmenter inserted in place of the bonds the writer cut.
        # Strip them — the decoder identifies splice atoms from the
        # LAUGHS connection clauses (`via Xn` for the parent edge and
        # each child's `at Xn`) and clears NoImplicit on those atoms
        # before sanitization, so RDKit fills the missing H to keep
        # the fragment valence-clean even without an explicit dummy.
        raw = re.sub(r'\[(?:\d+\*|\*)\]', '', raw)

        # Dummy removal can also leave orphan bond-only branches like "(=)".
        # Drop those before collapsing empty parentheses.
        raw = re.sub(r'\(\s*[=#]+\s*\)', '', raw)

        # Dummy removal can leave empty branches like "[Sn]()()"; collapse
        # those so the display keeps only the actual atom label.
        while '()' in raw:
            raw = raw.replace('()', '')

        # Remove outer parentheses used for grouping: "( N )" -> "N"
        if raw.startswith('(') and raw.endswith(')'):
            raw = raw[1:-1].strip()

        # Strip leading/trailing bond markers (#, =) when not bracketed.
        # This keeps "[Pd]" intact while turning "=#P" / "P#" into "P".
        if not (raw.startswith('[') and raw.endswith(']')):
            raw = raw.lstrip('=#').rstrip('=#').strip()

        return raw

    @staticmethod
    def _apply_parse_order_locants(frag_node):
        """Replace ``frag_node._atom_locants`` with parse-order locants
        (1, 2, 3, ... in the order real atoms appear in the fragment
        SMILES, skipping `[*]` dummies). Used when the writer falls
        back to `smiles { ... }` emission for this fragment — the
        decoder assigns sequential parse-order locants to the raw
        atoms, so the writer must use the same convention for
        `via Xn` / `at Xn` clauses targeting this fragment. The
        fragment's `_atom_locants` (computed by RingFragmentNode's
        graph-aware numbering) is meaningless for raw emission and
        would emit locant numbers that mismatch the rebuilt mol.
        """
        if frag_node.mol is None:
            return
        parse_order = {}
        locant = 1
        for atom in frag_node.mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                continue
            parse_order[atom.GetIdx()] = locant
            locant += 1
        frag_node._atom_locants = parse_order

    @staticmethod
    def _imido_to_amine_base(frag_node) -> str:
        """Fallback name for an imido nitrogen whose parent bond is not double.

        `imido` is the `-ylidene`-style name for nitrogen: it says the N hangs
        off its parent by the double bond. When that is not so — the double
        bond runs to a child, or the fragment is the root — the amine series is
        the name that describes the parent bond, exactly as `methyl<N>` stands
        in for `methylidene<N>`.

        The series is indexed by heavy-neighbour count, like `methyl<N>`:
        amine1 has one attachment, amine3 has three. This used to count
        hydrogens instead, which agrees for a filled-valence nitrogen (NH2- has
        one attachment, N with no H has three) but not for an sp2 one —
        `c1ccccc1N=[Se]` has two neighbours and no H at all, and the H count
        named it `amine3`, claiming an attachment it does not have.
        """
        if frag_node.mol is None:
            return "amine3"

        for atom in frag_node.mol.GetAtoms():
            if atom.GetAtomicNum() != 7:
                continue
            heavy_neighbours = atom.GetTotalDegree() - atom.GetTotalNumHs()
            if heavy_neighbours <= 1:
                return "amine1"
            if heavy_neighbours == 2:
                return "amine2"
            return "amine3"

        return "amine3"

    def _attaches_to_parent_by_double(self, parent, node) -> bool:
        """True when the tree edge running down from `parent` to `node` is a
        double bond. False at the root, which has no such edge — a root
        fragment's double bond necessarily points at one of its children."""
        if parent is None or not self.fs.tree.has_edge(parent, node):
            return False
        return self.fs.tree.edges[parent, node].get('bond_type') == 'DOUBLE'

    def _has_dative_bond(self) -> bool:
        """True when the source molecule contains a coordinate bond.

        `->` / `<-` are the only SMILES constructs using these characters, so
        a substring test on the input is both sufficient and cheap — no extra
        parse. Checked against the ORIGINAL smiles rather than a fragment
        because the fragmenter may already have split the bond apart.
        """
        smiles = getattr(self.fs, 'smiles', '') or ''
        return '->' in smiles or '<-' in smiles

    def _should_use_global_raw_fallback(self) -> bool:
        return any(
            self._should_use_raw_ring_fallback(self.fs.get_node(node))
            for node in self.fs.tree.nodes()
        )

    def write(self) -> str:
        """Convert FragmentSystem to LAUGHS notation string."""
        if self.fs.root is None:
            return ""

        # LAUGHS has no token for a dative (coordinate) bond, and its
        # direction — which atom donates — is not recoverable from the
        # parent/child orientation of the fragment tree. Naming metals by
        # element made this visible: the fragmenter now cuts through
        # `[NH3]->[Pt]`, leaving a raw piece `<-[NH3]` whose leading bond
        # marker nothing downstream understands (it decoded as `[CH3]`).
        # Until the grammar gains a directional dative token, hand the whole
        # molecule back verbatim rather than emit something wrong.
        if self._has_dative_bond():
            raw = self._normalize_raw_fragment_display(
                self.fs.smiles, strip_decorators=False
            )
            return f"smiles {{ {raw} }}"

        # Radicals are now first-class: the writer emits `radical<N>`
        # annotations alongside isotope / charge / stereo, so we no longer
        # blanket-fall-back to raw SMILES for radical-bearing mols.
        # A molecule RDKit's CIP labeller cannot process (heavily fused
        # cages) has no obtainable IUPAC descriptors. Rather than label a
        # canonical-rank geometry as `_E`/`_Z` — which would claim CIP
        # authority the value does not have — hand the whole molecule back
        # as raw SMILES and make no stereo claim at all.
        if getattr(self.fs, '_cip_unavailable', False):
            raw = self._normalize_raw_fragment_display(
                self.fs.smiles, strip_decorators=False
            )
            return f"smiles {{ {raw} }}"

        if self._should_use_global_raw_fallback():
            # Whole-molecule fallback emits a bare `smiles { ... }` with
            # no companion at/via decorator clauses, so charges /
            # isotopes that live inside the SMILES brackets are the only
            # source of those properties at decode time. Keep them.
            raw = self._normalize_raw_fragment_display(
                self.fs.smiles, strip_decorators=False
            )
            return f"smiles {{ {raw} }}"

        # Try symmetric molecule rewrite first
        symmetric_output = self._try_symmetric_rewrite()
        if symmetric_output:
            return symmetric_output

        output = self._write_node(self.fs.root)
        root_node = self.fs.get_node(self.fs.root)
        if output.startswith('smiles { ') and getattr(root_node, 'ring_system', None) is not None:
            refined = self._try_refine_cage_stereo_output()
            if refined:
                return refined
        return output

    def _render_without_raw_fallback(self) -> str:
        previous = self._allow_raw_fallback
        self._allow_raw_fallback = False
        try:
            return self._write_node(self.fs.root)
        finally:
            self._allow_raw_fallback = previous

    def _roundtrip_smiles(self, laughs: str) -> Optional[str]:
        try:
            from ..decoder import decode_laughs
        except Exception:
            return None
        try:
            decoded = decode_laughs(laughs, mode=self.mode)
            decoded_mol = Chem.MolFromSmiles(decoded)
            original_mol = Chem.MolFromSmiles(getattr(self.fs, 'smiles', '') or '')
            if decoded_mol is None or original_mol is None:
                return None
            if Chem.MolToSmiles(decoded_mol) == Chem.MolToSmiles(original_mol):
                return decoded
        except Exception:
            return None
        return None

    def _try_refine_cage_stereo_output(self) -> Optional[str]:
        """Search a small stereo-token neighborhood for a structured output
        that round-trips on cage-like mixed-parity fragments."""
        candidate = self._render_without_raw_fallback()
        if candidate.startswith('smiles { '):
            return None

        if self._roundtrip_smiles(candidate) is not None:
            return candidate

        # Only bare `_R` / `_S` / `_r` / `_s` are valid stereo tokens â the
        # parenthesized `_(R)` form the encoder used to emit for meso-like
        # centres is no longer produced, and the tokenizer's `_STEREO_RE`
        # (`^_([RSEZrs])$`) does not accept it: `_(R)` lexes as
        # NAME('_') LPAREN NAME('R') RPAREN. Searching those variants
        # therefore burned 4^N decodes where 2^N suffices, with half the
        # tree guaranteed to fail.
        #
        # The surrounding no-word-char guards keep the pattern off
        # underscores that belong to a fragment NAME rather than a stereo
        # token — a name like `..._sulfide` would otherwise match at `_s`.
        matches = list(
            re.finditer(r'(?<![A-Za-z0-9_])_[RrSs](?![A-Za-z0-9_])', candidate)
        )
        if not matches or len(matches) > 8:
            return None

        replacement_options = []
        for match in matches:
            bare = match.group(0)[1]
            opposite = 'S' if bare in ('R', 'r') else 'R'
            replacement_options.append([f'_{bare}', f'_{opposite}'])

        identity = tuple(options[0] for options in replacement_options)
        for combo in itertools.product(*replacement_options):
            # The all-`bare` combo reproduces `candidate` verbatim, which
            # was already round-tripped above.
            if combo == identity:
                continue
            refined = candidate
            for match, replacement in zip(reversed(matches), reversed(combo)):
                refined = refined[:match.start()] + replacement + refined[match.end():]
            if self._roundtrip_smiles(refined) is not None:
                return refined
        return None

    def _try_symmetric_rewrite(self) -> Optional[str]:
        """Detect single-atom molecules (CH4, NH3, H2O, H2S, PH3).

        Folded substituent patterns and symmetric linker patterns are now
        handled directly by the general bare-fold rule in `_write_node`
        — that path produces the same compact output without a separate
        special case (e.g. CCl4 → ``methane chloro fourfold`` falls out of
        the standard fold emission when the root has exactly one terminal
        child group).
        """
        return self._try_single_atom()

    def _try_single_atom(self) -> Optional[str]:
        """Pattern 0: single-atom molecules like CH4, NH3, H2O, H2S, PH3."""
        # Must have exactly one fragment
        if self.fs.tree.number_of_nodes() != 1:
            return None

        root = self.fs.root
        root_node = self.fs.get_node(root)
        root_base = strip_suffix(root_node.name)

        # Check if this single fragment is a single-atom molecule
        if root_base in self.SINGLE_ATOM_NAMES:
            # Append isotope / radical / charge annotations on the central
            # atom so labelled variants ([13CH4] / [15NH3] / [NH4+], the
            # methyl radical [CH3]•, etc.) don't lose the annotation in
            # this fast-path.
            tokens = [root_base]
            if root_node.mol is not None:
                first_real = None
                for atom in root_node.mol.GetAtoms():
                    if atom.GetAtomicNum() != 0:
                        first_real = atom.GetIdx()
                        break
                if first_real is not None:
                    iso_val = self._consume_atom_isotope(root, first_real)
                    if iso_val:
                        tokens.append(self._isotope_token(iso_val))
                    chg_val = self._consume_atom_charge(root, first_real)
                    if chg_val is not None:
                        tokens.append(self._charge_token(chg_val))
                    rad_val = self._consume_atom_radical(root, first_real)
                    if rad_val:
                        tokens.append(self._radical_token(rad_val))
            return " ".join(tokens)

        return None

    def _get_port_notation(self, node_name: str, local_atom_idx: int) -> str:
        """
        Get element symbol and locant notation for a port.
        
        The locant is determined by the fragment type:
        - carbon_chain: sequential from parent-connected carbon (C1, C2, C3...)
        - functional_group: only for same-element ports (N1, N2 for urea)
        - ring: placeholder (sequential from parent-connected atom)
        
        Args:
            node_name: Name of the fragment node
            local_atom_idx: Local atom index of the port
            
        Returns:
            String like "C1", "N2", or just "C" if no locant needed
        """
        node = self.fs.get_node(node_name)
        if node is None:
            return "?"

        symbol, locant = node.get_port_locant(local_atom_idx)
        symbol = self._hydrogen_isotope_symbol(node, local_atom_idx, symbol)

        if locant is not None:
            return f"{symbol}{locant}"
        else:
            return symbol

    @staticmethod
    def _hydrogen_isotope_symbol(node, local_atom_idx: int, symbol: str) -> str:
        """`H` -> `D` / `T` for a deuterium / tritium port.

        The fragment is already named `deuterium` or `tritium`, so writing the
        anchor as `at H` says less than the name does and reads as though the
        two could disagree. `D` and `T` are the customary symbols and collide
        with nothing: no element has either as its symbol — the ones that start
        with those letters (Db, Ds, Dy, Ta, Tb, Tc, Te, Th, Ti, Tl, Tm, Ts) are
        all two characters. The decoder maps them straight back to hydrogen in
        `_parse_locant_str`.
        """
        if symbol != 'H':
            return symbol
        mass = 0
        mol = getattr(node, 'mol', None)
        if mol is not None:
            try:
                mass = mol.GetAtomWithIdx(local_atom_idx).GetIsotope()
            except Exception:
                mass = 0
        if not mass:
            mass = (getattr(node, '_original_isotope', {}) or {}).get(
                local_atom_idx, 0
            )
        return {2: 'D', 3: 'T'}.get(mass, symbol)

    def _get_attachment_point(self, parent: str, child: str) -> Optional[str]:
        """
        Get attachment point notation for child connecting to parent.

        Rules:
        - Symmetric linkers (ether, azo, etc.) don't need locant
        - Carbon chains with multiple carbons show locant (e.g., "at C2") since position matters
        - Single-carbon chains (methyl) don't need locant
        - Heteroatom rings always show locant (N vs C position matters)
        - All-carbon rings only show "at X" if parent has multiple unique ports

        Args:
            parent: Parent node name
            child: Child node name

        Returns:
            Attachment string like "at C1" or None if not needed
        """
        parent_node = self.fs.get_node(parent)
        if parent_node is None:
            return None

        # Symmetric linkers don't need locant notation
        parent_base = strip_suffix(parent_node.name)
        if parent_base in SYMMETRIC_LINKERS:
            return None

        if not self.fs.tree.has_edge(parent, child):
            return None

        edge_data = self.fs.tree.edges[parent, child]
        source_conn = edge_data.get('source_connection')

        if not source_conn:
            return None

        local_idx = source_conn.get('local_atom_idx', 0)

        # Carbon chains need locant only if they have multiple carbons
        if parent_node.fragment_type == 'carbon_chain':
            # Count carbon atoms (non-dummy)
            n_carbons = len(parent_node._atom_locants)
            if n_carbons > 1:
                port_notation = self._get_port_notation(parent, local_idx)
                return f"at {port_notation}"
            else:
                # Single carbon (methyl) - no locant needed
                return None

        # For ring types, check if it's a heteroatom ring
        if parent_node.fragment_type == 'ring' and parent_node.ring_system:
            # Check if ring has heteroatoms (non-carbon atoms)
            has_heteroatom = False
            for ring_node in parent_node.ring_system.ring_nodes.values():
                for symbol in ring_node.atom_symbols:
                    if symbol not in ('C', 'c'):
                        has_heteroatom = True
                        break
                if has_heteroatom:
                    break

            if has_heteroatom:
                # Heteroatom ring always needs locant (N vs C matters)
                port_notation = self._get_port_notation(parent, local_idx)
                return f"at {port_notation}"

            # Complex ring systems (fused/spiro) always need locants
            # because atom positions are structurally distinct
            if len(parent_node.ring_system.ring_nodes) > 1:
                port_notation = self._get_port_notation(parent, local_idx)
                return f"at {port_notation}"

        # For other types, check if parent has multiple unique ports
        unique_ports = set()
        for conn_info in parent_node._connection_info.values():
            unique_ports.add(conn_info['local_atom_idx'])

        # If parent has only one unique port, "at" is usually not needed.
        # Exception: fragments with diverse non-O element types (e.g., amide has N,C)
        # need "at" to clarify which atom the child connects to.
        if len(unique_ports) < 2:
            port_notation = self._get_port_notation(parent, local_idx)
            if source_conn.get('atom_symbol') not in (None, 'C'):
                return f"at {port_notation}"
            frag_smiles = self.fs.tree.nodes[parent].get('smiles', '')
            if not _has_diverse_port_types(frag_smiles):
                return None

        port_notation = self._get_port_notation(parent, local_idx)
        return f"at {port_notation}"

    @staticmethod
    def _should_use_raw_ring_fallback(frag_node) -> bool:
        """Use raw SMILES for ring systems outside the current safe LAUGHS scope.
        """
        rs = getattr(frag_node, 'ring_system', None)
        if rs is None:
            return False
        if not strip_suffix(frag_node.name).startswith('unknown'):
            return False

        unsupported_transition_metals = {
            "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
            "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
            "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        }
        for ring_node in rs.ring_nodes.values():
            mol = ring_node.mol
            for atom_idx in ring_node.atom_indices:
                atom = mol.GetAtomWithIdx(atom_idx)
                if atom.GetSymbol() not in unsupported_transition_metals:
                    continue
                # Preserve unsupported organometallic / coordination-like
                # transition metal motifs as raw SMILES rather than emitting a
                # lossy structured ring description.
                if any(bond.GetBondType().name != "SINGLE" for bond in atom.GetBonds()):
                    return True
                if atom.GetDegree() > 2:
                    return True

        # Current ring notation cannot preserve explicit hydrogens on
        # hypervalent halogen ring centers such as [IH2]. Those atoms appear
        # in a few iodane-like heterocycles and silently lose H-count during
        # decode, so keep the full local SMILES instead of emitting a lossy
        # structured ring notation.
        halogens_with_explicit_h = {"F", "Cl", "Br", "I"}
        for ring_node in rs.ring_nodes.values():
            for atom_idx in ring_node.atom_indices:
                atom = ring_node.mol.GetAtomWithIdx(atom_idx)
                if atom.GetSymbol() not in halogens_with_explicit_h:
                    continue
                if atom.GetNumExplicitHs() > 0:
                    return True

    @staticmethod
    def _should_use_explicit_ring_notation(frag_node) -> bool:
        """Prefer explicit ring notation when a compact parent name is position-unsafe.

        Compact names like ``cyclopentadiene`` are convenient, but their decoder-side
        locants come from a fixed template ordering. For substituted, non-aromatic,
        unsaturated carbocycles, the encoder's preferred locants can legitimately
        differ from that template ordering, which makes attachment positions drift
        during round-trip. In those cases, the explicit ``ring { ... }`` notation
        preserves the actual bond pattern and locant assignment unambiguously.
        """
        if getattr(frag_node, 'fragment_type', None) != 'ring':
            return False

        rs = getattr(frag_node, 'ring_system', None)
        if rs is None or len(rs.ring_nodes) != 1 or rs.bridges or rs.spiros:
            return False

        ring_node = next(iter(rs.ring_nodes.values()))
        all_carbocyclic = all(symbol == 'C' for symbol in ring_node.atom_symbols)
        if not all_carbocyclic:
            return False

        # Keep compact names for aromatic rings and saturated cycloalkanes.
        if ring_node.is_aromatic or ring_node.is_saturated:
            return False

        # Only expand when there is at least one external attachment to preserve.
        return bool(getattr(frag_node, '_connection_info', {}))
    
    def _get_via_port(self, parent: str, child: str) -> Optional[str]:
        """
        Get via notation if child connection point needs to be specified.
        
        Rules:
        - Symmetric linkers (ether, azo, etc.) don't need via
        - Carbon chains with multiple carbons always need via (position matters)
        - Heteroatom rings always need via (N vs C connection matters for locant assignment)
        - All-carbon rings need via only if they have multiple unique ports
        
        Args:
            parent: Parent node name
            child: Child node name
            
        Returns:
            Via string like "via C" or "via C1" (with locant if applicable)
        """
        child_node = self.fs.get_node(child)
        
        # Symmetric linkers don't need via notation
        child_base = strip_suffix(child_node.name)
        if child_base in SYMMETRIC_LINKERS:
            return None
        
        if not self.fs.tree.has_edge(parent, child):
            return None
        
        edge_data = self.fs.tree.edges[parent, child]
        target_conn = edge_data.get('target_connection')
        
        if not target_conn:
            return None
        
        local_idx = target_conn.get('local_atom_idx', 0)
        
        # Carbon chains need via if they have multiple carbons
        if child_node.fragment_type == 'carbon_chain':
            # Trigger locant computation
            child_node.get_locant(local_idx)
            n_carbons = len(child_node._atom_locants)
            if n_carbons > 1:
                port_notation = self._get_port_notation(child, local_idx)
                return f"via {port_notation}"
            else:
                # Single carbon (methyl) - no via needed
                return None
        
        # For ring types, check if it's a heteroatom ring or multi-ring system
        if child_node.fragment_type == 'ring' and child_node.ring_system:
            # Multi-ring systems (fused, bridged, spiro) always need via
            # because positions are not equivalent (bridgehead vs non-bridgehead)
            rs = child_node.ring_system
            is_multi_ring = (len(rs.ring_nodes) > 1 or
                             bool(rs.bridges) or
                             bool(rs.spiros))
            if is_multi_ring:
                port_notation = self._get_port_notation(child, local_idx)
                return f"via {port_notation}"

            # Check if ring has heteroatoms (non-carbon atoms)
            has_heteroatom = False
            for ring_node in rs.ring_nodes.values():
                for symbol in ring_node.atom_symbols:
                    if symbol not in ('C', 'c'):
                        has_heteroatom = True
                        break
                if has_heteroatom:
                    break
            
            if has_heteroatom:
                # Heteroatom ring always needs via (N vs C matters)
                port_notation = self._get_port_notation(child, local_idx)
                return f"via {port_notation}"
        
        # Multi-port functional groups always need via (e.g., amide can connect via C or N)
        if child_base in MULTI_PORT_FUNCTIONAL_GROUPS:
            port_notation = self._get_port_notation(child, local_idx)
            return f"via {port_notation}"

        # For other types, check if child has multiple unique ports
        unique_ports = {}
        for info in child_node._connection_info.values():
            idx = info['local_atom_idx']
            if idx not in unique_ports:
                unique_ports[idx] = info

        # Only add via if child has multiple unique ports.
        # Exception: a fragment whose atoms are numbered for reasons other
        # than ports. A `phosphate` substituent takes its bond through one
        # oxygen and so has a single port, but its other two oxygens are
        # numbered and spoken about (`at O2 charge+0`); leaving the bond
        # itself unnumbered makes the one oxygen that matters most the only
        # one the notation does not name. `nitro` is in the same set but
        # never numbers its port, so it is unaffected.
        if len(unique_ports) < 2:
            if (child_base in TEMPLATE_CHARGED_FRAGMENTS
                    and child_node._atom_locants.get(local_idx) is not None):
                return f"via {self._get_port_notation(child, local_idx)}"
            return None

        port_notation = self._get_port_notation(child, local_idx)
        return f"via {port_notation}"
    
    def _write_node(self, node: str, parent: Optional[str] = None) -> str:
        """
        Recursively write a node and its children in DFS order.
        
        Args:
            node: Fragment node name
            parent: Parent node name (for attachment point)
            
        Returns:
            LAUGHS notation for this subtree
        """
        frag_node = self.fs.get_node(node)
        base_name = strip_suffix(frag_node.name)

        # `imido` is nitrogen's `-ylidene` name, so it is subject to the same
        # test as `methylidene<N>` and `ethenylidene` below: keep it only when
        # the double bond really is the bond to the parent. The root counts as
        # "not double" — a root fragment has no parent bond at all, so its
        # double bond necessarily points at a child.
        if base_name == 'imido' and not self._attaches_to_parent_by_double(
            parent, node
        ):
            base_name = self._imido_to_amine_base(frag_node)

        use_raw_ring_fallback = self._should_use_raw_ring_fallback(frag_node) and parent is None

        if self._allow_raw_fallback and use_raw_ring_fallback:
            # Use the FRAGMENT's local smiles for child fragments (where
            # we cannot fall back to the whole-molecule smiles); the
            # whole-molecule smiles is appropriate only for root.
            if parent is None:
                # No companion at/via decorator clauses at root, so
                # charges in brackets are the only carrier and must
                # survive normalisation.
                raw = self._normalize_raw_fragment_display(
                    self.fs.smiles, strip_decorators=False
                )
            else:
                raw = self._normalize_raw_fragment_display(frag_node.smiles)
                # Switch this fragment's `_atom_locants` to parse-order
                # so the via/at clauses emitted below (and any children
                # referencing this fragment) use locant numbers that
                # match the decoder's sequential numbering of the raw
                # SMILES atoms.
                self._apply_parse_order_locants(frag_node)
            name = f"smiles {{ {raw} }}"

        elif self._should_use_explicit_ring_notation(frag_node):
            frag_node.compute_locants()
            ring_atom_stereo, ring_bond_stereo = self._build_ring_stereo_dicts(node)
            ring_atom_charge = self._build_ring_charge_dict(node)
            ring_atom_isotope = self._build_ring_isotope_dict(node)
            ring_atom_radical = self._build_ring_radical_dict(node)
            name = frag_node.ring_system.write(
                as_child=(parent is not None),
                atom_stereo=ring_atom_stereo,
                bond_stereo=ring_bond_stereo,
                atom_charge=ring_atom_charge,
                atom_isotope=ring_atom_isotope,
                atom_radical=ring_atom_radical,
            )
            self._unclaim_unused_ring_stereo(node, ring_atom_stereo)
            self._unclaim_unused_ring_annotations(
                node, ring_atom_charge, ring_atom_isotope, ring_atom_radical
            )

        # Check if this is an unknown/complex ring that needs ring{...} notation
        elif base_name.startswith('unknown') and frag_node.ring_system is not None:
            # Ensure locants are computed before ring notation so both systems
            # use the same bridgehead locants
            frag_node.compute_locants()
            ring_atom_stereo, ring_bond_stereo = self._build_ring_stereo_dicts(node)
            ring_atom_charge = self._build_ring_charge_dict(node)
            ring_atom_isotope = self._build_ring_isotope_dict(node)
            ring_atom_radical = self._build_ring_radical_dict(node)
            # Use RingSystem.write() for complex ring notation
            # Pass as_child=True if this fragment has a parent
            name = frag_node.ring_system.write(
                as_child=(parent is not None),
                atom_stereo=ring_atom_stereo,
                bond_stereo=ring_bond_stereo,
                atom_charge=ring_atom_charge,
                atom_isotope=ring_atom_isotope,
                atom_radical=ring_atom_radical,
            )
            self._unclaim_unused_ring_stereo(node, ring_atom_stereo)
            self._unclaim_unused_ring_annotations(
                node, ring_atom_charge, ring_atom_isotope, ring_atom_radical
            )
        elif base_name.startswith('unknown'):
            # Unknown fragment without ring system - show raw SMILES
            raw = self._normalize_raw_fragment_display(frag_node.smiles)
            if parent is not None:
                self._apply_parse_order_locants(frag_node)
            name = f'smiles {{ {raw} }}'
        else:
            # A `-ylidene` fragment whose double bond does not run to its
            # parent is named by its `-yl` form instead. See _YLIDENE_TO_YL.
            # The same rewrite already exists for nitrogen one step up:
            # `_imido_to_amine_base` drops `imido` for the amine series when
            # the parent bond is not double.
            yl_form = self._YLIDENE_TO_YL.get(base_name)
            if yl_form and not self._attaches_to_parent_by_double(parent, node):
                base_name = yl_form

            # Convert name based on role:
            # - Root (no parent): use parent form (pentyl -> pentane)
            # - Child (has parent): use child form (benzene -> phenyl)
            if parent is not None:
                name = to_child_name(base_name)
            else:
                name = to_parent_name(base_name)
                # Cosmetic at root: methane1..4 carry redundant valence info
                # (substituent count already implies how many H remain on the
                # central C), so display them as plain 'methane'. The decoder
                # treats both forms identically.
                if name in ('methane1', 'methane2', 'methane3', 'methane4'):
                    name = 'methane'
        
        # Build internal bonds notation for carbon chains with double/triple bonds
        internal_bond_outputs = []
        # E/Z of a two-atom fragment's only bond, which is written after the
        # fragment name because the clause that used to carry it is dropped.
        implied_bond_stereo = ''
        if frag_node.fragment_type == 'carbon_chain' and frag_node._internal_bonds:
            inv_locants = {v: k for k, v in frag_node._atom_locants.items()}
            for ib_entry in frag_node._internal_bonds:
                locant1, locant2, bond_type = ib_entry[:3]
                bond_stereo = ib_entry[3] if len(ib_entry) >= 4 else None
                # In stereo mode, prefer the ORIGINAL-mol bond stereo (the
                # fragment-local mol may have lost E/Z because the reference
                # atoms became dummies during fragmentation).
                if self.mode == 'stereo' and bond_type == 'double':
                    a1 = inv_locants.get(locant1)
                    a2 = inv_locants.get(locant2)
                    o1 = frag_node._local_to_orig.get(a1) if a1 is not None else None
                    o2 = frag_node._local_to_orig.get(a2) if a2 is not None else None
                    if o1 is not None and o2 is not None:
                        ez = self.fs._original_bond_stereo.get(tuple(sorted((o1, o2))))
                        if ez in ('E', 'Z'):
                            bond_stereo = ez
                stereo_suffix = ""
                if self.mode == 'stereo' and bond_stereo in ('E', 'Z'):
                    stereo_suffix = f" _{bond_stereo}"
                    a1, a2 = inv_locants.get(locant1), inv_locants.get(locant2)
                    if a1 is not None and a2 is not None:
                        lo, hi = sorted((a1, a2))
                        self._bond_stereo_emitted.add((node, lo, hi))
                if base_name in self._TWO_ATOM_UNSATURATED:
                    # Only one bond exists in a two-atom fragment and the
                    # template already has it, so the clause carries no
                    # information. Keep the geometry, drop the rest.
                    implied_bond_stereo = stereo_suffix
                    continue
                internal_bond_outputs.append(
                    f"( at C{locant1} - C{locant2} {bond_type}{stereo_suffix} )"
                )
        
        # Add attachment point and via if this node has a parent
        if parent is not None:
            attach = self._get_attachment_point(parent, node)
            via = self._get_via_port(parent, node)

            # Check inter-fragment bond type (double/triple)
            # Skip for fragments where bond type is implicit in the name
            inter_bond = ""
            child_base = strip_suffix(frag_node.name)
            if self.fs.tree.has_edge(parent, node):
                edge_data = self.fs.tree.edges[parent, node]
                bond_type_str = edge_data.get('bond_type', 'SINGLE')
                # An aromatic parent port overrides the IMPLICIT_DOUBLE_BOND
                # skip and writes `double` anyway. An aromatic carbon has no
                # spare valence for the decoder to promote the bond into, so
                # a `=c1ccc(=X)cc1=Y` quinodimethane otherwise comes back with
                # a single bond on one side.
                #
                # This was removed once, on a measurement showing all 4,019
                # fragments it fired for in a 40,000-molecule sample survived
                # without the token. The sample missed the shapes that need
                # it: exocyclic `=C=[N-]` on a quinoid ring, charged aromatic
                # boron rings, azines, cyanines. Nine full-corpus molecules
                # regressed, four of them to unparsable SMILES. Restored.
                parent_is_aromatic_at_port = False
                if bond_type_str == 'DOUBLE':
                    parent_node = self.fs.get_node(parent)
                    source_conn = edge_data.get('source_connection') or {}
                    p_local_idx = source_conn.get('local_atom_idx')
                    if parent_node is not None and p_local_idx is not None:
                        orig_idx = getattr(
                            parent_node, '_local_to_orig', {}
                        ).get(p_local_idx)
                        orig_mol = getattr(self.fs, '_original_mol', None)
                        if orig_mol is not None and orig_idx is not None:
                            try:
                                parent_is_aromatic_at_port = (
                                    orig_mol.GetAtomWithIdx(orig_idx)
                                    .GetIsAromatic()
                                )
                            except Exception:
                                parent_is_aromatic_at_port = False
                if (
                    bond_type_str == 'DOUBLE'
                    and (
                        child_base not in IMPLICIT_DOUBLE_BOND
                        or parent_is_aromatic_at_port
                    )
                    and not self._is_terminal_imino_node(frag_node)
                ):
                    inter_bond = "double"
                elif bond_type_str == 'TRIPLE' and child_base not in IMPLICIT_TRIPLE_BOND:
                    inter_bond = "triple"

            # Isotope + Radical + Charge + stereo annotations on this edge.
            # Per-atom ordering: atom → mass<N> → radical<N> → cation/anion
            # → _R/_S/_E/_Z.
            attach_stereo = ''
            attach_charge = ''
            attach_isotope = ''
            attach_radical = ''
            name_charge = ''
            name_isotope = ''
            name_radical = ''
            inter_bond_stereo = ''
            # Seeded with the geometry of a two-atom fragment's only bond,
            # whose `( at C1 - C2 double )` clause was dropped as redundant.
            name_stereo = implied_bond_stereo
            if self.fs.tree.has_edge(parent, node):
                edge_data = self.fs.tree.edges[parent, node]
                source_conn = edge_data.get('source_connection') or {}
                target_conn = edge_data.get('target_connection') or {}
                parent_atom_idx = source_conn.get('local_atom_idx')
                child_atom_idx = target_conn.get('local_atom_idx')

                if parent_atom_idx is not None:
                    pi = self._consume_atom_isotope(parent, parent_atom_idx)
                    if pi:
                        attach_isotope = f" {self._isotope_token(pi)}"
                    pr = self._consume_atom_radical(parent, parent_atom_idx)
                    if pr:
                        attach_radical = f" {self._radical_token(pr)}"
                    pc = self._consume_atom_charge(parent, parent_atom_idx)
                    if pc is not None:
                        attach_charge = f" {self._charge_token(pc)}"
                # The child's own atom is deliberately NOT annotated here.
                # An atom annotation hangs off wherever that atom is written,
                # and both `at` and `via` write one — but letting either do it
                # means the same information has two possible homes, so a
                # reader has to check both. Annotations therefore live on `at`
                # only: what the `via` slot would have carried falls through to
                # `_build_residual_atom_clauses`, which emits it as the child's
                # own `( at <locant> … )` clause.

            if self.mode == 'stereo' and self.fs.tree.has_edge(parent, node):
                edge_data = self.fs.tree.edges[parent, node]
                source_conn = edge_data.get('source_connection') or {}
                target_conn = edge_data.get('target_connection') or {}
                parent_atom_idx = source_conn.get('local_atom_idx')
                child_atom_idx = target_conn.get('local_atom_idx')
                bond_type_str = edge_data.get('bond_type', 'SINGLE')

                if parent_atom_idx is not None:
                    code = self._consume_atom_stereo(parent, parent_atom_idx)
                    if code:
                        attach_stereo = f" _{code}"

                # Child-atom chirality is left to the residual `at` path for
                # the same reason as the charge/isotope/radical above. (Raw
                # fallback fragments never reached here anyway: they carry
                # chirality inside their own `[C@H]` SMILES body, and
                # `_build_residual_atom_clauses` is skipped for them.)

                if (bond_type_str in ('DOUBLE', 'TRIPLE')
                        and parent_atom_idx is not None
                        and child_atom_idx is not None):
                    ez = self._consume_inter_bond_stereo(
                        parent, node, parent_atom_idx, child_atom_idx
                    )
                    if ez:
                        if inter_bond:
                            inter_bond_stereo = f" _{ez}"
                        elif child_base in IMPLICIT_DOUBLE_BOND:
                            name_stereo = f" _{ez}"

                # Functional-group fragments (imine, azo, hydrazono, ...)
                # may carry their double bond INSIDE the fragment between
                # two real atoms. When that internal bond is E/Z, emit
                # `name _E/_Z`. Internal bonds for chains and rings are
                # handled by other paths (internal_bond_outputs and
                # _build_ring_stereo_dicts), and those paths mark
                # `_bond_stereo_emitted`, so calling this here is a no-op
                # for already-emitted bonds.
                if not name_stereo and frag_node.fragment_type == 'functional_group':
                    ez = self._consume_fragment_internal_stereo(node)
                    if ez:
                        name_stereo = f" _{ez}"

            # If we need an `at` clause solely to carry a parent-atom
            # annotation (isotope / radical / charge / stereo) but
            # `_get_attachment_point` returned None (e.g. parent only has
            # one unique port), synthesize one — otherwise the annotation
            # would have no anchor in the output.
            if (attach_stereo or attach_charge or attach_isotope or attach_radical) and not attach and self.fs.tree.has_edge(parent, node):
                edge_data = self.fs.tree.edges[parent, node]
                source_conn = edge_data.get('source_connection') or {}
                local_idx = source_conn.get('local_atom_idx')
                if local_idx is not None:
                    attach = f"at {self._get_port_notation(parent, local_idx)}"

            # No matching via-synthesis: a `via` clause is now emitted only
            # when the structure needs it, never to host an annotation.

            # Build result. Annotation order on each atom slot:
            #   atom → mass<N> → charge<±N> → radical<N> → _R/_S/_E/_Z
            parts = []
            if attach:
                parts.append(attach + attach_isotope + attach_charge + attach_radical + attach_stereo)
            if inter_bond:
                parts.append(inter_bond + inter_bond_stereo)
            parts.append(name + name_isotope + name_charge + name_radical + name_stereo)
            if via:
                parts.append(via)
            result = " ".join(parts)
        else:
            # Root fragment: emit fragment-level E/Z when the root is a
            # functional-group fragment whose internal double bond carries
            # stereo (e.g. root `imine _E`, root `azo _Z`).
            # Seeded with the geometry of a two-atom fragment's only bond,
            # whose `( at C1 - C2 double )` clause was dropped as redundant.
            root_name_stereo = implied_bond_stereo
            if (
                not root_name_stereo
                and self.mode == 'stereo'
                and frag_node.fragment_type == 'functional_group'
            ):
                ez = self._consume_fragment_internal_stereo(node)
                if ez:
                    root_name_stereo = f" _{ez}"
            result = name + root_name_stereo
        
        if use_raw_ring_fallback and parent is None:
            # Root-level raw fallback owns the whole molecule — there
            # are no sibling children to emit.
            return result

        if use_raw_ring_fallback:
            # B2 child-level fallback: the fragment body is a `smiles
            # { ... }` block but the fragment can still own structural
            # children (e.g. a cage whose ring-N hosts another cage in
            # the original molecule). Ensure locants are computed so
            # those children can attach via `at Xn`, then fall through
            # to the normal children-emission path below.
            try:
                frag_node.compute_locants()
            except Exception:
                pass

        children = self.fs.children(node)

        if not children:
            # Leaf node - add internal bonds and any unconsumed atom-level
            # annotations (isotope / charge on non-edge atoms).
            residual = self._build_residual_atom_clauses(node)
            extras = self._order_by_locant(internal_bond_outputs + residual)
            if extras:
                return f"{result} {' '.join(extras)}"
            return result
        
        # Sort children by their attachment locant on the parent node
        # This ensures children are listed in locant order (N1, C4, N5, C6, N7, ...)
        def get_child_sort_key(child: str) -> tuple:
            edge_data = self.fs.tree.edges[node, child]
            source_conn = edge_data.get('source_connection', {})
            target_conn = edge_data.get('target_connection', {})
            source_idx = source_conn.get('local_atom_idx', -1)

            # Get locant for this source atom
            locant = frag_node._atom_locants.get(source_idx, 999)

            # Secondary: target (child's connecting) atom's atomic number (higher = first)
            target_atom_num = target_conn.get('atom_num', 0)

            # Tertiary: number of children (more substituents = first)
            n_children = len(list(self.fs.children(child)))

            # Quaternary: child name for consistency
            child_base = strip_suffix(self.fs.get_node(child).name)
            return (locant, -target_atom_num, -n_children, child_base)
        
        children = sorted(children, key=get_child_sort_key)
        
        # Check if current node is a symmetric linker
        current_base = strip_suffix(frag_node.name)
        is_symmetric_linker = current_base in SYMMETRIC_LINKERS
        
        # Group children by (source_port, child_base_name) for fold detection
        # For symmetric linkers, ignore source_port (all ports are equivalent)
        # Key: (source_local_idx, child_base_name) -> list of child names
        child_groups: Dict[Tuple[int, str], List[str]] = {}
        for child in children:
            edge_data = self.fs.tree.edges[node, child]
            source_conn = edge_data.get('source_connection', {})
            source_idx = source_conn.get('local_atom_idx', -1)
            child_base = strip_suffix(self.fs.get_node(child).name)
            
            # For symmetric linkers, use -1 as source_idx to group all same-type children together
            if is_symmetric_linker:
                key = (-1, child_base)
            else:
                key = (source_idx, child_base)
            if key not in child_groups:
                child_groups[key] = []
            child_groups[key].append(child)
        
        # Sort child_groups by locant as well (preserve insertion order from sorted children)
        # Python 3.7+ dicts maintain insertion order, so this is already sorted
        
        # Bare-fold rule: a fold group can drop its surrounding parens only
        # when the scope of the fold is unambiguous. That requires (a) we're
        # at the root node, (b) there is exactly one child_group at this
        # parent (so everything between the parent name and the fold word
        # belongs to the repeated unit), and (c) the folded child is terminal
        # (no further sub-substituents) — otherwise nested fragments make the
        # output hard to read even if technically parseable.
        is_root_node = (node == self.fs.root)
        bare_fold_eligible_at_node = (
            is_root_node and len(child_groups) == 1
        )

        # Build output for each group
        group_outputs = []
        formatted_group_outputs = []
        has_folded_group = False
        for (source_idx, child_base), group_children in child_groups.items():
            count = len(group_children)

            if count >= 2:
                # Compute output for each child first
                child_outputs = []
                for child in group_children:
                    child_str = self._write_node(child, parent=node)
                    child_outputs.append(child_str)

                # Sub-group by identical output (subtree structure)
                output_groups: Dict[str, int] = {}
                for output in child_outputs:
                    output_groups[output] = output_groups.get(output, 0) + 1

                # Generate outputs with fold for groups of 2+
                for output, cnt in output_groups.items():
                    if cnt >= 2 and cnt in FOLD_WORDS:
                        has_folded_group = True
                        # Bare fold also requires the child output not to
                        # begin with an "at ..." attachment annotation —
                        # otherwise tokens like "ethane at C1 fluoro threefold"
                        # blur the boundary between parent annotation and
                        # child subtree.
                        can_bare_fold = (
                            bare_fold_eligible_at_node
                            and len(output_groups) == 1
                            and not output.startswith("at ")
                            and all(
                                not self.fs.children(c) for c in group_children
                            )
                        )
                        fold_token = f"{output} {FOLD_WORDS[cnt]}"
                        group_outputs.append(fold_token)
                        if can_bare_fold:
                            formatted_group_outputs.append(fold_token)
                        else:
                            # Fold scope must be explicit when bare emission
                            # isn't safe: the repeat operator always applies
                            # to the immediately preceding parenthesized
                            # child subtree, never to an implicit leaf
                            # inside it.
                            formatted_group_outputs.append(
                                f"( {output} ) {FOLD_WORDS[cnt]}"
                            )
                    else:
                        # Output individually (cnt times)
                        for _ in range(cnt):
                            group_outputs.append(output)
                            formatted_group_outputs.append(f"( {output} )")
            else:
                # Single child - no fold possible
                for child in group_children:
                    child_str = self._write_node(child, parent=node)
                    group_outputs.append(child_str)
                    formatted_group_outputs.append(f"( {child_str} )")
        
        # Residual atom-level annotations (isotope / charge on atoms that
        # weren't claimed by attach/via/name/ring paths). Emit as standalone
        # ``(at <locant> mass<N> cation<M>)`` clauses so the decoder can set
        # those atoms' isotope / formal charge.
        # Raw-fallback fragments (`smiles { ... }`) already carry every
        # atom-level annotation inside the SMILES brackets (`[C@H]`,
        # `[N+]`, `[14C]`, etc.) — emitting residual clauses on top of
        # that would double-apply chirality / charge and corrupt the
        # round-trip (e.g. cage `[C@H]` would have its chiral tag
        # re-derived by the decoder from the LAUGHS `_r` token in a
        # different neighbour-ordering context, wiping the splice
        # atom's stereo).
        if use_raw_ring_fallback:
            residual_annotation_outputs = []
        else:
            residual_annotation_outputs = self._build_residual_atom_clauses(node)

        # Combine internal bonds with children outputs
        all_outputs = self._order_by_locant(
            internal_bond_outputs + residual_annotation_outputs
            + formatted_group_outputs)
        
        # Decide output format based on number of groups/outputs
        # Also check if current node has multiple unique ports
        current_node = self.fs.get_node(node)
        unique_ports = set()
        for info in current_node._connection_info.values():
            unique_ports.add(info['local_atom_idx'])
        has_multiple_ports = len(unique_ports) >= 2
        
        # Multi-carbon chains need locants and parentheses (but not single-carbon like methyl)
        is_multi_carbon_chain = (current_node.fragment_type == 'carbon_chain' and 
                                  len(current_node._atom_locants) > 1)
        
        # Check if current node is a ring that needs locants even with a single child
        is_heteroatom_ring = False
        is_complex_ring = False
        if current_node.fragment_type == 'ring' and current_node.ring_system:
            # Heteroatom rings always need locants
            for ring_node in current_node.ring_system.ring_nodes.values():
                for symbol in ring_node.atom_symbols:
                    if symbol not in ('C', 'c'):
                        is_heteroatom_ring = True
                        break
                if is_heteroatom_ring:
                    break
            # Complex ring systems (fused/spiro) need locants because
            # atom positions are structurally distinct
            if len(current_node.ring_system.ring_nodes) > 1:
                is_complex_ring = True
        
        if (
            len(group_outputs) == 1
            and not has_folded_group
            and not internal_bond_outputs
            and not residual_annotation_outputs
            and not is_multi_carbon_chain
            and not is_heteroatom_ring
            and not is_complex_ring
        ):
            # Check if we can skip parentheses:
            # - Symmetric linkers: always skip (ports are equivalent)
            # - Single-port with single non-O element type: skip (carbonyl, sulfonyl etc.)
            # - Single-port with multiple non-O element types: don't skip (amide has N,C)
            can_skip_parens = is_symmetric_linker or not has_multiple_ports
            output = group_outputs[0]
            if output.startswith("at ") and not _AT_CARBON_ANCHOR_RE.match(output):
                can_skip_parens = False
            # An `at` clause that also carries atom annotations must keep its
            # anchor. Dropping `at C1` from `at C1 charge-1 methyl1` leaves
            # `charge-1 methyl1`, where the charge floats with nothing to
            # attach to — a shape no other part of the notation produces.
            if _AT_CLAUSE_ANNOTATION_RE.search(output):
                can_skip_parens = False
            if can_skip_parens and not is_symmetric_linker and not has_multiple_ports:
                frag_smiles = self.fs.tree.nodes[node].get('smiles', '')
                if _has_diverse_port_types(frag_smiles):
                    can_skip_parens = False
            
            if can_skip_parens:
                # Single output and can skip parentheses: no "at"
                # Only strip implicit carbon attachment prefixes. Heteroatom
                # anchors such as "at O" or "at N" carry essential chemistry.
                anchor = _AT_CARBON_ANCHOR_RE.match(output)
                if anchor:
                    output = output[anchor.end():].lstrip()
                return f"{result} {output}"
        
        # Multiple outputs OR need parentheses: wrap children in parentheses
        return f"{result} {' '.join(all_outputs)}"
