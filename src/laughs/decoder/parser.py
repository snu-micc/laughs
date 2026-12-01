"""
LAUGHS Parser
=============
Turns a token list into an AST (Abstract Syntax Tree).

AST structure:
  FragmentNode (root)
    ├── children: [FragmentNode, ...]
    ├── ring_parts: [RingNotation, ...]   # ring/fused/bridged/spiro
    └── internal_bonds: [("C2 - C3", bond_type, stereo), ...]
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .tokenizer import Token, TokenType, tokenize
from ..common.fragments import charge_token


# ── AST nodes ──────────────────────────────────────────────

@dataclass
class RingAtom:
    symbol: str                       # C, N, O, S ...
    locant: Optional[int] = None      # bridgehead locant (if any)
    stereo: Optional[str] = None      # 'R' / 'S' for chiral ring atom
    charge: Optional[int] = None      # signed int; e.g. +1 from "charge+1"
    isotope: Optional[int] = None     # mass number; e.g. 13 from "mass13"
    radical: Optional[int] = None     # # unpaired electrons (e.g. 1 from "radical1")

@dataclass
class RingNotation:
    ring_type: str                                       # "ring", "fused", "bridged", "spiro"
    atoms: List[RingAtom] = field(default_factory=list)
    bonds: List[Optional[str]] = field(default_factory=list)
    # bonds[i] = bond between atoms i and i+1: "double"/"triple"/None (= single)
    bond_stereo: List[Optional[str]] = field(default_factory=list)
    # bond_stereo[i] = E/Z for bonds[i] (may be None)

@dataclass
class FragmentNode:
    name: str                                        # fragment name
    at_locant: Optional[str] = None                  # attachment point on the parent: "C2", "N", ...
    via_locant: Optional[str] = None                 # attachment point on this child: "C1", "N", ...
    inter_bond: Optional[str] = None                 # bond to the parent fragment ("double"/"triple")
    inter_bond_stereo: Optional[str] = None          # 'E'/'Z' for inter-fragment double bond
    children: List['FragmentNode'] = field(default_factory=list)
    fold_count: int = 1                              # fold multiplier
    internal_bonds: List[Tuple[str, str, Optional[str]]] = field(default_factory=list)
        # internal bonds: [("C2 - C3", "double", "E"|None), ...]
    ring_parts: List[RingNotation] = field(default_factory=list)
        # ring/fused/bridged/spiro parts
    raw_smiles: Optional[str] = None                 # contents of smiles{...}
    stereo: Optional[str] = None                     # fragment-level descriptor:
                                                     #   chiral fragment ('R'/'S') or
                                                     #   implicit-bond geometry ('E'/'Z'
                                                     #   for imine/imido/oxo etc.)
    at_stereo: Optional[str] = None                  # 'R'/'S' for the PARENT atom this
                                                     #   child attaches at (i.e. on at_locant)
    via_stereo: Optional[str] = None                 # 'R'/'S' for THIS child's via atom
                                                     #   (chiral atom at the connection
                                                     #    point on the child side)
    atom_stereo: Dict[str, str] = field(default_factory=dict)
        # standalone stereo annotations collected for this fragment's own atoms,
        # populated when "(at Cn _R)" appears without an actual child substituent.
        # key: locant string ("C1", "N5"), value: 'R'/'S'
    charge: Optional[int] = None                     # fragment-level charge:
                                                     #   signed int (e.g. +1 for charge+1)
    at_charge: Optional[int] = None                  # charge on PARENT atom this child
                                                     #   attaches at (i.e. on at_locant)
    via_charge: Optional[int] = None                 # charge on THIS child's via atom
    atom_charge: Dict[str, int] = field(default_factory=dict)
        # standalone charge annotations collected for this fragment's own atoms,
        # populated when "(at Cn charge+1)" appears without an actual child.
        # key: locant string ("C1", "N5"), value: signed int
    isotope: Optional[int] = None                    # fragment-level isotope:
                                                     #   mass number (e.g. 13 for mass13)
    at_isotope: Optional[int] = None                 # isotope on PARENT atom this child
                                                     #   attaches at (i.e. on at_locant)
    via_isotope: Optional[int] = None                # isotope on THIS child's via atom
    atom_isotope: Dict[str, int] = field(default_factory=dict)
        # standalone isotope annotations for this fragment's own atoms,
        # populated when "(at Cn mass13)" appears without an actual child.
        # key: locant string, value: mass number (positive int)
    radical: Optional[int] = None                    # fragment-level radical:
                                                     #   # unpaired electrons (1 from radical1)
    at_radical: Optional[int] = None                 # radical count on PARENT atom this
                                                     #   child attaches at
    via_radical: Optional[int] = None                # radical count on THIS child's via atom
    atom_radical: Dict[str, int] = field(default_factory=dict)
        # standalone radical annotations for this fragment's own atoms,
        # populated when "(at Cn radical1)" appears without an actual child.
        # key: locant string, value: positive int


# ── Parser ─────────────────────────────────────────────────

class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def _cur(self) -> Token:
        return self.tokens[self.pos]

    def _peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]  # EOF

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _expect(self, tt: TokenType) -> Token:
        tok = self._advance()
        if tok.type != tt:
            raise SyntaxError(f"Expected {tt.name}, got {tok.type.name}({tok.value!r}) at pos {tok.pos}")
        return tok

    def _at_type(self, tt: TokenType) -> bool:
        return self._cur().type == tt

    def _maybe_consume_stereo(self) -> Optional[str]:
        """If the next token is a STEREO descriptor, consume and return its
        value ('R'/'S'/'E'/'Z'). Otherwise return None.

        Stereo descriptors annotate the immediately preceding token, so each
        caller invokes this right after emitting/recording that token.
        """
        if self._at_type(TokenType.STEREO):
            return self._advance().value
        return None

    def _maybe_consume_charge(self) -> Optional[int]:
        """If the next token is a CHARGE descriptor, consume and return its
        signed integer value. Otherwise return None.

        Charge descriptors annotate the immediately preceding atom/locant
        token. Position is the second annotation slot; the full ordering is
        ``atom → mass<N> → charge<±N> → radical<N> → _R/_S/_E/_Z``.
        """
        if self._at_type(TokenType.CHARGE):
            return int(self._advance().value)
        return None

    def _maybe_consume_isotope(self) -> Optional[int]:
        """If the next token is an ISOTOPE descriptor, consume and return its
        mass number (positive int). Otherwise return None.

        Isotope descriptors annotate the immediately preceding atom/locant
        token. Position is the FIRST annotation slot: the full ordering is
        ``atom → mass<N> → charge<±N> → radical<N> → _R/_S/_E/_Z``.
        """
        if self._at_type(TokenType.ISOTOPE):
            return int(self._advance().value)
        return None

    def _maybe_consume_radical(self) -> Optional[int]:
        """If the next token is a RADICAL descriptor, consume and return its
        unpaired-electron count (positive int). Otherwise return None.

        Position: between charge and stereo. Magnitude always explicit
        (``radical1`` for the typical mono-radical, ``radical2`` for
        carbenes / nitrenes, etc.).
        """
        if self._at_type(TokenType.RADICAL):
            return int(self._advance().value)
        return None

    def _maybe_consume_iso_rad_charge_stereo(
        self,
    ) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[str]]:
        """Consume optional ISOTOPE, CHARGE, RADICAL, STEREO in that order.
        Returns them as (isotope, radical, charge, stereo) — the tuple keeps
        its historical shape so the many call sites stay untouched; only the
        order the tokens are READ in changed."""
        isotope = self._maybe_consume_isotope()
        charge = self._maybe_consume_charge()
        radical = self._maybe_consume_radical()
        stereo = self._maybe_consume_stereo()
        return isotope, radical, charge, stereo

    @staticmethod
    def _prefer_fold_on_self(node: FragmentNode) -> bool:
        """Ambiguous fold binding disambiguation.

        In patterns like "amino2 methyl1 twofold", the fold is more often
        intended to duplicate the amino2 group itself than to duplicate the
        terminal child. amino2/amine2 can only host one substituent when
        already attached to a parent, so child-level twofold is chemically
        inconsistent.
        """
        base = node.name if node.name else ""
        return base in {"amino2", "amine2"}

    # ── Entry point ──

    def parse(self) -> FragmentNode:
        node = self._parse_root()
        return node

    # ── Root ──

    def _parse_root(self) -> FragmentNode:
        """Parse the root fragment and its children, ring parts and internal bonds."""
        # The root may itself be a ring/fused/bridged/spiro block.
        if self._cur().type in (TokenType.RING, TokenType.FUSED,
                                TokenType.BRIDGED, TokenType.SPIRO):
            rn = self._parse_ring_notation()
            name = self._ring_notation_to_name(rn)
            node = FragmentNode(name=name)
            node.ring_parts.append(rn)
        else:
            name = self._parse_fragment_name()
            node = FragmentNode(name=name)
            # Fragment-level annotations right after the name:
            #   "methane mass13", "ammonium4 charge+1", "methyl4 _S", "imine _E"
            # Order: isotope → charge → radical → stereo.
            node.isotope, node.radical, node.charge, node.stereo = \
                self._maybe_consume_iso_rad_charge_stereo()

        # Consume everything that follows the root.
        self._parse_suffixes(node)
        return node

    # ── Fragment name ──

    def _parse_fragment_name(self) -> str:
        """Read a NAME or smiles{} token and return it as the fragment name."""
        if self._at_type(TokenType.SMILES_RAW):
            tok = self._advance()
            return f"smiles{{{tok.value}}}"

        tok = self._expect(TokenType.NAME)
        return tok.value

    # ── Suffixes (children, ring parts, internal bonds, fold) ──

    def _parse_suffixes(self, node: FragmentNode):
        """
        What may follow a root or child node:
          - (...)        parenthesised child
          - NAME         unparenthesised child (single child)
          - ring/fused/bridged/spiro {...}   ring part
          - (at C2 - C3 double)   internal bond
          - double/triple NAME  bond order to the next child
          - twofold/x3          fold (applies to the preceding paren scope / last child)
        """
        pending_inter_bond = None
        pending_inter_bond_stereo = None
        while not self._at_type(TokenType.EOF):
            cur = self._cur()

            # Closing paren: return to the enclosing scope.
            if cur.type == TokenType.RPAREN:
                break

            # Parenthesised child group
            if cur.type == TokenType.LPAREN:
                result = self._parse_paren_group(node)
                if result in ('internal_bond', 'standalone_stereo'):
                    continue
                # result is a child FragmentNode, already added
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                continue

            # inter-fragment bond type (double/triple before child) + optional E/Z
            if cur.type in (TokenType.DOUBLE, TokenType.TRIPLE):
                pending_inter_bond = self._advance().value
                pending_inter_bond_stereo = self._maybe_consume_stereo()
                continue

            # fused/bridged/spiro: another ring_part of the current node (extends its ring)
            if cur.type in (TokenType.FUSED, TokenType.BRIDGED, TokenType.SPIRO):
                rn = self._parse_ring_notation()
                node.ring_parts.append(rn)
                continue

            # via: attachment point, which may follow a fused/bridged/spiro block
            if cur.type == TokenType.VIA:
                self._advance()
                node.via_locant = self._expect(TokenType.LOCANT).value
                node.via_isotope, node.via_radical, node.via_charge, node.via_stereo = \
                    self._maybe_consume_iso_rad_charge_stereo()
                continue

            # standalone RING: becomes a child node (a separate ring)
            if cur.type == TokenType.RING:
                rn = self._parse_ring_notation()
                ring_name = self._ring_notation_to_name(rn)
                ring_child = FragmentNode(name=ring_name,
                                          inter_bond=pending_inter_bond,
                                          inter_bond_stereo=pending_inter_bond_stereo)
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                ring_child.ring_parts.append(rn)
                # Collect any further fused/bridged/spiro ring_parts.
                while self._at_type(TokenType.FUSED) or self._at_type(TokenType.BRIDGED) or self._at_type(TokenType.SPIRO):
                    extra_rn = self._parse_ring_notation()
                    ring_child.ring_parts.append(extra_rn)
                # via locant
                if self._at_type(TokenType.VIA):
                    self._advance()
                    ring_child.via_locant = self._expect(TokenType.LOCANT).value
                    ring_child.via_isotope, ring_child.via_radical, ring_child.via_charge, ring_child.via_stereo = \
                        self._maybe_consume_iso_rad_charge_stereo()
                # The ring child's own suffixes
                self._parse_suffixes(ring_child)
                node.children.append(ring_child)
                continue

            # fold: applies to the last child (the preceding scope)
            if cur.type == TokenType.FOLD:
                tok = self._advance()
                if node.children:
                    node.children[-1].fold_count = int(tok.value)
                else:
                    node.fold_count = int(tok.value)
                continue

            # smiles{...}: a chain node (a following paren group is its child)
            if cur.type == TokenType.SMILES_RAW:
                tok = self._advance()
                child = FragmentNode(name=f"smiles{{{tok.value}}}", raw_smiles=tok.value,
                                     inter_bond=pending_inter_bond,
                                     inter_bond_stereo=pending_inter_bond_stereo)
                # Fragment-level isotope/radical/charge/stereo right after
                # `smiles{...}` (e.g. `smiles { [N+]=[N] } _E` for the diazo
                # internal-bond stereo). Without this the `_E` token gets
                # silently dropped and the round-trip loses the bond stereo.
                child.isotope, child.radical, child.charge, child.stereo = \
                    self._maybe_consume_iso_rad_charge_stereo()
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                self._parse_suffixes_no_fold(child)
                node.children.append(child)
                continue

            # NAME: unparenthesised (simple) child
            if cur.type == TokenType.NAME:
                child = self._parse_simple_child(pending_inter_bond,
                                                 pending_inter_bond_stereo)
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                node.children.append(child)
                continue

            # Anything else: skip.
            self._advance()

    def _parse_paren_group(self, parent: FragmentNode):
        """
        Parse a (...) group. Possible forms:
          1. (at C2 - C3 double [_E])     → internal bond (optional E/Z)
          2. (at C1 _R)                   → standalone annotation on a parent atom
          3. (at C2 [_R] phenyl via N ...) → child
        """
        self._expect(TokenType.LPAREN)

        # Internal bond: (at LOCANT RANGE LOCANT BOND_TYPE)
        if self._at_type(TokenType.AT):
            # i.e. the next tokens are LOCANT, RANGE, LOCANT
            if (self._peek(1).type == TokenType.LOCANT and
                  self._peek(2).type == TokenType.RANGE and
                  self._peek(3).type == TokenType.LOCANT):

                self._advance()  # skip 'at'
                loc1 = self._advance().value  # first LOCANT
                self._advance()  # skip '-'
                loc2 = self._advance().value  # second LOCANT
                bond_type = "single"
                if self._cur().type in (TokenType.DOUBLE, TokenType.TRIPLE):
                    bond_type = self._advance().value
                bond_stereo = self._maybe_consume_stereo()
                self._expect(TokenType.RPAREN)
                range_str = f"{loc1} - {loc2}"
                parent.internal_bonds.append((range_str, bond_type, bond_stereo))
                return 'internal_bond'

            # Standalone annotation: (at LOCANT [ISOTOPE] [CHARGE] [RADICAL] [STEREO])
            # with no child. Order: ISOTOPE → CHARGE → RADICAL → STEREO.
            if self._peek(1).type == TokenType.LOCANT:
                look = 2
                while self._peek(look).type in (TokenType.ISOTOPE, TokenType.RADICAL,
                                                 TokenType.CHARGE, TokenType.STEREO):
                    look += 1
                if look > 2 and self._peek(look).type == TokenType.RPAREN:
                    self._advance()                          # 'at'
                    loc = self._advance().value              # LOCANT
                    isotope_val = self._maybe_consume_isotope()
                    charge_val = self._maybe_consume_charge()
                    radical_val = self._maybe_consume_radical()
                    stereo_val = self._maybe_consume_stereo()
                    self._expect(TokenType.RPAREN)
                    if isotope_val is not None:
                        parent.atom_isotope[loc] = isotope_val
                    if radical_val is not None:
                        parent.atom_radical[loc] = radical_val
                    if charge_val is not None:
                        parent.atom_charge[loc] = charge_val
                    if stereo_val is not None:
                        parent.atom_stereo[loc] = stereo_val
                    return 'standalone_stereo'

        # Ordinary child
        child = self._parse_child_content()
        parent.children.append(child)
        self._expect(TokenType.RPAREN)
        return child

    def _parse_child_content(self) -> FragmentNode:
        """Parse the child fragment inside a paren group."""
        at_loc = None
        at_stereo = None
        at_charge = None
        at_isotope = None
        at_radical = None
        inter_bond = None
        inter_bond_stereo = None

        # at LOCANT [ISOTOPE] [CHARGE] [RADICAL] [STEREO]   — annotations on PARENT atom
        if self._at_type(TokenType.AT):
            self._advance()
            at_loc = self._expect(TokenType.LOCANT).value
            at_isotope = self._maybe_consume_isotope()
            at_charge = self._maybe_consume_charge()
            at_radical = self._maybe_consume_radical()
            at_stereo = self._maybe_consume_stereo()

        # inter-fragment bond type (double/triple before child name) + optional E/Z
        if self._cur().type in (TokenType.DOUBLE, TokenType.TRIPLE):
            inter_bond = self._advance().value
            inter_bond_stereo = self._maybe_consume_stereo()

        # A ring/fused/bridged/spiro block in place of the child name
        if self._cur().type in (TokenType.RING, TokenType.FUSED,
                                TokenType.BRIDGED, TokenType.SPIRO):
            rn = self._parse_ring_notation()
            name = self._ring_notation_to_name(rn)
            node = FragmentNode(name=name, at_locant=at_loc, at_stereo=at_stereo,
                                at_charge=at_charge, at_isotope=at_isotope,
                                at_radical=at_radical,
                                inter_bond=inter_bond,
                                inter_bond_stereo=inter_bond_stereo)
            node.ring_parts.append(rn)
            # Collect any further fused/bridged/spiro ring_parts.
            while self._at_type(TokenType.FUSED) or self._at_type(TokenType.BRIDGED) or self._at_type(TokenType.SPIRO):
                extra_rn = self._parse_ring_notation()
                node.ring_parts.append(extra_rn)
        else:
            # Plain name
            name = self._parse_child_name()
            node = FragmentNode(name=name, at_locant=at_loc, at_stereo=at_stereo,
                                at_charge=at_charge, at_isotope=at_isotope,
                                at_radical=at_radical,
                                inter_bond=inter_bond,
                                inter_bond_stereo=inter_bond_stereo)
            # Fragment-level isotope/radical/charge/stereo after the name.
            node.isotope, node.radical, node.charge, node.stereo = \
                self._maybe_consume_iso_rad_charge_stereo()

        # via
        if self._at_type(TokenType.VIA):
            self._advance()
            node.via_locant = self._expect(TokenType.LOCANT).value
            node.via_isotope, node.via_radical, node.via_charge, node.via_stereo = \
                self._maybe_consume_iso_rad_charge_stereo()

        # Recurse into the child's own children.
        self._parse_suffixes_no_fold(node)

        return node

    def _parse_child_name(self) -> str:
        """Read a child name; it may also be a ring notation or smiles{}."""
        if self._at_type(TokenType.SMILES_RAW):
            tok = self._advance()
            return f"smiles{{{tok.value}}}"

        # A ring notation can stand in for the name (complex ring child).
        if self._at_type(TokenType.RING):
            # Turn ring {...} into a name.
            rn = self._parse_ring_notation()
            return self._ring_notation_to_name(rn)

        tok = self._expect(TokenType.NAME)
        return tok.value

    def _parse_simple_child(self, inter_bond: Optional[str] = None,
                            inter_bond_stereo: Optional[str] = None) -> FragmentNode:
        """Unparenthesised simple child:
        NAME [_stereo] [via LOCANT] [fused/bridged/spiro ...] [fold]

        A trailing fold is left unconsumed for the parent's _parse_suffixes,
        because the fold applies to the parent's last child.
        """
        tok = self._advance()  # NAME
        child = FragmentNode(name=tok.value, inter_bond=inter_bond,
                             inter_bond_stereo=inter_bond_stereo)

        # Fragment-level isotope/radical/charge/stereo right after the name
        # (e.g. "methane mass13", "ammonium4 charge+1", "imine _E twofold",
        # "oxide radical1")
        child.isotope, child.radical, child.charge, child.stereo = \
            self._maybe_consume_iso_rad_charge_stereo()

        # via
        if self._at_type(TokenType.VIA):
            self._advance()
            child.via_locant = self._expect(TokenType.LOCANT).value
            child.via_isotope, child.via_radical, child.via_charge, child.via_stereo = \
                self._maybe_consume_iso_rad_charge_stereo()

        # Suffixes such as fused/bridged/spiro belong to this child,
        # but FOLD is left for the parent.
        self._parse_suffixes_no_fold(child)

        return child

    def _parse_suffixes_no_fold(self, node: FragmentNode):
        """Same as _parse_suffixes except for how FOLD tokens are handled.

        A FOLD applies to the preceding scope at the same level:
        - last addition was a paren group → apply to that child
        - last addition was a simple child (NAME) → apply to that child,
          except that amino2/amine2 keep the fold on themselves
          (see `_prefer_fold_on_self`)
        - no preceding scope → leave it for the enclosing level
        """
        last_was_simple = False
        last_was_group = False
        pending_inter_bond = None
        pending_inter_bond_stereo = None
        while not self._at_type(TokenType.EOF):
            cur = self._cur()
            if cur.type == TokenType.RPAREN:
                break
            if cur.type == TokenType.FOLD:
                if node.children and (last_was_group or (last_was_simple and not self._prefer_fold_on_self(node))):
                    # Apply the fold to the preceding scope (paren child or simple child).
                    tok = self._advance()
                    node.children[-1].fold_count = int(tok.value)
                    last_was_simple = False
                    last_was_group = False
                    continue
                else:
                    # Leave it for the enclosing level.
                    break
            # inter-fragment bond type (double/triple before child) + optional E/Z
            if cur.type in (TokenType.DOUBLE, TokenType.TRIPLE):
                pending_inter_bond = self._advance().value
                pending_inter_bond_stereo = self._maybe_consume_stereo()
                last_was_simple = False
                last_was_group = False
                continue
            if cur.type == TokenType.LPAREN:
                result = self._parse_paren_group(node)
                if result in ('internal_bond', 'standalone_stereo'):
                    # No child was added; don't treat as a fold target.
                    continue
                last_was_simple = False
                last_was_group = True
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                continue
            # FUSED/BRIDGED/SPIRO: another ring_part of the current node (extends its ring)
            if cur.type in (TokenType.FUSED,
                            TokenType.BRIDGED, TokenType.SPIRO):
                rn = self._parse_ring_notation()
                node.ring_parts.append(rn)
                last_was_simple = False
                last_was_group = False
                continue
            # via: attachment point, which may follow a fused/bridged/spiro block
            if cur.type == TokenType.VIA:
                self._advance()
                node.via_locant = self._expect(TokenType.LOCANT).value
                node.via_isotope, node.via_radical, node.via_charge, node.via_stereo = \
                    self._maybe_consume_iso_rad_charge_stereo()
                last_was_simple = False
                last_was_group = False
                continue
            # standalone RING: becomes a child node (a separate ring)
            if cur.type == TokenType.RING:
                rn = self._parse_ring_notation()
                ring_name = self._ring_notation_to_name(rn)
                ring_child = FragmentNode(name=ring_name,
                                          inter_bond=pending_inter_bond,
                                          inter_bond_stereo=pending_inter_bond_stereo)
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                ring_child.ring_parts.append(rn)
                # Collect any further fused/bridged/spiro ring_parts.
                while self._at_type(TokenType.FUSED) or self._at_type(TokenType.BRIDGED) or self._at_type(TokenType.SPIRO):
                    extra_rn = self._parse_ring_notation()
                    ring_child.ring_parts.append(extra_rn)
                # via locant
                if self._at_type(TokenType.VIA):
                    self._advance()
                    ring_child.via_locant = self._expect(TokenType.LOCANT).value
                    ring_child.via_isotope, ring_child.via_radical, ring_child.via_charge, ring_child.via_stereo = \
                        self._maybe_consume_iso_rad_charge_stereo()
                # The ring child's own suffixes
                self._parse_suffixes_no_fold(ring_child)
                node.children.append(ring_child)
                last_was_simple = False
                last_was_group = True
                continue
            if cur.type == TokenType.SMILES_RAW:
                tok = self._advance()
                child = FragmentNode(name=f"smiles{{{tok.value}}}",
                                     raw_smiles=tok.value,
                                     inter_bond=pending_inter_bond,
                                     inter_bond_stereo=pending_inter_bond_stereo)
                child.isotope, child.radical, child.charge, child.stereo = \
                    self._maybe_consume_iso_rad_charge_stereo()
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                self._parse_suffixes_no_fold(child)
                node.children.append(child)
                last_was_simple = False
                last_was_group = True
                continue
            if cur.type == TokenType.NAME:
                child = self._parse_simple_child(pending_inter_bond,
                                                 pending_inter_bond_stereo)
                pending_inter_bond = None
                pending_inter_bond_stereo = None
                node.children.append(child)
                last_was_simple = True
                last_was_group = False
                continue
            self._advance()

    # ── Ring notation ──

    def _parse_ring_notation(self) -> RingNotation:
        """Parse a ring/fused/bridged/spiro {...} block."""
        type_tok = self._advance()  # RING/FUSED/BRIDGED/SPIRO
        ring_type = type_tok.value

        self._expect(TokenType.LBRACE)

        atoms: List[RingAtom] = []
        bonds: List[Optional[str]] = []
        bond_stereo: List[Optional[str]] = []

        while not self._at_type(TokenType.RBRACE) and not self._at_type(TokenType.EOF):
            cur = self._cur()

            # Atom: LOCANT (C1, N2) or NAME (C, N, O), followed by
            # optional ISOTOPE, CHARGE, RADICAL and _R/_S, in that order.
            if cur.type == TokenType.LOCANT:
                tok = self._advance()
                sym, loc = self._split_locant(tok.value)
                isotope = self._maybe_consume_isotope()
                charge = self._maybe_consume_charge()
                radical = self._maybe_consume_radical()
                stereo = self._maybe_consume_stereo()
                atoms.append(RingAtom(symbol=sym, locant=loc,
                                      stereo=stereo, charge=charge,
                                      isotope=isotope, radical=radical))
            elif cur.type == TokenType.NAME:
                tok = self._advance()
                isotope = self._maybe_consume_isotope()
                charge = self._maybe_consume_charge()
                radical = self._maybe_consume_radical()
                stereo = self._maybe_consume_stereo()
                atoms.append(RingAtom(symbol=tok.value,
                                      stereo=stereo, charge=charge,
                                      isotope=isotope, radical=radical))
            elif cur.type in (TokenType.DOUBLE, TokenType.TRIPLE):
                tok = self._advance()
                # This bond sits between the previous atom and the next one.
                bonds.append(tok.value)
                # bond-level stereo (E/Z) is allowed immediately after the
                # bond keyword.
                bond_stereo.append(self._maybe_consume_stereo())
                continue
            else:
                self._advance()
                continue

            # After an atom, reserve the next bond slot (None = single).
            if len(atoms) > 1 and len(bonds) < len(atoms) - 1:
                bonds.append(None)
                bond_stereo.append(None)

        self._expect(TokenType.RBRACE)
        return RingNotation(ring_type=ring_type, atoms=atoms,
                            bonds=bonds, bond_stereo=bond_stereo)

    def _split_locant(self, value: str) -> Tuple[str, Optional[int]]:
        """'C1' → ('C', 1), 'N' → ('N', None)"""
        import re
        m = re.match(r'^([A-Z][a-z]?)(\d+)$', value)
        if m:
            return m.group(1), int(m.group(2))
        return value, None

    def _ring_notation_to_name(self, rn: RingNotation) -> str:
        """Rebuild a string name from a RingNotation."""
        parts = [rn.ring_type, '{']
        for i, atom in enumerate(rn.atoms):
            if atom.locant is not None:
                parts.append(f"{atom.symbol}{atom.locant}")
            else:
                parts.append(atom.symbol)
            if atom.isotope is not None:
                parts.append(f"mass{atom.isotope}")
            if atom.charge is not None and atom.charge != 0:
                parts.append(charge_token(atom.charge))
            if atom.radical is not None and atom.radical > 0:
                parts.append(f"radical{atom.radical}")
            if i < len(rn.bonds) and rn.bonds[i] is not None:
                parts.append(rn.bonds[i])
        parts.append('}')
        return ' '.join(parts)


# ── Convenience functions ─────────────────────────────────────────────

def parse(text: str) -> FragmentNode:
    """LAUGHS string → AST."""
    tokens = tokenize(text)
    return Parser(tokens).parse()


def print_ast(node: FragmentNode, indent: int = 0):
    """Print the AST as a tree (for debugging)."""
    prefix = "  " * indent
    parts = [f"{prefix}{node.name}"]
    if node.at_locant:
        parts.append(f"at={node.at_locant}")
    if node.via_locant:
        parts.append(f"via={node.via_locant}")
    if node.charge is not None:
        parts.append(f"charge={node.charge:+d}")
    if node.at_charge is not None:
        parts.append(f"at_charge={node.at_charge:+d}")
    if node.via_charge is not None:
        parts.append(f"via_charge={node.via_charge:+d}")
    if node.atom_charge:
        parts.append(f"atom_charge={dict(node.atom_charge)}")
    if node.isotope is not None:
        parts.append(f"iso={node.isotope}")
    if node.at_isotope is not None:
        parts.append(f"at_iso={node.at_isotope}")
    if node.via_isotope is not None:
        parts.append(f"via_iso={node.via_isotope}")
    if node.atom_isotope:
        parts.append(f"atom_iso={dict(node.atom_isotope)}")
    if node.fold_count > 1:
        parts.append(f"x{node.fold_count}")
    if node.internal_bonds:
        parts.append(f"bonds={node.internal_bonds}")
    if node.ring_parts:
        rp_strs = [f"{rp.ring_type}({len(rp.atoms)} atoms)" for rp in node.ring_parts]
        parts.append(f"rings=[{', '.join(rp_strs)}]")
    print(" | ".join(parts))
    for child in node.children:
        print_ast(child, indent + 1)
