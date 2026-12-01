"""
LAUGHS Tree Builder
===================
Converts the parser AST (FragmentNode) into a DecoderFragmentNode tree.

Walking the AST built by the parser, it:
  1. normalises fragment names (child form → parent form)
  2. expands folds (twofold → two identical children)
  3. resolves at/via locants
  4. carries the ring notation over
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

from .parser import FragmentNode, RingNotation, parse

# Name-conversion tables shared with the encoder
from ..common.fragments import (
    CHILD_TO_PARENT,
    get_fragment_type,
    strip_suffix,
)


# ── Output data structures ──────────────────────────────

@dataclass
class ConnectionInfo:
    """Connection between a parent and a child."""
    parent_element: Optional[str] = None   # element on the parent side (C, N, O ...)
    parent_locant: Optional[int] = None    # locant number on the parent side
    child_element: Optional[str] = None    # element on the child side
    child_locant: Optional[int] = None     # locant number on the child side
    bond_type: str = "SINGLE"              # SINGLE, DOUBLE, TRIPLE

@dataclass
class InternalBond:
    """A double/triple bond inside a fragment."""
    element1: str                          # C
    locant1: int                           # 2
    element2: str                          # C
    locant2: int                           # 3
    bond_type: str                         # double, triple
    stereo: Optional[str] = None           # 'E' / 'Z' for double-bond geometry

@dataclass
class DecoderFragmentNode:
    """Fragment tree node used by the decoder."""
    name: str                                          # normalised name (parent form)
    original_name: str                                 # name as it appeared in the AST
    fragment_type: str                                 # ring, carbon_chain, functional_group
    is_root: bool = False
    stereo: Optional[str] = None                       # fragment-level E/Z or chiral descriptor
    at_stereo: Optional[str] = None                    # parent atom chirality from "at Cn _R"
    via_stereo: Optional[str] = None                   # child atom chirality from "via Cn _R"
    atom_stereo: Dict[str, str] = field(default_factory=dict)
    inter_bond_stereo: Optional[str] = None            # explicit E/Z before the child name

    # Charge annotations (signed ints; +1 from charge+1, -1 from charge-1, ...)
    charge: Optional[int] = None                       # fragment-level (central atom)
    at_charge: Optional[int] = None                    # parent atom charge from "at Cn charge+1"
    via_charge: Optional[int] = None                   # child atom charge from "via Cn charge+1"
    atom_charge: Dict[str, int] = field(default_factory=dict)
        # standalone per-atom charges keyed by locant string ("C1", "N5")

    # Isotope annotations (mass numbers; e.g. 13 from "mass13").
    isotope: Optional[int] = None                      # fragment-level (central atom)
    at_isotope: Optional[int] = None                   # parent atom isotope from "at Cn mass13"
    via_isotope: Optional[int] = None                  # child atom isotope from "via Cn mass13"
    atom_isotope: Dict[str, int] = field(default_factory=dict)
        # standalone per-atom isotopes keyed by locant string

    # Radical annotations (# unpaired electrons; e.g. 1 from "radical1").
    radical: Optional[int] = None                      # fragment-level (central atom)
    at_radical: Optional[int] = None                   # parent atom radical from "at Cn radical1"
    via_radical: Optional[int] = None                  # child atom radical from "via Cn radical1"
    atom_radical: Dict[str, int] = field(default_factory=dict)
        # standalone per-atom radicals keyed by locant string

    # Connection
    connection: Optional[ConnectionInfo] = None        # connection to the parent
    parent: Optional['DecoderFragmentNode'] = None
    children: List['DecoderFragmentNode'] = field(default_factory=list)

    # Internal bonds
    internal_bonds: List[InternalBond] = field(default_factory=list)

    # Ring parts (ring/fused/bridged/spiro)
    ring_parts: List[RingNotation] = field(default_factory=list)

    # raw SMILES (smiles{...})
    raw_smiles: Optional[str] = None


# ── Name normalisation ──────────────────────────────────

def normalize_name(name: str) -> str:
    """Normalise child form → parent form, e.g. phenyl→benzene, ethyl→ethane."""
    base = strip_suffix(name)
    return CHILD_TO_PARENT.get(base, base)


def resolve_fragment_type(name: str) -> str:
    """Determine the fragment type from a name."""
    base = strip_suffix(name)
    # smiles{...}
    if base.startswith("smiles{"):
        return "functional_group"
    # Map a child form to its parent form before the lookup.
    parent = CHILD_TO_PARENT.get(base, base)
    return get_fragment_type(parent)


# ── at/via locant parsing ─────────────────────────────────

# The encoder anchors a deuterium / tritium port as `at D` / `at T`; atom
# lookup downstream is by element, where both are hydrogen.
_HYDROGEN_ISOTOPE_SYMBOLS = {'D': 'H', 'T': 'H'}

def _parse_locant_str(locant_str: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    """'C2' → ('C', 2), 'N' → ('N', None), None → (None, None)

    'D' and 'T' come back as 'H': they are how the encoder writes a deuterium
    or tritium anchor, and everything downstream matches atoms by element, for
    which they are hydrogen. Which isotope it is comes from the fragment name
    (`deuterium` / `tritium`), not from the anchor.
    """
    if locant_str is None:
        return None, None
    import re
    m = re.match(r'^([A-Z][a-z]?)(\d+)$', locant_str)
    if m:
        return _HYDROGEN_ISOTOPE_SYMBOLS.get(m.group(1), m.group(1)), int(m.group(2))
    # No number (bare element)
    return _HYDROGEN_ISOTOPE_SYMBOLS.get(locant_str, locant_str), None


def _parse_bond_range(range_str: str) -> Tuple[str, int, str, int]:
    """'C2 - C3' → ('C', 2, 'C', 3)"""
    import re
    m = re.match(r'^([A-Z][a-z]?)(\d+)\s*-\s*([A-Z][a-z]?)(\d+)$', range_str)
    if m:
        return m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    raise ValueError(f"Invalid bond range: {range_str}")


# ── TreeBuilder ───────────────────────────────────────────

class TreeBuilder:
    """AST → DecoderFragmentNode tree."""

    def __init__(self, ast: FragmentNode):
        self.ast = ast

    def build(self) -> DecoderFragmentNode:
        root = self._convert_node(self.ast, parent=None, is_root=True)
        return root

    def _convert_node(
        self,
        ast_node: FragmentNode,
        parent: Optional[DecoderFragmentNode],
        is_root: bool = False,
        at_locant: Optional[str] = None,
        via_locant: Optional[str] = None,
    ) -> DecoderFragmentNode:
        """Recursively convert an AST node into a DecoderFragmentNode."""

        name = ast_node.name
        original_name = name
        raw_base_name = strip_suffix(name)

        # smiles{...}
        raw_smiles = None
        if name.startswith("smiles{") and name.endswith("}"):
            raw_smiles = name[7:-1]
            norm_name = name
            frag_type = "functional_group"
        else:
            norm_name = normalize_name(name)
            frag_type = resolve_fragment_type(name)

        is_terminal_imino = (
            not is_root
            and raw_base_name == "imino"
            and (via_locant or ast_node.via_locant) is None
            and not ast_node.children
            and raw_smiles is None
        )
        if is_terminal_imino:
            norm_name = "imino"
            raw_smiles = "N"

        # Connection
        conn = None
        at_str = at_locant or ast_node.at_locant
        via_str = via_locant or ast_node.via_locant
        if parent is not None:
            p_elem, p_loc = _parse_locant_str(at_str)
            c_elem, c_loc = _parse_locant_str(via_str)
            # inter_bond: "double"/"triple" → "DOUBLE"/"TRIPLE", None → "SINGLE"
            if is_terminal_imino:
                bond_type = "DOUBLE"
            else:
                bond_type = ast_node.inter_bond.upper() if ast_node.inter_bond else "SINGLE"
            conn = ConnectionInfo(
                parent_element=p_elem,
                parent_locant=p_loc,
                child_element=c_elem,
                child_locant=c_loc,
                bond_type=bond_type,
            )

        node = DecoderFragmentNode(
            name=norm_name,
            original_name=original_name,
            fragment_type=frag_type,
            is_root=is_root,
            stereo=ast_node.stereo,
            at_stereo=ast_node.at_stereo,
            via_stereo=ast_node.via_stereo,
            atom_stereo=dict(ast_node.atom_stereo),
            inter_bond_stereo=ast_node.inter_bond_stereo,
            charge=ast_node.charge,
            at_charge=ast_node.at_charge,
            via_charge=ast_node.via_charge,
            atom_charge=dict(ast_node.atom_charge),
            isotope=ast_node.isotope,
            at_isotope=ast_node.at_isotope,
            via_isotope=ast_node.via_isotope,
            atom_isotope=dict(ast_node.atom_isotope),
            radical=ast_node.radical,
            at_radical=ast_node.at_radical,
            via_radical=ast_node.via_radical,
            atom_radical=dict(ast_node.atom_radical),
            connection=conn,
            parent=parent,
            raw_smiles=raw_smiles,
        )

        # Internal bonds (stereo optional; a 2-tuple without stereo is accepted)
        for entry in ast_node.internal_bonds:
            range_str = entry[0]
            bond_type = entry[1]
            bond_stereo = entry[2] if len(entry) >= 3 else None
            e1, l1, e2, l2 = _parse_bond_range(range_str)
            node.internal_bonds.append(
                InternalBond(e1, l1, e2, l2, bond_type, bond_stereo)
            )

        # Copy ring parts
        node.ring_parts = list(ast_node.ring_parts)

        # Children (with fold expansion)
        for child_ast in ast_node.children:
            fold = child_ast.fold_count
            for _ in range(fold):
                child_node = self._convert_node(
                    child_ast,
                    parent=node,
                    is_root=False,
                )
                node.children.append(child_node)

        return node


# ── Convenience functions ─────────────────────────────────

def build_tree(text: str) -> DecoderFragmentNode:
    """LAUGHS string → DecoderFragmentNode tree."""
    ast = parse(text)
    return TreeBuilder(ast).build()


def print_tree(node: DecoderFragmentNode, indent: int = 0):
    """Print the tree as text (for debugging)."""
    prefix = "  " * indent
    parts = [f"{prefix}{node.name}"]
    if node.original_name != node.name:
        parts.append(f"(was: {node.original_name})")
    parts.append(f"[{node.fragment_type}]")
    if node.connection:
        c = node.connection
        if c.parent_element:
            at_str = f"{c.parent_element}{c.parent_locant or ''}"
            parts.append(f"at={at_str}")
        if c.child_element:
            via_str = f"{c.child_element}{c.child_locant or ''}"
            parts.append(f"via={via_str}")
    if node.internal_bonds:
        bs = [f"{b.element1}{b.locant1}-{b.element2}{b.locant2}={b.bond_type}" for b in node.internal_bonds]
        parts.append(f"bonds=[{','.join(bs)}]")
    if node.ring_parts:
        rps = [f"{rp.ring_type}({len(rp.atoms)})" for rp in node.ring_parts]
        parts.append(f"rings=[{','.join(rps)}]")
    print(" ".join(parts))
    for child in node.children:
        print_tree(child, indent + 1)
