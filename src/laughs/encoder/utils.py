import re
from typing import List

from rdkit import Chem

from ..common.fragments import strip_suffix  # noqa: F401


def _expand_condensed_hydrogen(mol: Chem.Mol) -> Chem.Mol:
    """Give condensed hydrogen molecules (`[HH]`) a real second atom.

    RDKit reads `[HH]` as one hydrogen atom carrying an implicit H, so the
    fragmenter only ever sees a single atom and names the whole thing
    `hydrogen`, which decodes back to a lone `[H]`. The two-atom spelling
    `[H][H]` already round-trips as `hydrogen ( at H hydrogen )`, so promote
    the implicit partner to an explicit atom.
    """
    targets = [atom.GetIdx() for atom in mol.GetAtoms()
               if atom.GetAtomicNum() == 1 and atom.GetTotalNumHs() > 0]
    if not targets:
        return mol
    return Chem.AddHs(mol, onlyOnAtoms=targets)


def prepare_mol(smiles: str, preserve_stereo: bool = False) -> Chem.Mol:
    """Parse SMILES, optionally remove stereochemistry, and kekulize.

    Args:
        smiles: input SMILES string.
        preserve_stereo: when True (stereo mode), keep R/S chiral tags and
            E/Z bond stereo intact and assign CIP descriptors via
            `Chem.AssignStereochemistry`. When False (default non-mode),
            strip all stereochemistry — current behavior.
    """
    text = (smiles or "").strip()
    if not text:
        return None

    mol = Chem.MolFromSmiles(text)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = _expand_condensed_hydrogen(mol)

    if preserve_stereo:
        # Make sure CIP codes (R/S, E/Z) are computed and cached as atom/bond
        # properties so the writer can read them later without recomputing.
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    else:
        Chem.RemoveStereochemistry(mol)

    # Store aromatic atom indices BEFORE kekulization
    aromatic_atoms = set()
    for atom in mol.GetAtoms():
        if atom.GetIsAromatic():
            aromatic_atoms.add(atom.GetIdx())

    # Kekulize to get explicit single/double bonds
    Chem.Kekulize(mol, clearAromaticFlags=True)

    # Different RDKit versions pick different equivalent kekulé forms for the
    # same aromatic system. When the chosen form places double bonds on
    # ring-fusion (bridgehead-bridgehead) edges, the bonds in the shared
    # edge differ from what the decoder reconstructs after re-aromatization,
    # which can produce a wrong canonical SMILES. Rotate the alternation in
    # such rings so fusion edges become single — equivalent kekulé form,
    # but stable across RDKit versions.
    _normalize_bridgehead_kekule(mol, aromatic_atoms)

    # Store aromatic info as molecule property (for later use)
    # Note: property name must NOT start with underscore (RDKit excludes them from GetPropsAsDict)
    mol.SetProp("AromaticAtomIndices", ",".join(str(x) for x in aromatic_atoms) if aromatic_atoms else "")

    return mol


def _try_flip_ring_kekule(mol: Chem.Mol, ring_atoms) -> bool:
    """Flip a single aromatic ring's kekulé alternation in place.

    Only flips when the ring has a strictly alternating single/double pattern
    along its cyclic order — that's the only case where a wholesale swap
    yields another valid kekulé without breaking valence at any atom in the
    ring.
    """
    n = len(ring_atoms)
    if n < 4 or n % 2 != 0:
        return False

    ring_bonds = []
    for i in range(n):
        a1 = ring_atoms[i]
        a2 = ring_atoms[(i + 1) % n]
        bond = mol.GetBondBetweenAtoms(a1, a2)
        if bond is None:
            return False
        ring_bonds.append(bond)

    valid_types = {Chem.BondType.SINGLE, Chem.BondType.DOUBLE}
    bond_types = [b.GetBondType() for b in ring_bonds]
    if not all(bt in valid_types for bt in bond_types):
        return False
    for i in range(n):
        if bond_types[i] == bond_types[(i + 1) % n]:
            return False

    for bond in ring_bonds:
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            bond.SetBondType(Chem.BondType.SINGLE)
        else:
            bond.SetBondType(Chem.BondType.DOUBLE)

    return True


def _normalize_bridgehead_kekule(mol: Chem.Mol, aromatic_atoms: set):
    """Prefer single bonds at ring-fusion (bridgehead-bridgehead) edges.

    Scans each fully-aromatic ring; if it has a double bond between two
    bridgehead atoms (atoms shared with another ring), tries to flip the
    ring's alternation so that edge becomes single. The flip is only applied
    when the ring's pattern is strictly alternating — that guarantees the
    swap produces another valid kekulé form. Adjacent rings naturally pick
    up the new shared-bond state.
    """
    ring_info = mol.GetRingInfo()
    rings = list(ring_info.AtomRings())
    if not rings:
        return

    atom_ring_count: dict = {}
    for ring in rings:
        for atom_idx in ring:
            atom_ring_count[atom_idx] = atom_ring_count.get(atom_idx, 0) + 1
    bridgeheads = {a for a, c in atom_ring_count.items() if c > 1}
    if not bridgeheads:
        return

    for ring in rings:
        if not all(a in aromatic_atoms for a in ring):
            continue

        # Skip rings that contain an adjacent same-heteroatom pair (N-N,
        # O-O, S-S). Flipping the alternation in such a ring moves the
        # double off the bridgehead onto a heteroatom-heteroatom edge —
        # but if the input had an explicit non-aromatic bond there
        # (e.g. an N=N azo bridge), the flip silently re-places the
        # double on the wrong edge and the molecule round-trips with the
        # azo group displaced. Better to leave the kekulization alone in
        # those topologies.
        has_same_hetero_edge = False
        for i in range(len(ring)):
            a1 = ring[i]
            a2 = ring[(i + 1) % len(ring)]
            sym1 = mol.GetAtomWithIdx(a1).GetSymbol()
            sym2 = mol.GetAtomWithIdx(a2).GetSymbol()
            if sym1 == sym2 and sym1 in ('N', 'Se'):
                has_same_hetero_edge = True
                break
        if has_same_hetero_edge:
            continue

        has_bad_edge = False
        for i in range(len(ring)):
            a1 = ring[i]
            a2 = ring[(i + 1) % len(ring)]
            if a1 in bridgeheads and a2 in bridgeheads:
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is not None and bond.GetBondType() == Chem.BondType.DOUBLE:
                    has_bad_edge = True
                    break

        if has_bad_edge:
            _try_flip_ring_kekule(mol, ring)


def get_aromatic_atoms(mol: Chem.Mol) -> set:
    """Get the set of aromatic atom indices (stored before kekulization)."""
    if mol is None:
        return set()
    prop = mol.GetPropsAsDict().get("AromaticAtomIndices", "")
    if not prop:
        return set()
    return set(int(x) for x in prop.split(",") if x)


def get_connection_label_count(smiles: str) -> int:
    """Count connection labels [N*] in SMILES."""
    return len(re.findall(r'\[\d+\*\]', smiles))


def get_heavy_atom_count(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return 0
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)


def get_atomic_numbers_sorted(smiles: str) -> List[int]:
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return []
    return sorted([atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1], reverse=True)