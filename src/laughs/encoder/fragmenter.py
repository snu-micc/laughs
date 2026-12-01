from rdkit import Chem

from .patterns import FUNCTIONAL_GROUP_SMARTS
from .utils import prepare_mol

# Saturated carbon chain patterns - these will be handled specially
# to find the longest main chain instead of greedy first-match
SP3_CARBON_CHAIN_PATTERNS = {
    "decyl", "nonyl", "octyl", "heptyl", "hexyl",
    "pentyl", "butyl", "propyl", "ethyl",
    "methyl1", "methyl2", "methyl3", "methyl4",
}

def _compile_patterns():
    """Compile every SMARTS in the table once, at import time.

    `fragmentation()` runs the whole table against each molecule, so parsing
    ~200 SMARTS per call was pure repeated work — it dominated encode time
    (13.7 -> 10.0 ms/mol just from hoisting it out). Query mols are only read
    by `GetSubstructMatches`, so a single shared compile is safe.

    Returns a flat list of `(fragment_name, query_mol, smarts_string)`; a
    name that owns several SMARTS (unsaturated chains list one per bond
    position) simply contributes several entries. Unparseable SMARTS are
    dropped here rather than per molecule.

    NOTE: this snapshots `FUNCTIONAL_GROUP_SMARTS` at import. Mutating that
    table afterwards (tests, experiments) will not be picked up unless this
    is re-run.
    """
    compiled = []
    for fg_name, smarts in FUNCTIONAL_GROUP_SMARTS.items():
        variants = smarts if isinstance(smarts, (list, tuple)) else (smarts,)
        for variant in variants:
            pattern = Chem.MolFromSmarts(variant)
            if pattern is None:
                continue
            compiled.append((fg_name, pattern, variant))
    return compiled


_COMPILED_PATTERNS = _compile_patterns()

# Map chain length to pattern name
# Named up to C20. Longer chains fall through to the generic `chain<N>` form,
# which the decoder builds from the number itself
# (`templates._build_generic_chain_template`). Naming them here while the name
# tables and templates stop at C20 produced `Unknown laughs fragment:
# pentacosyl` and friends — 522 corpus molecules, every one a C21-C30 chain.
CHAIN_LENGTH_TO_NAME = {
    20: "icosyl", 19: "nonadecyl", 18: "octadecyl", 17: "heptadecyl",
    16: "hexadecyl", 15: "pentadecyl", 14: "tetradecyl", 13: "tridecyl",
    12: "dodecyl", 11: "undecyl",
    10: "decyl", 9: "nonyl", 8: "octyl", 7: "heptyl",
    6: "hexyl", 5: "pentyl", 4: "butyl", 3: "propyl", 2: "ethyl",
}


# Stems for chains named by their unsaturation. Anything longer than this is
# left to the saturated-chain path, which is what already happens today.
_UNSATURATED_CHAIN_STEMS = {
    2: "eth", 3: "prop", 4: "but", 5: "pent",
    6: "hex", 7: "hept", 8: "oct", 9: "non", 10: "dec",
}


def _unsaturated_chain_name(length: int, has_double: bool, has_triple: bool):
    """`hexenyl` / `hexynyl` / `hexenynyl` — or None if the chain has no name."""
    stem = _UNSATURATED_CHAIN_STEMS.get(length)
    if stem is None or not (has_double or has_triple):
        return None
    if has_double and has_triple:
        # Both bonds need four carbons: in `C=C#C` the middle carbon would
        # carry five bonds. `ethenynyl` / `propenynyl` name nothing, and no
        # template answers to them.
        if length < 4:
            return None
        return f"{stem}enynyl"
    return f"{stem}enyl" if has_double else f"{stem}ynyl"


def _unsaturated_chain_matches(mol):
    """Maximal non-ring carbon chains that carry a double or triple bond.

    One name for the whole chain, however many multiple bonds it holds. The
    per-position SMARTS this replaces could only describe ONE bond, so a chain
    with two of them matched no full-length pattern and came apart: hexa-1,3-
    diene encoded as `butene ( at C1 - C2 double ) ( at C1 ethenyl via C1 )`,
    two fragments for one chain. The positions ride in internal-bond clauses,
    which the writer already emits and the decoder already reads as a list.

    Returned as ordinary candidate matches, so the existing largest-match-first
    selection arbitrates between these and every other pattern.
    """
    def _carries_hetero_multiple_bond(atom):
        """Is this carbon the C of a C=O / C=S / C#N style group?

        Such a carbon belongs to a functional group, which takes priority over
        the chain. If the chain claims it, `carbonyl` overlaps an assigned atom
        and can no longer match, and nothing else names the oxygen: `oxo`
        excludes an acyclic sp2 carbon's oxygen by design, since `carbonyl` is
        the name for that one. The oxygen then falls back to raw SMILES:

            C=CC(=O)CC  ->  pentene ( at C1 - C2 double )
                                    ( at C3 double smiles { [O] } )
        """
        for bond in atom.GetBonds():
            if bond.GetBondTypeAsDouble() < 2.0:
                continue
            other = bond.GetOtherAtom(atom)
            if other.GetAtomicNum() not in (0, 6):
                return True
        return False

    neighbours = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.IsInRing():
            continue
        if _carries_hetero_multiple_bond(atom):
            continue
        neighbours[atom.GetIdx()] = [
            nbr.GetIdx() for nbr in atom.GetNeighbors()
            if (nbr.GetAtomicNum() == 6 and not nbr.IsInRing()
                and not _carries_hetero_multiple_bond(nbr))
        ]
    if not neighbours:
        return []

    limit = max(_UNSATURATED_CHAIN_STEMS)

    def bond_order(a, b):
        bond = mol.GetBondBetweenAtoms(a, b)
        return bond.GetBondTypeAsDouble() if bond is not None else 1.0

    best = {}
    for start in neighbours:
        # Longest simple path from this atom, capped at the longest name we
        # have. Chains are short, so the exhaustive walk stays cheap.
        stack = [(start, [start])]
        while stack:
            current, path = stack.pop()
            extended = False
            if len(path) < limit:
                for nbr in neighbours[current]:
                    if nbr not in path:
                        stack.append((nbr, path + [nbr]))
                        extended = True
            if extended:
                continue
            has_double = any(bond_order(path[i], path[i + 1]) == 2.0
                             for i in range(len(path) - 1))
            has_triple = any(bond_order(path[i], path[i + 1]) == 3.0
                             for i in range(len(path) - 1))
            name = _unsaturated_chain_name(len(path), has_double, has_triple)
            if name is None:
                continue
            key = frozenset(path)
            if key not in best:
                best[key] = name
    return [(name, set(atoms), "") for atoms, name in best.items()]


def _find_longest_carbon_chain(mol, unassigned_sp3_carbons: set) -> list:
    """
    Find the longest path through unassigned sp3 carbons.
    When multiple paths have the same length, prefer the path that includes
    carbons connected to more non-carbon atoms (functional groups).

    Args:
        mol: RDKit molecule
        unassigned_sp3_carbons: Set of atom indices that are unassigned sp3 carbons

    Returns:
        List of atom indices representing the longest chain
    """
    if not unassigned_sp3_carbons:
        return []

    # Build adjacency list for unassigned sp3 carbons
    adj = {idx: [] for idx in unassigned_sp3_carbons}
    for idx in unassigned_sp3_carbons:
        atom = mol.GetAtomWithIdx(idx)
        for neighbor in atom.GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx in unassigned_sp3_carbons:
                # Check if bond is single (sp3-sp3 connection)
                bond = mol.GetBondBetweenAtoms(idx, n_idx)
                if bond and bond.GetBondType() == Chem.BondType.SINGLE:
                    adj[idx].append(n_idx)

    # Calculate external connection score for each carbon
    # Higher score = more connections to non-sp3-carbon atoms (functional groups)
    def get_external_score(atom_idx):
        """Count connections to atoms outside the sp3 carbon set."""
        atom = mol.GetAtomWithIdx(atom_idx)
        score = 0
        for neighbor in atom.GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx not in unassigned_sp3_carbons:
                score += 1
        return score

    def get_path_score(path):
        """Score a path by total external connections."""
        return sum(get_external_score(idx) for idx in path)

    # Find all longest paths using DFS from each node
    def dfs_all_longest(start, visited):
        """DFS to find all longest paths from start node."""
        best_paths = [[start]]
        best_len = 1

        for neighbor in adj[start]:
            if neighbor not in visited:
                visited.add(neighbor)
                sub_paths = dfs_all_longest(neighbor, visited)
                for sub_path in sub_paths:
                    new_path = [start] + sub_path
                    if len(new_path) > best_len:
                        best_paths = [new_path]
                        best_len = len(new_path)
                    elif len(new_path) == best_len:
                        best_paths.append(new_path)
                visited.remove(neighbor)

        return best_paths

    # Collect all longest paths from all starting points
    all_longest_paths = []
    max_len = 0

    for start in unassigned_sp3_carbons:
        paths = dfs_all_longest(start, {start})
        for path in paths:
            if len(path) > max_len:
                all_longest_paths = [path]
                max_len = len(path)
            elif len(path) == max_len:
                all_longest_paths.append(path)

    if not all_longest_paths:
        return []

    # Among all longest paths, choose the one with highest external score
    best_path = max(all_longest_paths, key=get_path_score)
    return best_path


def _get_methyl_type(mol, atom_idx: int) -> str:
    """Name a lone carbon by how many heavy neighbours it has: methyl1 has
    one attachment, methyl4 has four.

    This used to count hydrogens instead (H3 -> methyl1, H2 -> methyl2, ...).
    For a filled-valence carbon the two agree exactly, since every slot not
    taken by a neighbour holds an H. A radical carbon breaks that: •CH2-R has
    one attachment but two hydrogens, so the H count named it `methyl2` and
    claimed an attachment it does not have —

        [CH2]S(=O)(=O)C -> sulfonyl ( at S methyl1 ) ( at S methyl2 via C1 radical1 )

    where both carbons in fact carry a single bond to the same sulfur.
    Counting attachments directly says what the name means, and leaves every
    saturated carbon exactly where it was.
    """
    atom = mol.GetAtomWithIdx(atom_idx)
    heavy_neighbours = atom.GetTotalDegree() - atom.GetTotalNumHs()
    if heavy_neighbours <= 1:
        return "methyl1"
    elif heavy_neighbours == 2:
        return "methyl2"
    elif heavy_neighbours == 3:
        return "methyl3"
    else:
        return "methyl4"


def fragmentation(smiles: str, return_atom_map: bool = False,
                  preserve_stereo: bool = False):
    """Fragment a SMILES string into functional groups and linkers.

    Args:
        smiles (str): The SMILES string to fragment.
        return_atom_map (bool): If True, also return a mapping from each
            fragment's final name to the list of original parent-molecule
            atom indices belonging to that fragment. Default False preserves
            the original dict-only return signature.
        preserve_stereo (bool): Forwarded to prepare_mol — keeps stereo
            information when True so resulting fragment SMILES retain
            chiral tags and bond geometry.
    Returns:
        dict, or (dict, dict) if return_atom_map is True:
            - result: name -> SMILES with indexed dummy atoms at cuts.
            - atom_map: name -> sorted list of parent atom indices (same names
              as in result).
    """

    mol = prepare_mol(smiles, preserve_stereo=preserve_stereo)
    atom_map: dict = {}

    result = {}
    bond_index = 1

    # Find all functional group matches
    # Separate sp3 carbon chain patterns from other patterns
    fg_matches = []
    sp3_carbon_matches = []

    # Patterns are pre-compiled at import (see `_compile_patterns`). A name
    # may own SEVERAL SMARTS — unsaturated chains list one per double/triple
    # bond position — and each contributes its own entry here; they all yield
    # the same fragment name, and the position is recovered later from the
    # fragment's own locants.
    for fg_name, pattern, variant in _COMPILED_PATTERNS:
        for match in mol.GetSubstructMatches(pattern):
            if fg_name in SP3_CARBON_CHAIN_PATTERNS:
                sp3_carbon_matches.append((fg_name, set(match), variant))
            else:
                fg_matches.append((fg_name, set(match), variant))

    # Whole unsaturated chains, named for everything they carry.
    fg_matches.extend(_unsaturated_chain_matches(mol))

    # Sort by size (larger groups first) to prioritize more specific matches
    fg_matches.sort(key=lambda x: len(x[1]), reverse=True)

    # Track which atoms have been assigned to a functional group
    assigned_atoms = set()
    selected_matches = []

    # First pass: match all non-sp3-carbon-chain patterns
    for fg_name, atom_set, smarts in fg_matches:
        # Skip if any atom is already assigned
        if atom_set & assigned_atoms:
            continue
        assigned_atoms.update(atom_set)
        selected_matches.append((fg_name, atom_set, smarts))

    # Second pass: find longest chain through unassigned sp3 carbons
    # Collect unassigned sp3 carbon atoms
    unassigned_sp3_carbons = set()
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if idx in assigned_atoms:
            continue
        # Check if sp3 carbon (X4 = 4 connections, not in ring for chain detection)
        if atom.GetAtomicNum() == 6 and atom.GetHybridization() == Chem.HybridizationType.SP3:
            if not atom.IsInRing():
                unassigned_sp3_carbons.add(idx)

    # Process sp3 carbons iteratively: find longest chain, assign, repeat
    while unassigned_sp3_carbons:
        longest_chain = _find_longest_carbon_chain(mol, unassigned_sp3_carbons)

        if len(longest_chain) >= 2:
            # Assign the chain as carbon chain fragment
            chain_atoms = set(longest_chain)
            chain_length = len(longest_chain)
            if chain_length in CHAIN_LENGTH_TO_NAME:
                chain_name = CHAIN_LENGTH_TO_NAME[chain_length]
            else:
                chain_name = f"chain{chain_length}"

            # Get SMARTS for this chain (use the generic one)
            chain_smarts = FUNCTIONAL_GROUP_SMARTS.get(chain_name, "")
            selected_matches.append((chain_name, chain_atoms, chain_smarts))
            assigned_atoms.update(chain_atoms)
            unassigned_sp3_carbons -= chain_atoms
        elif len(longest_chain) == 1:
            # Single carbon - assign as methyl
            carbon_idx = longest_chain[0]
            methyl_type = _get_methyl_type(mol, carbon_idx)
            methyl_smarts = FUNCTIONAL_GROUP_SMARTS.get(methyl_type, "")
            selected_matches.append((methyl_type, {carbon_idx}, methyl_smarts))
            assigned_atoms.add(carbon_idx)
            unassigned_sp3_carbons.remove(carbon_idx)
        else:
            # No more carbons to process
            break

    # Find bonds to cut (bonds between assigned and unassigned atoms, or between different groups)
    bonds_to_cut = []
    atom_to_group = {}

    for idx, (fg_name, atom_set, smarts) in enumerate(selected_matches):
        for atom_idx in atom_set:
            atom_to_group[atom_idx] = idx

    # Build ring system membership for each atom
    # Atoms in the same ring system share at least one ring
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    
    # Assign each atom to a ring system ID using union-find approach
    atom_to_ring_system = {}
    ring_system_id = 0
    
    for ring_atoms in atom_rings:
        # Check if any atom in this ring already has a ring system ID
        existing_ids = set()
        for atom_idx in ring_atoms:
            if atom_idx in atom_to_ring_system:
                existing_ids.add(atom_to_ring_system[atom_idx])
        
        if existing_ids:
            # Merge all existing IDs to the smallest one
            target_id = min(existing_ids)
            for atom_idx in ring_atoms:
                atom_to_ring_system[atom_idx] = target_id
            # Update all atoms with other IDs to target_id
            for old_id in existing_ids:
                if old_id != target_id:
                    for atom_idx, sys_id in atom_to_ring_system.items():
                        if sys_id == old_id:
                            atom_to_ring_system[atom_idx] = target_id
        else:
            # New ring system
            for atom_idx in ring_atoms:
                atom_to_ring_system[atom_idx] = ring_system_id
            ring_system_id += 1

    # Collect all ring atoms for exocyclic bond detection
    all_ring_atoms = set()
    for ring_atoms in atom_rings:
        all_ring_atoms.update(ring_atoms)

    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()

        # Never cut ring bonds
        if bond.IsInRing():
            continue

        begin_group = atom_to_group.get(begin_idx, -1)
        end_group = atom_to_group.get(end_idx, -1)

        # Cut bond if atoms belong to different groups or one is unassigned
        if begin_group != end_group:
            bonds_to_cut.append((bond.GetIdx(), begin_idx, end_idx, bond_index))
            bond_index += 1
            continue

        # Also cut bonds between different ring systems (even if both unassigned)
        begin_ring_sys = atom_to_ring_system.get(begin_idx, -1)
        end_ring_sys = atom_to_ring_system.get(end_idx, -1)

        # Cut if both atoms are in rings but in different ring systems
        if begin_ring_sys != -1 and end_ring_sys != -1 and begin_ring_sys != end_ring_sys:
            bonds_to_cut.append((bond.GetIdx(), begin_idx, end_idx, bond_index))
            bond_index += 1
            continue

        # Cut exocyclic bonds: bonds between ring atom and non-ring atom
        # This handles cases like =CH-CN attached to a ring (exocyclic double bonds)
        begin_in_ring = begin_idx in all_ring_atoms
        end_in_ring = end_idx in all_ring_atoms
        if begin_in_ring != end_in_ring:
            bonds_to_cut.append((bond.GetIdx(), begin_idx, end_idx, bond_index))
            bond_index += 1

    # If no functional groups found AND no bonds to cut, return the original molecule
    if not selected_matches and not bonds_to_cut:
        atom_map["unknown"] = list(range(mol.GetNumAtoms()))
        # In stereo mode, also embed atom-map nums so the writer can recover
        # local→orig CIP info via `FragmentNode._local_to_orig`. Without
        # this, polycyclic molecules that don't fragment (single-piece
        # `unknown`) silently lose all chiral / E-Z information.
        if preserve_stereo:
            stereo_mol = Chem.Mol(mol)
            for atom in stereo_mol.GetAtoms():
                atom.SetAtomMapNum(atom.GetIdx() + 1)
            single_smi = Chem.MolToSmiles(stereo_mol)
        else:
            single_smi = smiles
        if return_atom_map:
            return {"unknown": single_smi}, atom_map
        return {"unknown": single_smi}

    # Fragment the molecule
    if bonds_to_cut:
        # Create a copy of the molecule to edit
        edit_mol = Chem.RWMol(mol)

        # Add dummy atoms and replace bonds
        dummy_map = {}  # (atom_idx, bond_idx) -> dummy_atom_idx

        for bond_idx, begin_idx, end_idx, label in bonds_to_cut:
            # Add dummy atoms for both ends
            dummy1 = edit_mol.AddAtom(Chem.Atom(0))  # Dummy atom (*)
            dummy2 = edit_mol.AddAtom(Chem.Atom(0))

            # Set isotope label to distinguish connection points
            edit_mol.GetAtomWithIdx(dummy1).SetIsotope(label)
            edit_mol.GetAtomWithIdx(dummy2).SetIsotope(label)

            dummy_map[(begin_idx, label)] = dummy1
            dummy_map[(end_idx, label)] = dummy2

        # Get bond info before removing
        bonds_info = []
        for bond_idx, begin_idx, end_idx, label in bonds_to_cut:
            bond = mol.GetBondWithIdx(bond_idx)
            bond_type = bond.GetBondType()
            bonds_info.append((begin_idx, end_idx, label, bond_type))

        # Remove original bonds and add new ones with dummy atoms
        for begin_idx, end_idx, label, bond_type in bonds_info:
            edit_mol.RemoveBond(begin_idx, end_idx)
            edit_mol.AddBond(begin_idx, dummy_map[(begin_idx, label)], bond_type)
            edit_mol.AddBond(end_idx, dummy_map[(end_idx, label)], bond_type)

        # Get fragments with atom mapping to track original indices
        frag_atom_indices = Chem.GetMolFrags(edit_mol, asMols=False, sanitizeFrags=False)
        frags = Chem.GetMolFrags(edit_mol, asMols=True, sanitizeFrags=False)

        # Map fragments back to functional groups using original atom indices
        for frag, frag_indices in zip(frags, frag_atom_indices):
            # Get original atom indices (excluding dummy atoms which have indices >= mol.GetNumAtoms())
            orig_atoms_in_frag = set(idx for idx in frag_indices if idx < mol.GetNumAtoms())

            # In stereo mode we need each fragment-local atom to remember
            # which original-mol atom it came from. Embedding atom-map nums
            # ([C:N]) is the easiest way: RDKit preserves them across
            # MolToSmiles round-trips so a later re-parse can still recover
            # local→orig from atom.GetAtomMapNum(). N = orig_idx + 1 so 0
            # stays available as the "no mapping" sentinel.
            if preserve_stereo:
                for local_idx, edit_idx in enumerate(frag_indices):
                    if edit_idx < mol.GetNumAtoms():
                        frag.GetAtomWithIdx(local_idx).SetAtomMapNum(edit_idx + 1)

            # Try to identify which group this fragment belongs to
            try:
                frag_smiles = Chem.MolToSmiles(frag)
            except Exception:
                frag_smiles = Chem.MolToSmiles(frag, canonical=False)

            found_group = False

            for fg_name, atom_set, smarts in selected_matches:
                # Check if this fragment contains the atoms from this functional group
                if atom_set <= orig_atoms_in_frag:
                    if fg_name in result:
                        # Append number if duplicate
                        count = 1
                        new_name = f"{fg_name}_{count}"
                        while new_name in result:
                            count += 1
                            new_name = f"{fg_name}_{count}"
                        result[new_name] = frag_smiles
                        atom_map[new_name] = list(frag_indices)
                    else:
                        result[fg_name] = frag_smiles
                        atom_map[fg_name] = list(frag_indices)
                    found_group = True
                    break

            if not found_group:
                # Label as unknown
                if "unknown" in result:
                    count = 1
                    new_name = f"unknown_{count}"
                    while new_name in result:
                        count += 1
                        new_name = f"unknown_{count}"
                    result[new_name] = frag_smiles
                    atom_map[new_name] = list(frag_indices)
                else:
                    result["unknown"] = frag_smiles
                    atom_map["unknown"] = list(frag_indices)
    else:
        # No bonds to cut, just return the matched groups
        for fg_name, atom_set, smarts in selected_matches:
            result[fg_name] = smiles
            atom_map[fg_name] = sorted(atom_set)

    if return_atom_map:
        return result, atom_map
    return result

