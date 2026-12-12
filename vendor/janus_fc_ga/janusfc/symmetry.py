"""Carbazole 3,6-symmetry test (RDKit only, no models).

The symmetry constraint started life as a hard gate in fc1/fc2 and was demoted to
a +2 % soft bonus in fc3 — the hard gate cut the double-hit rate from 28 % to 16 %
and, worse, rejected 25/188 (13 %) of the user's own literature truths, all of
which are asymmetric single-wing molecules.  Keep it soft.
"""
from __future__ import annotations

from collections import Counter

CARBAZOLE = None


def _pattern():
    global CARBAZOLE
    if CARBAZOLE is None:
        from rdkit import Chem
        CARBAZOLE = Chem.MolFromSmarts("[nX3,nH]1c2ccccc2c2ccccc12")
    return CARBAZOLE


def carbazole_36_symmetric(mol_or_smiles) -> bool | None:
    """True / False, or None when the molecule has no carbazole core.

    Symmetric == exocyclic substituents on the carbazole ring carbons are
    pairwise equivalent (0, 2 identical, or 4 as two identical pairs).
    """
    from rdkit import Chem
    from rdkit.Chem import RWMol

    mol = (Chem.MolFromSmiles(mol_or_smiles)
           if isinstance(mol_or_smiles, str) else mol_or_smiles)
    if mol is None:
        return None
    pm = mol.GetSubstructMatch(_pattern())
    if not pm:
        return None
    pm_set = set(pm)

    frags = []
    for pa in pm:
        a = mol.GetAtomWithIdx(pa)
        if a.GetSymbol() != "C":
            continue
        ext = [n for n in a.GetNeighbors() if n.GetIdx() not in pm_set]
        if not ext:
            continue
        eidx = ext[0].GetIdx()
        frag = RWMol(mol)
        frag.RemoveBond(pa, eidx)
        seen, stack, frag_atoms = {eidx}, [eidx], [eidx]
        while stack:
            cur = stack.pop()
            for nb in frag.GetAtomWithIdx(cur).GetNeighbors():
                if nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx())
                    frag_atoms.append(nb.GetIdx())
                    stack.append(nb.GetIdx())
        keep = set(frag_atoms) | {pa}
        for ai in sorted(set(range(frag.GetNumAtoms())) - keep, reverse=True):
            frag.RemoveAtom(ai)
        for ac in frag.GetAtoms():
            ac.SetNumExplicitHs(0)
        try:
            frags.append(Chem.MolToSmiles(frag))
        except Exception:
            return None

    n = len(frags)
    if n == 0:
        return True
    if n == 2:
        return frags[0] == frags[1]
    if n == 4:
        return all(v == 2 for v in Counter(frags).values())
    return False
