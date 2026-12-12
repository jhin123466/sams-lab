"""Fitness mathematics shared by all scorers.

The GA maximises a *product* of independent preference factors.  Product form is
deliberate: a candidate must be acceptable on every axis, and a single zero kills
the molecule (which is also why a broken factor silently zeroes a whole run — see
docs/workflow.md §6, pit #2).

    fitness = f_homo × f_dip × f_sa × f_sym × f_novelty

Only `f_homo` and `f_dip` need surrogate models; `f_sa`, `f_sym`, `f_novelty`
are RDKit-only and therefore always reproducible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

@dataclass(frozen=True)
class FitnessParams:
    homo_target: float = -5.35      # eV, FT-head scale (not DFT scale: +0.083 bias)
    homo_sigma: float = 0.15
    dipole_lo: float = 2.5          # D, calibrated dipole band
    dipole_hi: float = 3.5
    dipole_out: float = 0.3         # step gate value outside the band
    sa_easy: float = 3.0
    sa_hard: float = 5.0
    tanimoto_ref: float = 0.85      # > this similarity to a known molecule -> penalise
    tanimoto_floor: float = 0.3
    sym_bonus: float = 1.02         # 3,6-symmetric carbazole gets a soft bonus

    def with_(self, **kw) -> "FitnessParams":
        return replace(self, **kw)


def gauss(x: float, mu: float, sigma: float) -> float:
    return float(math.exp(-0.5 * ((x - mu) / sigma) ** 2))


def f_homo(homo: float, p: FitnessParams) -> float:
    if homo is None or not math.isfinite(homo):
        return 0.0
    return gauss(homo, p.homo_target, p.homo_sigma)


def f_dipole(dip: float, p: FitnessParams) -> float:
    if dip is None or not math.isfinite(dip):
        return 0.0
    return 1.0 if (p.dipole_lo <= dip <= p.dipole_hi) else p.dipole_out


def f_sa(sa: float, p: FitnessParams) -> float:
    if sa is None or not math.isfinite(sa):
        return 0.0
    if sa <= p.sa_easy:
        return 1.0
    return max(0.0, (p.sa_hard - sa) / (p.sa_hard - p.sa_easy))


def f_novelty(smiles: str, ref_fps, p: FitnessParams) -> float:
    """Linear penalty once Morgan2/2048 Tanimoto to the reference set exceeds ref."""
    if ref_fps is None or len(ref_fps) == 0:
        return 1.0
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return 1.0
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    sim = float(max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)))
    if sim <= p.tanimoto_ref:
        return 1.0
    t = (sim - p.tanimoto_ref) / (1.0 - p.tanimoto_ref)
    return p.tanimoto_floor + (1.0 - p.tanimoto_floor) * (1.0 - t)


def compose(homo, dip, sa, f_sym: float, p: FitnessParams) -> dict:
    fh, fd, fs = f_homo(homo, p), f_dipole(dip, p), f_sa(sa, p)
    return {
        "f_homo": fh, "f_dip": fd, "f_sa": fs, "f_sym": f_sym,
        "fitness": fh * fd * fs * f_sym,
    }


def load_reference_fps(path) -> Sequence:
    """Load Morgan fingerprint matrix (joblib) used for the novelty penalty."""
    import joblib
    return joblib.load(str(path))


def fingerprints(smiles_list: Iterable[str]):
    """Build the reference fingerprint matrix from SMILES (no joblib needed)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    fps = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    return fps          # plain list: BulkTanimotoSimilarity needs ExplicitBitVect
