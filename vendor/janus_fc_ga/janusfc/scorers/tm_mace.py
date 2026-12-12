#!/usr/bin/env python3
"""HPC scorer for JANUS fc1 (fixed-core carbazole round; cloned from liu 2026-09-02):
fitness = G_homo(FT-TM; -5.4, sigma 0.2) * G_dipole(MACE*0.54+2.01; 3.0, sigma 0.5)
        * SA_bump * MW_bump(550/750) * f_sym
filter  = true-acid anchor (phosphonic diacid / carboxylic acid) reachable via
          aromatic-or-resonance-stable ring path, no enamines, no carbazole lock
          (scaffold-open), multi-P allowed, <=60 heavy atoms, neutral, <=10 rings.
MACE calibration: dip_cal = 0.54 * MACE + 2.01 (2026-08-31 fit, 185 mols).
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit.Chem import Descriptors

from janusfc.config import WORKDIR, FT_HEAD, MACE_DIR, NOVELTY_FPS

R = WORKDIR
os.environ.setdefault("MACE_SAMS_DIR", str(MACE_DIR))
os.environ.setdefault("TM_ROOT", str(R))

from janusfc.scorers import tm_engine as US

HOMO_TARGET = -5.5
HOMO_SIGMA = 0.15
DIPOLE_TARGET = 3.0
DIPOLE_LO = 2.5              # step gate: in [LO,HI] -> 1.0, outside -> 0.3
DIPOLE_HI = 3.5
DIPOLE_OUT = 0.3
SA_EASY = 3.0
SA_HARD = 5.0
DIP_A, DIP_B = 0.54, 2.01     # MACE affine shrinkage calibration
TRAIN_MEAN = US.TRAIN_MEAN
TRAIN_STD = US.TRAIN_STD

# Tanimoto novelty penalty vs known molecules (user truths + commercial)
TANIMOTO_REF = 0.85           # > this similarity -> penalised
TANIMOTO_FLOOR = 0.3          # penalty factor at similarity 1.0
try:
    import joblib
    _ref_fps = joblib.load(str(NOVELTY_FPS))
    print(f"[liu-scorer] novelty refs: {_ref_fps.shape[0] if hasattr(_ref_fps,'shape') else len(_ref_fps)}", flush=True)
except Exception as e:
    _ref_fps = None
    print(f"[liu-scorer] no novelty refs: {e}", flush=True)

US._lazy_init()
_tm = US._tm
_mace = US._mace
_device = US._device
_rdkit = US._rdkit

# ---- FT weights ----
_FT = torch.load(str(FT_HEAD), map_location="cpu", weights_only=False)
_tm.load_state_dict(_FT, strict=True)
_tm.eval()
print("[liu-scorer] FT weights loaded", flush=True)


def _gauss(x, mu, sigma):
    return float(math.exp(-0.5 * ((x - mu) / sigma) ** 2))


def ft_homo_batch(smiles_list):
    from collator import collator_3d
    items = []
    keep = []
    for i, smi in enumerate(smiles_list):
        try:
            x, pos, mol = US._smiles_to_conformer(smi)
            items.append(US._make_tm_item(i, x, pos))
            keep.append(i)
        except Exception:
            pass
    if not items:
        return {}
    batch = collator_3d(items, max_node=US.MAX_NODE, multi_hop_max_dist=1)
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to(_device)
    with torch.no_grad():
        out = _tm(batch)
        z = out[0][:, 0, :].reshape(-1)
        homos = (z * TRAIN_STD + TRAIN_MEAN).cpu().numpy()
    return {smiles_list[i]: float(h) for i, h in zip(keep, homos)}


def _dipole_from_conformer(pos, mol):
    from ase import Atoms
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    unsupported = sorted(set(int(z) for z in numbers) - set(US.SUPPORTED_Z))
    if unsupported:
        raise ValueError(f"unsupported elements: {unsupported}")
    positions = np.asarray(pos, dtype=float)
    if len(positions) > 1:
        delta = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt(np.sum(delta * delta, axis=-1))
        np.fill_diagonal(dist, np.inf)
        if float(np.min(dist)) < US.MIN_PAIR_DISTANCE_A:
            raise ValueError("invalid_geometry")
    atoms = Atoms(numbers=numbers, positions=positions)
    atoms.calc = _mace
    pred = float(atoms.get_potential_energy())
    if not math.isfinite(pred):
        raise ValueError("non-finite")
    return pred


# ---- filter (2026-08-28 acid+ring fix, scaffold-open, multi-P allowed) ----
from rdkit import Chem
CARBAZOLE = Chem.MolFromSmarts("[nX3,nH]1c2ccccc2c2ccccc12")
PHOSPHONIC = Chem.MolFromSmarts("[PX4](=O)([OX2H])[OX2H]")
CARBOXYLIC = Chem.MolFromSmarts("[CX3](=O)[OX2H]")
ENAMINE = Chem.MolFromSmarts("[CX3]=[CX3]-[NX3;H1,H2]")


def _ring_resonance_stable(mol, ring):
    for i in ring:
        a = mol.GetAtomWithIdx(i)
        if a.GetIsAromatic():
            continue
        carbonyl = any(n.GetSymbol() == "O" and
                       mol.GetBondBetweenAtoms(i, n.GetIdx()).GetBondTypeAsDouble() > 1.5
                       for n in a.GetNeighbors())
        if carbonyl:
            continue
        amide_n = a.GetSymbol() == "N" and any(
            n.GetSymbol() == "C" and any(
                nn.GetSymbol() == "O" and mol.GetBondBetweenAtoms(n.GetIdx(), nn.GetIdx()).GetBondTypeAsDouble() > 1.5
                for nn in n.GetNeighbors())
            for n in a.GetNeighbors())
        if not amide_n:
            return False
    return True


def _anchor_ok(mol):
    ring_info = mol.GetRingInfo()
    acid_atoms = set()
    for mt in mol.GetSubstructMatches(PHOSPHONIC):
        acid_atoms |= set(mt)
    for mt in mol.GetSubstructMatches(CARBOXYLIC):
        acid_atoms |= set(mt)
    if not acid_atoms:
        return False
    from collections import deque
    pm = mol.GetSubstructMatch(CARBAZOLE)
    if pm:
        n_idx = pm[0]
        starts = [nb.GetIdx() for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors()
                  if nb.GetIdx() not in pm]
    else:
        starts = list(range(mol.GetNumAtoms()))
    # 2026-09-01: a molecule passes if ANY clean anchor path exists (pure C/O
    # intermediates, no bad rings). Dirty paths are noted but the search
    # continues — triarylamine cores have N on every path through the core,
    # yet a clean path to the acid may exist via a different branch.
    for st in starts:
        q = deque([(st, [st])]); seen = {st}
        while q:
            cur, path = q.popleft()
            if cur in acid_atoms:
                intermediates = [i for i in path[:-1] if i not in acid_atoms]
                clean = all(mol.GetAtomWithIdx(i).GetSymbol() in ("C", "O")
                            for i in intermediates)
                if clean:
                    for i in path:
                        for ring in ring_info.AtomRings():
                            if i in ring and not all(mol.GetAtomWithIdx(j).GetIsAromatic() for j in ring) \
                               and not _ring_resonance_stable(mol, ring):
                                return False
                    return True
                continue
            if len(path) >= 8:
                continue
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                if nb.GetIdx() not in path and nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx()); q.append((nb.GetIdx(), path + [nb.GetIdx()]))
    return False


def make_filter(require_phosphorus=False, max_heavy_atoms=60, require_single_phosphorus=False,
                reject_formal_charge=True, max_rings=10, require_carbazole=False,
                require_anchor_from_N=True, require_anchor_any=True,
                single_chain_symmetric=False, anchor_chain_pure=True):
    """Hard layer (anchor_chain_pure, independent of symmetry): exactly ONE anchor
    (single P-as-phosphonic-diacid or single COOH; never both, never multi-P, no bare P),
    no carbonate/phosphonate-ester chains, no P=C/P#C/P-N/O-Cl/peroxide bonds,
    P connects to skeleton via C only. Soft layer: carbazole 3,6 symmetry
    (+2% fitness bonus; hard gate only if single_chain_symmetric=True).
    2026-09-02 fix: anchor_chain_pure was dead code (hard block nested inside
    single_chain_symmetric) — liu4 ran unfiltered, final pop 43% OCl garbage.
    """
    CARBONATE = Chem.MolFromSmarts("O[CX3](=O)O")
    PHOSPHATE_EST = Chem.MolFromSmarts("[PX4](=O)([OX2][#6])")
    # 2026-09-01 user directive: anchor chain = pure C/O chain terminating in
    # true phosphonic or carboxylic acid. Ban phosphaalkenes/alkynes (P=C,
    P_DOUBLE_C = Chem.MolFromSmarts("[P]=[#6]")
    P_TRIPLE_C = Chem.MolFromSmarts("[P]#[#6]")
    P_N = Chem.MolFromSmarts("[P]-[N]")
    PEROXIDE = Chem.MolFromSmarts("[OX2][OX2]")
    HYPOCHLORITE = Chem.MolFromSmarts("[OX2][Cl]")   # 2026-09-02 liu4 exploit

    def _anchor_chain_pure(mol):
        """Whole-molecule checks: no P=C / P#C / P-N / O-Cl bonds, no peroxides,
        every P's non-O heavy neighbour must be C, and any P present is a true
        phosphonic diacid (bare/secondary phosphines are not anchors)."""
        if mol.HasSubstructMatch(P_DOUBLE_C) or mol.HasSubstructMatch(P_TRIPLE_C):
            return False
        if mol.HasSubstructMatch(P_N):
            return False
        if mol.HasSubstructMatch(PEROXIDE):
            return False
        if mol.HasSubstructMatch(HYPOCHLORITE):
            return False
        for a in mol.GetAtoms():
            if a.GetSymbol() != "P":
                continue
            heavy = [n for n in a.GetNeighbors() if n.GetSymbol() != "O"]
            if any(n.GetSymbol() != "C" for n in heavy):
                return False     # P must connect to skeleton via C only
            if not mol.HasSubstructMatch(PHOSPHONIC):
                return False     # bare P / phosphinous / phosphine = no anchor value
        return True

    def _filter(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return False
            _ = Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return False
        n_p = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "P")
        has_coo = mol.HasSubstructMatch(CARBOXYLIC)
        if anchor_chain_pure:
            # hard identity layer (2026-09-02 fix: was nested inside
            # single_chain_symmetric and silently off for the whole liu4 run)
            if n_p and has_coo:
                return False          # mixed dual anchor
            if n_p > 1:
                return False          # multi phosphonic
            if not (n_p or has_coo):
                return False          # no anchor
            if mol.HasSubstructMatch(CARBONATE):
                return False          # carbonate chain
            if mol.HasSubstructMatch(PHOSPHATE_EST):
                return False          # phosphonate ester chain
            if not _anchor_chain_pure(mol):
                return False          # P=C/P#C/P-N/O-Cl/peroxide/non-C-linked/bare P
        if not _anchor_ok(mol):
            return False
        if mol.HasSubstructMatch(ENAMINE):
            return False
        if max_heavy_atoms is not None and mol.GetNumHeavyAtoms() > max_heavy_atoms:
            return False
        if reject_formal_charge and any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
            return False
        if max_rings is not None and len(Chem.GetSymmSSSR(mol)) > max_rings:
            return False
        if single_chain_symmetric:
            sym = US._carbazole_symmetry(mol)
            if sym is False:          # asymmetric 3,6-substituted carbazole core
                return False
        return True
    return _filter


# ---- scoring ----

def _compose(homo, dip, sa, f_sym):
    f_homo = _gauss(homo, HOMO_TARGET, HOMO_SIGMA)
    f_dip = 1.0 if (DIPOLE_LO <= dip <= DIPOLE_HI) else DIPOLE_OUT
    f_sa = 1.0 if sa <= SA_EASY else max(0.0, (SA_HARD - sa) / (SA_HARD - SA_EASY))
    fit = f_homo * f_dip * f_sa * f_sym
    return fit, f_homo, f_dip, f_sa


def _novelty_penalty(smi):
    """Tanimoto > TANIMOTO_REF vs known mols -> linear penalty to TANIMOTO_FLOOR."""
    if _ref_fps is None:
        return 1.0
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 1.0
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    sim = max(DataStructs.BulkTanimotoSimilarity(fp, _ref_fps))
    if sim <= TANIMOTO_REF:
        return 1.0
    # linear: at sim=1.0 -> FLOOR, at sim=REF -> 1.0
    t = (sim - TANIMOTO_REF) / (1.0 - TANIMOTO_REF)
    return TANIMOTO_FLOOR + (1.0 - TANIMOTO_FLOOR) * (1.0 - t)


def _score_one(smi, cache):
    if smi in cache:
        return cache[smi]
    try:
        x, pos, mol = US._smiles_to_conformer(smi)
        homo = float(ft_homo_batch([smi]).get(smi, float("nan")))
        dip_raw = _dipole_from_conformer(pos, mol)
        dip = DIP_A * dip_raw + DIP_B
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer
        sa = float(sascorer.calculateScore(Chem.RemoveHs(mol)))
        mw = Descriptors.MolWt(mol)
        f_sym = US._symmetry_bonus(smi, mol)
        fit, f_homo, f_dip, f_sa = _compose(homo, dip, sa, f_sym)
        fit *= _novelty_penalty(smi)
        val = {"HOMO_eV": homo, "Dipole_D": dip, "SA": sa, "fitness": fit}
    except Exception as e:
        val = {"error": str(e)[:80], "fitness": -1.0}
    cache[smi] = val
    return val


class LiuScorer:
    """JANUS fitness entry: batched FT-HOMO + per-mol MACE."""
    def __init__(self):
        self.cache = {}
        self._pending = []

    def fitness(self, smi):
        v = _score_one(smi, self.cache)
        return v["fitness"]

    def warm(self, smiles_list):
        # batch HOMO first (fast), then per-mol dipole/SA
        todo = [s for s in smiles_list if s not in self.cache]
        B = 48
        for i in range(0, len(todo), B):
            chunk = todo[i:i+B]
            homos = ft_homo_batch(chunk)
            for s, h in homos.items():
                try:
                    x, pos, molH = US._smiles_to_conformer(s)
                    dip_raw = _dipole_from_conformer(pos, molH)
                    dip = DIP_A * dip_raw + DIP_B
                    from rdkit import Chem as _C
                    mol = _C.RemoveHs(molH)   # SA must be computed on heavy-atom mol (AddHs inflates score)
                    from rdkit.Chem import RDConfig
                    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
                    import sascorer
                    sa = float(sascorer.calculateScore(Chem.RemoveHs(mol)))
                    mw = Descriptors.MolWt(mol)
                    f_sym = US._symmetry_bonus(s, mol)
                    fit, f_homo, f_dip, f_sa = _compose(h, dip, sa, f_sym)
                    fit *= _novelty_penalty(s)
                    self.cache[s] = {"HOMO_eV": h, "Dipole_D": dip, "SA": sa,
                                     "fitness": fit}
                except Exception as e:
                    self.cache[s] = {"error": str(e)[:80], "fitness": -1.0}
        print(f"[liu-scorer] warmed {len(todo)} (cache {len(self.cache)})", flush=True)


scorer = LiuScorer()
