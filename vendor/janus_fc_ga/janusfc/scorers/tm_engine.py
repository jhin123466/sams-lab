#!/usr/bin/env python3
"""Unified multi-objective JANUS scorer: HOMO x Dipole x SA x MolecularWeight.

Single-process scorer that loads BOTH surrogate models (once per process)
and scores a SMILES by a product of four Gaussian/bump terms, maximised
by JANUS:

  fitness = G_homo(HOMO; target=-5.3 eV, sigma=0.2)
          * G_dipole(Dipole; target=3.0 D, sigma=0.5)
          * SA_bump(SA_score; <=3 -> 1.0, >=5 -> 0)
          * MW_bump(MW; <=550 -> 1.0, >=750 -> 0)   # keep molecules SAM-like

  * HOMO   : Transformer-M SAM-domain v1 (hpc TM path, collator_3d, CPU/GPU)
             -- the best HOMO predictor for SAMs (ext MAE 0.273 eV)
  * Dipole : MACE-OFF23 samdomain_dipole_ft (scalar dipole_mag head, Debye)
             -- existing SAM-domain dipole model on HPC
  * SA     : RDKit sascorer (synthetic accessibility, 1 easy .. 10 hard)
  * MW     : RDKit Descriptors.MolWt (g/mol); keeps candidates deposition-
             friendly instead of letting evolution drift to large D-A systems

OGB 9-dim atom features are inlined (no ogb import needed). Conformer is
generated once per molecule and shared by both models. All models lazy-load
once per process. Run with the MAIN pythonproject venv (has mace+ase+rdkit)
under a GPU slurm job.

Usage:
  python unified_scorer.py --smiles <smi>          # single score
  python unified_scorer.py --input in.csv --output out.csv
"""

from __future__ import annotations

import math
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit.Chem import Descriptors

TM_ROOT = Path(os.environ.get(
    "TM_ROOT", str(Path.cwd())
))
REPO = TM_ROOT / "Transformer-M"
CKPT_TM = TM_ROOT / "outputs/samdomain_40epochs_bs16_uf4_11666/checkpoint_best.pt"
# 2026-08-29 ws-port: allow MACE weights dir override (HPC hardcodes /public/home)
MACE_SAMS = Path(os.environ.get(
    "MACE_SAMS_DIR", str(Path.cwd() / "mace_sams")))
CKPT_MACE = MACE_SAMS / "samdomain_dipole_ft.model"

TRAIN_MEAN = -5.785355719200036   # SAM-domain HOMO normalization
TRAIN_STD = 0.39117979737099445
MAX_NODE = 192
SUPPORTED_Z = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
MIN_PAIR_DISTANCE_A = 0.70

# --- objective parameters (user-specified) ---
HOMO_TARGET = -5.4          # eV  (2026-08-27 adr/0002: -5.3 -> -5.4, sweet-band centroid + feasibility cliff)
HOMO_SIGMA = 0.2            # eV
DIPOLE_TARGET = 3.0         # D   (2026-08-26: retargeted centre 4.0 -> 3.0; was window 3-5)
DIPOLE_SIGMA = 0.5          # D
SA_EASY = 3.0               # SA <= 3 -> bump=1.0
SA_HARD = 5.0               # SA >= 5 -> bump~0
MW_OK = 550.0               # MW <= 550 -> mw bump=1.0  (2026-08-17 adr/0001: relaxed 450->550 for TPA)
MW_HARD = 750.0             # MW >= 750 -> mw bump~0  (2026-08-17 adr/0001: relaxed 550->750 for TPA)

# Transformer-M on path (vendored fairseq + collator)
for _p in (str(TM_ROOT), str(REPO), str(REPO / "Transformer-M" / "data")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---- lazy singletons ----
_tm = None          # TransformerM model
_mace = None        # MACECalculator
_device = None
_rdkit = None       # (Chem, AllChem)


def _pick_device() -> str:
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _lazy_init() -> None:
    """Load rdkit, TM model, MACE calculator once per process."""
    global _tm, _mace, _device, _rdkit
    if _tm is not None and _mace is not None:
        return
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    _rdkit = (Chem, AllChem)

    # ---- Transformer-M ----
    from fairseq import tasks
    from fairseq.dataclass.utils import convert_namespace_to_omegaconf
    from fairseq.utils import import_user_module
    from omegaconf import OmegaConf

    user_dir = REPO / "Transformer-M"
    if not user_dir.is_dir():
        raise FileNotFoundError(f"TM user_dir not found: {user_dir}")
    import_user_module(Namespace(user_dir=str(user_dir)))

    def _to_dict(obj):
        if isinstance(obj, Namespace):
            return {k: _to_dict(v) for k, v in vars(obj).items()}
        if isinstance(obj, dict):
            return {k: _to_dict(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_dict(x) for x in obj]
        return obj

    ckpt = torch.load(str(CKPT_TM), map_location="cpu", weights_only=False)
    state = ckpt["model"]
    cfg_raw = ckpt.get("cfg")
    cfg = OmegaConf.create(_to_dict(cfg_raw)) if cfg_raw is not None else None
    if cfg is None:
        args = Namespace(
            task="graph_prediction_qm9", arch="transformer_m", num_classes=1,
            dataset_name="pcq400k", data_path="", task_idx=0,
            loss_type="L2", std_type="std_logits", readout_type="cls",
            sandwich_ln=False, max_positions=512, num_atoms=512 * 9,
            num_edges=512 * 3, num_in_degree=512, num_out_degree=512,
            num_spatial=512, num_edge_dis=128, multi_hop_max_dist=1,
            edge_type="multi_hop", encoder_layers=12,
            encoder_attention_heads=32, encoder_embed_dim=768,
            encoder_ffn_embed_dim=768, encoder_normalize_before=True,
            encoder_learned_pos=False, activation_fn="gelu", apply_init=True,
            no_token_positional_embeddings=False, num_segment=2,
            add_3d=True, no_2d=True, num_3d_bias_kernel=128,
            mode_prob="0.0,0.0,1.0", remove_head=True, load_qm9=True,
            droppath_prob=0.0, dropout=0.0, attention_dropout=0.1,
            act_dropout=0.1, max_nodes=MAX_NODE, seed=1,
        )
        cfg = convert_namespace_to_omegaconf(args)

    _device = torch.device(_pick_device())
    # 2026-08-29 ws-port: checkpoint cfg embeds the HPC training data_path;
    # point it at a local stub so setup_task never touches the dead path.
    if cfg is not None and hasattr(cfg.task, "data_path"):
        local_stub = Path(TM_ROOT) / "data" / "samdomain_homo_tm_lmdb"
        if local_stub.parent.is_dir():
            cfg.task.data_path = str(local_stub)
    task = tasks.setup_task(cfg.task)
    _tm = task.build_model(cfg.model)
    _tm.load_state_dict(state, strict=True, model_cfg=cfg.model)
    _tm.to(_device).eval()

    # ---- MACE ----
    from mace.calculators import MACECalculator

    if not CKPT_MACE.is_file():
        raise FileNotFoundError(CKPT_MACE)
    _mace = MACECalculator(
        model_paths=str(CKPT_MACE), device=str(_device), default_dtype="float64",
    )
    print(f"[unified] TM + MACE loaded on {_device}", flush=True)


# ---- features ----
def _smiles_to_conformer(smiles: str):
    """SMILES -> (x[N,9] OGB features, pos[N,3]) via RDKit ETKDG+MMFF."""
    Chem, AllChem = _rdkit
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol, randomSeed=42)
    if status != 0:
        raise ValueError(f"conformer generation failed: {smiles}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float32)
    x = np.stack([_atom_feature(a) for a in mol.GetAtoms()], axis=0).astype(np.int64)
    return x, pos, mol


_ALLOW_ATOMIC = list(range(1, 119)) + ["misc"]
_ALLOW_CHIR = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW",
               "CHI_OTHER", "misc"]
_ALLOW_DEG = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"]
_ALLOW_CHG = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"]
_ALLOW_H = [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"]
_ALLOW_RAD = [0, 1, 2, 3, 4, "misc"]
_ALLOW_HYB = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"]


def _safe_index(lst, e):
    try:
        return lst.index(e)
    except ValueError:
        return len(lst) - 1


def _atom_feature(atom) -> list[int]:
    return [
        _safe_index(_ALLOW_ATOMIC, atom.GetAtomicNum()),
        _safe_index(_ALLOW_CHIR, str(atom.GetChiralTag())),
        _safe_index(_ALLOW_DEG, atom.GetTotalDegree()),
        _safe_index(_ALLOW_CHG, atom.GetFormalCharge()),
        _safe_index(_ALLOW_H, atom.GetTotalNumHs()),
        _safe_index(_ALLOW_RAD, atom.GetNumRadicalElectrons()),
        _safe_index(_ALLOW_HYB, str(atom.GetHybridization())),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
    ]


def _make_tm_item(idx: int, x: np.ndarray, pos: np.ndarray) -> SimpleNamespace:
    n = x.shape[0]
    item = SimpleNamespace()
    item.idx = idx
    item.x = torch.from_numpy(x).long()
    item.pos = torch.from_numpy(pos).float()
    item.attn_bias = torch.zeros(n + 1, n + 1, dtype=torch.float32)
    item.attn_edge_type = torch.zeros(n, n, 3, dtype=torch.long)
    item.spatial_pos = torch.zeros(n, n, dtype=torch.long)
    item.in_degree = torch.zeros(n, dtype=torch.long)
    item.out_degree = torch.zeros(n, dtype=torch.long)
    item.edge_input = torch.zeros(n, n, 1, 3, dtype=torch.long)
    item.y = torch.tensor([1.0])
    return item


def predict_homo(x: np.ndarray, pos: np.ndarray) -> float:
    """TM HOMO (eV) from one molecule's OGB features + 3D coords."""
    from collator import collator_3d

    item = _make_tm_item(0, x, pos)
    batch = collator_3d([item], max_node=MAX_NODE, multi_hop_max_dist=1)
    for key in batch:
        if isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to(_device)
    with torch.no_grad():
        out = _tm(batch)
        z = out[0][:, 0, :].reshape(-1).detach().cpu().numpy()
    return float(z[0]) * TRAIN_STD + TRAIN_MEAN


def predict_dipole(pos: np.ndarray, mol) -> float:
    """MACE dipole (Debye) from 3D coords + RDKit mol."""
    from ase import Atoms

    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    unsupported = sorted(set(int(z) for z in numbers) - SUPPORTED_Z)
    if unsupported:
        raise ValueError(f"unsupported elements: {unsupported}")
    positions = np.asarray(pos, dtype=float)
    if len(positions) > 1:
        delta = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt(np.sum(delta * delta, axis=-1))
        np.fill_diagonal(dist, np.inf)
        if float(np.min(dist)) < MIN_PAIR_DISTANCE_A:
            raise ValueError("invalid_geometry: overlapping atoms")
    atoms = Atoms(numbers=numbers, positions=positions)
    atoms.calc = _mace
    pred = float(atoms.get_potential_energy())
    if not math.isfinite(pred):
        raise ValueError(f"non-finite MACE prediction: {pred}")
    return pred


def _gauss(x: float, mu: float, sigma: float) -> float:
    return float(math.exp(-0.5 * ((x - mu) / sigma) ** 2))


def _sa_score(smiles: str) -> float:
    """RDKit sascorer (1 easy .. 10 hard); bump 1.0..0."""
    from rdkit.Chem import RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer  # noqa: PLC0415

    mol = _rdkit[0].MolFromSmiles(smiles)
    if mol is None:
        return 10.0
    return float(sascorer.calculateScore(mol))


def _carbazole_symmetry(mol):
    """Return True if the carbazole core's exocyclic substituents (excluding
    the N side) are pairwise equivalent (mirror-symmetric across the N axis).

    Accepts: 0 substituents (bare carbazole), 2 equivalent ones (e.g.
    MeO-2PACz: 3,6-di-OMe), or 4 pairwise-equivalent ones. Anything else
    (single substituent, two different ones, 3) is non-symmetric.

    Substituents are extracted as canonical fragments via RWMol.
    """
    from rdkit import Chem
    from rdkit.Chem import RWMol

    CARBAZOLE = Chem.MolFromSmarts("[nX3,nH]1c2ccccc2c2ccccc12")
    pm = mol.GetSubstructMatch(CARBAZOLE)
    if not pm:
        return None
    pm_set = set(pm)
    # collect exocyclic substituent fragments on ring carbons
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
        # BFS from eidx to collect fragment atoms
        frag_atoms = [eidx]
        seen = {eidx}
        stack = [eidx]
        while stack:
            cur = stack.pop()
            ac = frag.GetAtomWithIdx(cur)
            for nb in ac.GetNeighbors():
                if nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx())
                    frag_atoms.append(nb.GetIdx())
                    stack.append(nb.GetIdx())
        keep = set(frag_atoms)
        keep.add(pa)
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
        return True          # bare carbazole: symmetric
    if n == 2:
        return frags[0] == frags[1]
    if n == 4:
        from collections import Counter
        cnt = Counter(frags)
        return all(v == 2 for v in cnt.values())
    return False


def _symmetry_bonus(smiles: str, mol) -> float:
    """Soft symmetry bonus: +0.02 if the carbazole 3,6 substituents match.

    Returns 1.0 (base) or 1.02 (symmetric). Non-carbazole or unmatched
    molecules get 1.0 (no penalty).
    """
    sym = _carbazole_symmetry(mol)
    if sym is None:
        return 1.0
    return 1.02 if sym else 1.0


def _fitness_components(smiles: str) -> dict:
    """Score one SMILES; return the components + total fitness."""
    _lazy_init()
    x, pos, mol = _smiles_to_conformer(smiles)

    homo = predict_homo(x, pos)
    dipole = predict_dipole(pos, mol)
    sa = _sa_score(smiles)
    mw = Descriptors.MolWt(mol)

    f_homo = _gauss(homo, HOMO_TARGET, HOMO_SIGMA)
    f_dipole = _gauss(dipole, DIPOLE_TARGET, DIPOLE_SIGMA)
    sa_bump = 1.0 if sa <= SA_EASY else max(0.0, (SA_HARD - sa) / (SA_HARD - SA_EASY))
    mw_bump = 1.0 if mw <= MW_OK else max(0.0, (MW_HARD - mw) / (MW_HARD - MW_OK))
    f_sym = _symmetry_bonus(smiles, mol)
    fitness = f_homo * f_dipole * sa_bump * mw_bump * f_sym
    return {
        "HOMO_eV": homo,
        "Dipole_D": dipole,
        "SA": sa,
        "MW": mw,
        "f_sym": f_sym,
        "f_homo": f_homo,
        "f_dipole": f_dipole,
        "f_sa": sa_bump,
        "f_mw": mw_bump,
        "fitness": fitness,
    }


def score(smiles: str) -> float:
    """JANUS fitness entry point (Pool worker)."""
    try:
        return _fitness_components(smiles)["fitness"]
    except Exception:
        return -1.0


def make_filter(
    require_phosphorus: bool = True,
    max_heavy_atoms: int | None = 60,
    require_single_phosphorus: bool = True,
    reject_formal_charge: bool = True,
    max_rings: int | None = 10,
    require_carbazole: bool = False,
    require_anchor_from_N: bool = False,
    require_anchor_any: bool = False,
) -> callable:
    """Structural filter (mirrors janus_scorer.py).

    require_carbazole=True forces a carbazole core (N-substituted or NH form),
    so evolution stays in the SAM structural family instead of drifting to
    bare phenyl-phosphonic acids (2PACz/MeO-2PACz hit; simple diphenyls miss).

    require_anchor_from_N=True additionally requires the phosphonic acid
    (or carboxylic acid) anchor to be reached from the carbazole N atom via
    a short path (alkyl chain, or aryl linker such as N-phenyl), so evolution
    cannot "move" the anchor from the N-side chain onto a ring carbon and
    attach a small group on N instead (observed with 12493: phosphonic on the
    3-ring carbon + N-CH2CH2OH).

    require_anchor_any=True accepts EITHER a single phosphonic acid OR a
    carboxylic acid as the anchor (2026-08-17 TPA round: canonical truths
    TDC/SAM1/SAM2 are carboxyl-anchored; phosphonic-only would reject them).
    Phosphonic molecules still must have exactly one P; carboxyl molecules
    are exempt from the single-P check but must contain -C(=O)O.
    """
    from rdkit import Chem

    # carbazole core: N-substituted 1c2ccccc2c2ccccc12 OR NH 1c2ccccc2c2ccccc12
    CARBAZOLE = Chem.MolFromSmarts("[nX3,nH]1c2ccccc2c2ccccc12")
    # 2026-08-26 acid-only fix: loose SMARTS let esters pass as "anchors" and
    # evolution exploited it (12976: 60/90 formate/phosphonate esters).
    PHOSPHONIC = Chem.MolFromSmarts("[PX4](=O)([OX2H])[OX2H]")   # true diacid only
    CARBOXYLIC = Chem.MolFromSmarts("[CX3](=O)[OX2H]")           # true acid only
    # 2026-08-28 diene-anchor fix (13020: 43/77 cyclohexadiene-COOH pseudo
    # anchors): every ring on the N->anchor path must be fully aromatic, and
    # enamines are banned (13010 winner motif, hydrolytically unstable).
    ENAMINE = Chem.MolFromSmarts("[CX3]=[CX3]-[NX3;H1,H2]")

    def _ring_resonance_stable(mol, ring) -> bool:
        """Non-aromatic ring tolerated iff every non-aromatic atom is
        resonance-stabilised: sp2 C carrying =O, or amide/imide N bonded to
        a carbonyl C. Cyclohexadiene (all bare sp2/sp3 C) is rejected."""
        for i in ring:
            a = mol.GetAtomWithIdx(i)
            if a.GetIsAromatic():
                continue
            carbonyl = any(
                n.GetSymbol() == "O" and mol.GetBondBetweenAtoms(i, n.GetIdx()).GetBondTypeAsDouble() > 1.5
                for n in a.GetNeighbors()
            )
            if carbonyl:
                continue
            amide_n = a.GetSymbol() == "N" and any(
                n.GetSymbol() == "C" and any(
                    nn.GetSymbol() == "O" and mol.GetBondBetweenAtoms(n.GetIdx(), nn.GetIdx()).GetBondTypeAsDouble() > 1.5
                    for nn in n.GetNeighbors()
                )
                for n in a.GetNeighbors()
            )
            if not amide_n:
                return False
        return True

    def _anchor_from_N(mol) -> bool:
        """Anchor reachable from carbazole N through a <=8-atom non-cationic
        path (alkyl chain or aryl linker); every ring along that path must be
        fully aromatic (benzene ok, cyclohexadiene fake anchors rejected)."""
        from collections import deque

        ring_info = mol.GetRingInfo()
        acid_atoms = set()
        for mt in mol.GetSubstructMatches(PHOSPHONIC):
            acid_atoms |= set(mt)
        for mt in mol.GetSubstructMatches(CARBOXYLIC):
            acid_atoms |= set(mt)
        if not acid_atoms:
            return False
        pm = mol.GetSubstructMatch(CARBAZOLE)
        if pm:
            n_idx = pm[0]
            starts = [nb.GetIdx() for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors()
                      if nb.GetIdx() not in pm]
        else:
            # 2026-08-28 scaffold-open round: non-carbazole SAMs (NI/PTZ/TPA...)
            # are legitimate; anchor just needs to exist, any ring-walk start.
            starts = list(range(mol.GetNumAtoms()))
        for st in starts:
            q = deque([(st, [st])])
            seen = {st}
            while q:
                cur, path = q.popleft()
                if cur in acid_atoms:
                    for i in path:
                        for ring in ring_info.AtomRings():
                            if i in ring and not all(
                                mol.GetAtomWithIdx(j).GetIsAromatic() for j in ring
                            ) and not _ring_resonance_stable(mol, ring):
                                return False
                    return True
                if len(path) >= 8:
                    continue
                for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                    if nb.GetIdx() not in path and nb.GetIdx() not in seen:
                        seen.add(nb.GetIdx())
                        q.append((nb.GetIdx(), path + [nb.GetIdx()]))
        return False

    def _filter(smi: str) -> bool:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return False
            _ = Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return False
        if require_carbazole:
            if not mol.HasSubstructMatch(CARBAZOLE):
                return False
        if require_anchor_from_N:
            if not _anchor_from_N(mol):
                return False
            if mol.HasSubstructMatch(ENAMINE):
                return False
        if require_anchor_any:
            # anchor = phosphonic acid OR carboxylic acid. 2026-08-28: multi-P
            # allowed (user-v1 population has real dual-anchor SAMs like
            # DPAICz/3PATAT/IDCz); single-P stays only if require_single_phosphorus.
            has_p = any(a.GetSymbol() == "P" for a in mol.GetAtoms())
            has_cooh = mol.HasSubstructMatch(CARBOXYLIC)
            if not (has_p or has_cooh):
                return False
            if require_single_phosphorus and has_p:
                if sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "P") != 1:
                    return False
        elif require_phosphorus:
            if not any(a.GetSymbol() == "P" for a in mol.GetAtoms()):
                return False
            if require_single_phosphorus:
                if sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "P") != 1:
                    return False
        if max_heavy_atoms is not None:
            if mol.GetNumHeavyAtoms() > max_heavy_atoms:
                return False
        if reject_formal_charge:
            if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
                return False
        if max_rings is not None:
            if len(Chem.GetSymmSSSR(mol)) > max_rings:
                return False
        return True

    return _filter


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    _lazy_init()
    if args.smiles:
        import json
        print(json.dumps(_fitness_components(args.smiles), indent=2))
    elif args.input:
        import pandas as pd

        data = pd.read_csv(args.input)
        smis = data["SMILES"].tolist()
        rows = []
        for smi in smis:
            try:
                rows.append({"SMILES": smi, **_fitness_components(smi)})
            except Exception as e:
                rows.append({"SMILES": smi, "error": str(e), "fitness": -1.0})
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"saved {args.output}")
