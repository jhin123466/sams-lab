"""headgroup_xtb.py — Multi-anchor rigid-headgroup extractor + GFN2-xTB dipole / ALPB wetting / exterior ESP_min_top.

Design goals:
  - Fixes gas-phase alkyl-chain folding (ADR-0009) AND bis-anchor dimer dangling-tail bugs (cuts ALL anchor tethers).
  - Distinguishes phenylene-bridged linkers (e.g. PhpPACz ~5.8 A) from direct-core C0 (~1.85 A).
  - Auto-discovers `xtb` cross-platform via skills/conformer3d (`PEROV_XTB_BIN` > default > PATH).
  - Uses a persistent canonical-SMILES JSON cache (`campaign/data/device_headgroup_cache.json`) for instant 1 ms lookup
    on all 250 precomputed SAMs, and computes + caches any new SAM on the fly (~0.7 s with xtb).
  - Uses `MACE-MDP s2` vector dipole by default (`SAMS_HEADGROUP_DIPOLE=mdp`, ADR-0011; `=xtb` fallback);
    falls back to RDKit MMFF geometry + `mdp_mmff_fallback` dipole if `xtb` is unavailable on a remote machine
    (tagged `headgroup_source` as `mdp_s2_boltz` / `xtb_gfn2_rigid` / `mdp_mmff_fallback` / `rdkit_fallback`).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE_PATH = HERE.parents[1] / "campaign" / "data" / "device_headgroup_cache.json"
DEFAULT_HEADGROUP_DIPOLE = os.environ.get("SAMS_HEADGROUP_DIPOLE", "mdp").strip().lower() or "mdp"


def _predict_mdp_headgroup(elems: List[str], coords: np.ndarray, n_hat: np.ndarray) -> Optional[Dict]:
    """Predict DFT-grade 3D rigid-headgroup dipole vector using skills/dipole (MACE-MDP s2)."""
    dip_dir = str(HERE.parent / "dipole")
    if dip_dir not in sys.path:
        sys.path.insert(0, dip_dir)
    try:
        import dipole as _DIP
        res, _ = _DIP.dipole_vector("C", geom=(elems, coords), include_atomic=False)
        if res is None or res.get("vec_D") is None:
            return None
        vec = np.array(res["vec_D"], dtype=float)
        par = float(np.dot(vec, n_hat))
        perp = float(np.linalg.norm(vec - par * n_hat))
        return {
            "mu_head_par_mdp_D": round(par, 4),
            "mu_head_perp_mdp_D": round(perp, 4),
            "mu_head_mag_mdp_D": round(float(res["dipole_D"]), 4),
            "mu_head_vec_mdp_D": [round(float(x), 4) for x in res["vec_D"]],
            "mdp_model_tag": res.get("model_tag") or "mdp821",
        }
    except Exception:
        return None

HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL = 627.509474
AU_TO_D = 2.541746473
VT = 0.02585199
KE_KCAL = 332.0637  # e^2 / (4*pi*eps0) in kcal/mol * A
VDW = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98}

PA_SMARTS = Chem.MolFromSmarts("[P](=O)([OH])[OH]")
CA_SMARTS = Chem.MolFromSmarts("C(=O)[OH]")
CA_ANION_SMARTS = Chem.MolFromSmarts("C(=O)[O-]")

_CACHE_LOCK = threading.Lock()
_CACHE_MEM: Optional[Dict[str, Dict]] = None
_CACHE_PATH: Optional[str] = None
_CACHE_MTIME: float = -1.0


def _fibonacci_sphere(n: int = 36) -> np.ndarray:
    pts = []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        pts.append([math.cos(theta) * r, y, math.sin(theta) * r])
    return np.array(pts, dtype=float)


_SPHERE = _fibonacci_sphere(36)


def canon_smiles(smiles: str) -> str:
    m = Chem.MolFromSmiles((smiles or "").strip())
    return Chem.MolToSmiles(m, canonical=True) if m is not None else ""


def _find_xtb() -> Optional[str]:
    conf_dir = str(HERE.parent / "conformer3d")
    if conf_dir not in sys.path:
        sys.path.insert(0, conf_dir)
    try:
        import conformer3d
        bin_path = conformer3d._xtb_bin()
        if bin_path and Path(bin_path).is_file():
            return str(bin_path)
    except Exception:
        pass
    import shutil
    env = os.environ.get("PEROV_XTB_BIN") or os.environ.get("SAMS_XTB_BIN")
    if env and Path(env).is_file():
        return env
    found = shutil.which("xtb")
    return found


def detect_anchor_type(mol: Chem.Mol) -> str:
    if mol.HasSubstructMatch(PA_SMARTS):
        return "phosphonic_acid"
    if mol.HasSubstructMatch(CA_SMARTS) or mol.HasSubstructMatch(CA_ANION_SMARTS):
        return "carboxylic_acid"
    return "other"


def compute_bridge_length_A(mol: Chem.Mol, fallback_d: float = 4.0) -> Tuple[float, bool]:
    """Compute physical separation [A] from anchor atom (P/C) to the largest fused aromatic donor system."""
    m_pa = mol.GetSubstructMatch(PA_SMARTS)
    m_ca = mol.GetSubstructMatch(CA_SMARTS) or mol.GetSubstructMatch(CA_ANION_SMARTS)
    anchor_root = m_pa[0] if m_pa else (m_ca[0] if m_ca else None)
    if anchor_root is None:
        return fallback_d, False

    ri = mol.GetRingInfo()
    arom_rings = [set(r) for r in ri.AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if not arom_rings:
        return fallback_d, False

    systems = []
    for r in arom_rings:
        merged = set(r)
        rest = []
        for s in systems:
            if len(s & merged) >= 2:
                merged |= s
            else:
                rest.append(s)
        rest.append(merged)
        systems = rest

    donor_core = max(systems, key=len)
    best_path = None
    for idx in donor_core:
        path = Chem.GetShortestPath(mol, anchor_root, idx)
        if path and (best_path is None or len(path) < len(best_path)):
            best_path = list(path)
    if not best_path or len(best_path) < 2:
        return fallback_d, False

    mid_atoms = best_path[1:-1]
    n_mid = len(mid_atoms)
    if n_mid == 0:
        return 1.85, True
    has_arom_bridge = any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in mid_atoms)
    if has_arom_bridge:
        return round(1.60 + 1.05 * n_mid, 3), True
    return round(1.40 + 1.25 * n_mid, 3), False


def extract_clean_multi_anchor_head(mol: Chem.Mol) -> Dict:
    """Cut ALL phosphonic/carboxylic anchor tethers and cap each aromatic attachment with [CH3:99]."""
    pa_matches = list(mol.GetSubstructMatches(PA_SMARTS))
    ca_matches = list(mol.GetSubstructMatches(CA_SMARTS)) + list(mol.GetSubstructMatches(CA_ANION_SMARTS))
    anchor_roots = list(dict.fromkeys([m[0] for m in pa_matches] + [m[0] for m in ca_matches]))
    arom_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()}
    if not anchor_roots or not arom_atoms:
        return {"ok": False}

    cuts = []
    seen_bonds = set()
    for ar in anchor_roots:
        best_path = None
        for idx in arom_atoms:
            path = Chem.GetShortestPath(mol, ar, idx)
            if path and (best_path is None or len(path) < len(best_path)):
                best_path = list(path)
        if best_path and len(best_path) >= 2:
            a_idx, s_idx = best_path[-1], best_path[-2]
            bkey = (min(a_idx, s_idx), max(a_idx, s_idx))
            if bkey not in seen_bonds:
                seen_bonds.add(bkey)
                cuts.append((a_idx, s_idx))
    if not cuts:
        return {"ok": False}

    rw = Chem.RWMol(mol)
    for a_idx, s_idx in cuts:
        if rw.GetBondBetweenAtoms(a_idx, s_idx) is not None:
            rw.RemoveBond(a_idx, s_idx)
            cap = Chem.Atom(6)
            cap.SetAtomMapNum(99)
            c_idx = rw.AddAtom(cap)
            rw.AddBond(a_idx, c_idx, Chem.BondType.SINGLE)

    frags = Chem.GetMolFrags(rw, asMols=False)
    keep = set(max(frags, key=lambda fg: sum(1 for i in fg if i in arom_atoms)))
    for idx in sorted(set(range(rw.GetNumAtoms())) - keep, reverse=True):
        rw.RemoveAtom(idx)
    head_mol = rw.GetMol()
    try:
        Chem.SanitizeMol(head_mol)
    except Exception:
        return {"ok": False}
    return {
        "ok": True,
        "n_anchors": len(anchor_roots),
        "head_mol": head_mol,
        "head_smi": Chem.MolToSmiles(head_mol),
        "n_rot_head": int(rdMolDescriptors.CalcNumRotatableBonds(head_mol)),
        "has_iodine": any(a.GetAtomicNum() == 53 for a in head_mol.GetAtoms()),
    }


def headgroup_flexibility_metrics(head_or_smiles) -> Dict[str, int]:
    """Compute headgroup rigidity / acyclic top-tail length metrics (pure RDKit, <1 ms).

    Flags long floppy glycol/alkoxy tails that inflate single-conformer vacuum Area_mol
    and dipole projections while risking top-face insulating spacing and hygroscopicity.
    """
    if isinstance(head_or_smiles, str):
        m = Chem.MolFromSmiles(head_or_smiles.strip())
        if m is None:
            return {"n_rot_head": 0, "max_top_chain_ha": 0, "max_top_sub_ha": 0}
        dec = extract_clean_multi_anchor_head(m)
        hm = dec["head_mol"] if dec.get("ok") else m
    else:
        hm = head_or_smiles

    if hm is None:
        return {"n_rot_head": 0, "max_top_chain_ha": 0, "max_top_sub_ha": 0}

    n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(hm))
    chain_elems = {6, 7, 8, 14, 15, 16}  # C, N, O, Si, P, S backbone atoms
    non_ring = {
        a.GetIdx()
        for a in hm.GetAtoms()
        if (not a.IsInRing()) and (a.GetAtomicNum() in chain_elems)
    }
    if not non_ring:
        return {"n_rot_head": n_rot, "max_top_chain_ha": 0, "max_top_sub_ha": 0}

    # Build adjacency within non-ring backbone atoms
    adj: Dict[int, List[int]] = {i: [] for i in non_ring}
    for b in hm.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in non_ring and v in non_ring:
            adj[u].append(v)
            adj[v].append(u)

    visited = set()
    max_sub = 0
    max_chain = 0
    for start in sorted(non_ring):
        if start in visited:
            continue
        # Connected acyclic substituent component
        comp = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        # Skip single-atom substituent attached to ring (e.g. anchor [CH3] cap, -Me, -CF3 carbon)
        if len(comp) > max_sub:
            max_sub = len(comp)
        # Longest simple path inside component (small tree DFS)
        if len(comp) <= 20:
            for s in comp:
                # only start from leaves or isolated node for speed
                if len(adj[s]) <= 1:
                    dfs_stack = [(s, {s}, 1)]
                    while dfs_stack:
                        u, seen, dist = dfs_stack.pop()
                        if dist > max_chain:
                            max_chain = dist
                        for nb in adj[u]:
                            if nb not in seen:
                                dfs_stack.append((nb, seen | {nb}, dist + 1))
        else:
            max_chain = max(max_chain, len(comp))

    return {
        "n_rot_head": n_rot,
        "max_top_chain_ha": int(max_chain),
        "max_top_sub_ha": int(max_sub),
    }


def _run_xtb(xtb_bin: str, xyz_text: str, extra_args: List[str], timeout: int = 20, charge: int = 0) -> Dict:
    with tempfile.TemporaryDirectory(prefix="sams_dp_xtb_") as td:
        td_p = Path(td)
        (td_p / "in.xyz").write_text(xyz_text, encoding="utf-8")
        cmd = [xtb_bin, "in.xyz", "--gfn", "2"]
        if charge != 0:
            cmd += ["--chrg", str(int(charge))]
        cmd += extra_args
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        try:
            proc = subprocess.run(
                cmd,
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except Exception as exc:
            return {"ok": False, "reason": str(exc)}
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m_e = re.search(r"TOTAL ENERGY\s+([+-]?\d+\.\d+)\s+Eh", out)
        if not m_e:
            return {"ok": False, "reason": "no_energy"}
        e_eh = float(m_e.group(1))

        m_dip = re.search(
            r"molecular dipole:.*?full:\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
            out, re.S,
        )
        vec_D = None
        if m_dip:
            vx, vy, vz, tot_D = map(float, m_dip.groups())
            vec_D = np.array([vx, vy, vz]) * AU_TO_D
            if abs(float(np.linalg.norm(vec_D)) - tot_D) > 0.05 and abs(float(np.linalg.norm([vx, vy, vz])) - tot_D) < 0.05:
                vec_D = np.array([vx, vy, vz])

        charges = {}
        for ln in out.splitlines():
            mc = re.match(r"^\s*(\d+)\s+(\d+)\s+([A-Za-z]{1,2})\s+[+-]?\d+\.\d+\s+([+-]?\d+\.\d+)\s+\d+\.\d+", ln)
            if mc:
                charges[int(mc.group(1)) - 1] = (mc.group(3), float(mc.group(4)))

        return {"ok": True, "e_eh": e_eh, "vec_D": vec_D, "charges": charges}


def _primary_core_and_sub_atoms(head_mol: Chem.Mol, cap_idxs: List[int]) -> Tuple[List[int], List[int], List[int]]:
    """Separate anchor-attached fused aromatic core from twisted peripheral substituent rings."""
    ri = head_mol.GetRingInfo()
    arom_rings = [set(r) for r in ri.AtomRings() if all(head_mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if not arom_rings:
        all_arom = [a.GetIdx() for a in head_mol.GetAtoms() if a.GetIsAromatic()]
        return all_arom, all_arom, []
    systems = []
    for r in arom_rings:
        merged = set(r)
        rest = []
        for s in systems:
            if len(s & merged) >= 2:
                merged |= s
            else:
                rest.append(s)
        rest.append(merged)
        systems = rest
    cap_nbs = set()
    for ci in cap_idxs:
        for nb in head_mol.GetAtomWithIdx(ci).GetNeighbors():
            cap_nbs.add(nb.GetIdx())
    linked = [s for s in systems if s & cap_nbs]
    if linked:
        core_set = set().union(*linked) if len(linked) > 1 and all(len(s) == len(linked[0]) for s in linked) else max(linked, key=len)
    else:
        core_set = max(systems, key=len)
    all_arom = sorted({i for s in systems for i in s})
    core_list = sorted(core_set)
    sub_list = [i for i in all_arom if i not in core_set]
    return core_list, all_arom, sub_list


def _proj_area_A2(coords: np.ndarray, radii: np.ndarray, idxs: List[int], n_hat: np.ndarray, r_ref: np.ndarray) -> float:
    ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n_hat, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n_hat, u)
    sub_c = coords[idxs] - r_ref
    sub_r = radii[idxs]
    pu = sub_c @ u
    pv = sub_c @ v
    step = 0.25
    gu = np.arange((pu - sub_r).min() - 0.2, (pu + sub_r).max() + 0.2, step)
    gv = np.arange((pv - sub_r).min() - 0.2, (pv + sub_r).max() + 0.2, step)
    UU, VV = np.meshgrid(gu, gv)
    mask = np.zeros_like(UU, dtype=bool)
    for x, y, r in zip(pu, pv, sub_r):
        mask |= ((UU - x) ** 2 + (VV - y) ** 2) <= r * r
    return float(mask.sum() * (step ** 2))


def compute_bridge_length_3d_A(mol: Chem.Mol, fallback_d: float = 4.0) -> Tuple[float, bool]:
    """Measure 3D distance [A] from anchor P/C atom to nearest fused aromatic core atom (topo fallback)."""
    topo_d, is_conj = compute_bridge_length_A(mol, fallback_d=fallback_d)
    m_pa = mol.GetSubstructMatch(PA_SMARTS)
    m_ca = mol.GetSubstructMatch(CA_SMARTS) or mol.GetSubstructMatch(CA_ANION_SMARTS)
    ar = m_pa[0] if m_pa else (m_ca[0] if m_ca else None)
    if ar is None:
        return topo_d, is_conj
    ri = mol.GetRingInfo()
    arom_rings = [set(r) for r in ri.AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if not arom_rings:
        return topo_d, is_conj
    systems = []
    for r in arom_rings:
        merged = set(r)
        rest = []
        for s in systems:
            if len(s & merged) >= 2:
                merged |= s
            else:
                rest.append(s)
        rest.append(merged)
        systems = rest
    donor_core = max(systems, key=len)
    mh = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    if AllChem.EmbedMolecule(mh, p) < 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, p) < 0:
            return topo_d, is_conj
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=150)
    except Exception:
        pass
    conf = mh.GetConformer()
    pa = np.array(conf.GetAtomPosition(ar))
    dmin = min(float(np.linalg.norm(np.array(conf.GetAtomPosition(i)) - pa)) for i in donor_core)
    if not (1.2 <= dmin <= 20.0):
        return topo_d, is_conj
    return round(dmin, 3), is_conj


def _geom_and_area(xyz: str, cap_idxs: List[int], arom_idxs: List[int], vec_D: Optional[np.ndarray], core_idxs: Optional[List[int]] = None):
    lines = xyz.splitlines()
    n_at = int(lines[0].strip())
    coords = np.zeros((n_at, 3))
    elems = []
    for i in range(n_at):
        parts = lines[2 + i].split()
        elems.append(parts[0])
        coords[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
    r_cap = coords[cap_idxs].mean(axis=0)
    axis_idxs = core_idxs if core_idxs else arom_idxs
    r_arom = coords[axis_idxs].mean(axis=0)
    axis = r_arom - r_cap
    n_hat = axis / max(float(np.linalg.norm(axis)), 1e-6)
    mu_par = float(np.dot(vec_D, n_hat)) if vec_D is not None else 0.0
    proj_n = (coords - r_cap) @ n_hat
    heavy = [i for i in range(n_at) if elems[i] != "H"]
    d_head = float(max(2.5, max(proj_n[i] for i in heavy) - min(proj_n[i] for i in cap_idxs)))
    radii = np.array([VDW.get(el, 1.70) for el in elems])
    area = _proj_area_A2(coords, radii, list(range(n_at)), n_hat, r_cap)
    return coords, elems, radii, n_hat, r_cap, mu_par, d_head, area


def _compute_esp_top(coords: np.ndarray, elems: List[str], radii: np.ndarray, qs: np.ndarray, n_hat: np.ndarray, r_cap: np.ndarray) -> Tuple[float, float]:
    n_at = len(elems)
    proj_n = (coords - r_cap) @ n_hat
    heavy = [i for i in range(n_at) if elems[i] != "H"]
    n_mid = float(np.median([proj_n[i] for i in heavy]))

    cand_pts = []
    for i in heavy:
        if proj_n[i] < n_mid - 0.5:
            continue
        shell = coords[i] + (radii[i] + 1.45) * _SPHERE
        dists = np.linalg.norm(shell[:, None, :] - coords[None, :, :], axis=2)
        ok = np.all(dists >= (radii[None, :] + 1.30), axis=1) & (((shell - r_cap) @ n_hat) >= n_mid)
        if np.any(ok):
            cand_pts.append(shell[ok])
    if cand_pts:
        pts = np.vstack(cand_pts)
        d_mat = np.linalg.norm(pts[:, None, :] - coords[None, :, :], axis=2)
        esp = KE_KCAL * (qs[None, :] / np.maximum(d_mat, 0.5)).sum(axis=1)
        esp_min_top = float(np.min(esp))
    else:
        esp_min_top = 0.0

    lewis_top_q = [qs[i] for i in heavy if proj_n[i] >= n_mid and elems[i] in {"O", "S", "N", "F", "Cl", "Br", "P"}]
    q_min_top = float(min(lewis_top_q)) if lewis_top_q else 0.0
    return esp_min_top, q_min_top


def _load_cache(cache_path: Path) -> Dict[str, Dict]:
    global _CACHE_MEM, _CACHE_PATH, _CACHE_MTIME
    with _CACHE_LOCK:
        cpath_str = str(cache_path.resolve())
        mt = cache_path.stat().st_mtime if cache_path.is_file() else -1.0
        if _CACHE_MEM is not None and _CACHE_PATH == cpath_str and mt == _CACHE_MTIME:
            return _CACHE_MEM
        data: Dict[str, Dict] = {}
        if cache_path.is_file():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            ck = canon_smiles(k) or k
                            data[ck] = v
            except Exception:
                data = {}
        _CACHE_MEM = data
        _CACHE_PATH = cpath_str
        _CACHE_MTIME = mt
        return data


def _save_cache_entry(cache_path: Path, key: str, entry: Dict) -> None:
    global _CACHE_MEM, _CACHE_PATH, _CACHE_MTIME
    with _CACHE_LOCK:
        cpath_str = str(cache_path.resolve())
        if _CACHE_MEM is not None and _CACHE_PATH == cpath_str:
            data = dict(_CACHE_MEM)
        elif cache_path.is_file():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except Exception:
                data = {}
        else:
            data = {}
        data[key] = entry
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, cache_path)
            _CACHE_MEM = data
            _CACHE_PATH = cpath_str
            _CACHE_MTIME = cache_path.stat().st_mtime
        except Exception:
            pass


def compute_headgroup_descriptors(
    smiles: str,
    *,
    dft_dipole_D: Optional[float] = None,
    cache_path: Optional[Path] = None,
    use_cache: bool = True,
    dipole_mode: Optional[str] = None,
) -> Optional[Dict]:
    """Extract rigid-headgroup dipole, steric area, bridge length, ALPB wetting, and top-face ESP_min_top.

    dipole_mode: "mdp" (default, DFT-grade MACE-MDP s2 vector dipole; the production default locked by ADR-0011;
                 also controllable via SAMS_HEADGROUP_DIPOLE) or "xtb" (legacy v3.7 fallback preserving old 1D-PDD calibration).
                 Additive fields mu_head_par_mdp_D / mu_head_perp_mdp_D / mu_head_vec_mdp_D are always
                 recorded on newly computed entries when the dipole skill is available.
    """
    mode = (dipole_mode or os.environ.get("SAMS_HEADGROUP_DIPOLE", DEFAULT_HEADGROUP_DIPOLE) or "xtb").strip().lower()
    cs = canon_smiles(smiles)
    if not cs:
        return None
    cp = Path(cache_path) if cache_path else DEFAULT_CACHE_PATH
    if use_cache:
        cache = _load_cache(cp)
        if cs in cache:
            hit = dict(cache[cs])
            hit.setdefault("headgroup_source", "xtb_gfn2_rigid")
            if mode == "mdp":
                mdp_v = hit.get("mu_head_par_mdp_v39_D") if hit.get("mu_head_par_mdp_v39_D") is not None else hit.get("mu_head_par_mdp_D")
                if mdp_v is not None:
                    hit.setdefault("mu_head_par_xtb_D", hit.get("mu_head_par_D"))
                    hit["mu_head_par_D"] = mdp_v
            elif mode == "xtb" and hit.get("mu_head_par_xtb_D") is not None:
                hit["mu_head_par_D"] = hit["mu_head_par_xtb_D"]
            if "max_top_chain_ha" not in hit or "n_rot_head" not in hit:
                hit.update(headgroup_flexibility_metrics(cs))
            hit["from_headgroup_cache"] = True
            return hit

    mol = Chem.MolFromSmiles(cs)
    if mol is None:
        return None
    anchor_type = detect_anchor_type(mol)
    d_bridge_topo, is_conj_br = compute_bridge_length_A(mol)
    d_bridge_3d, _ = compute_bridge_length_3d_A(mol)
    d_bridge = d_bridge_topo
    dec = extract_clean_multi_anchor_head(mol)
    if not dec.get("ok"):
        # Non-SAM or bare aromatic core fallback: use whole molecule
        alpha_mr = 0.3964 * Crippen.MolMR(mol)
        return {
            "smiles": cs,
            "anchor_type": anchor_type,
            "d_bridge_A": round(d_bridge, 3),
            "is_conj_bridge": bool(is_conj_br),
            "mu_head_par_D": -2.0,
            "area_mol_A2": round(max(30.0, 2.5 * mol.GetNumHeavyAtoms()), 2),
            "d_head_A": 5.5,
            "alpha_mr_A3": round(alpha_mr, 3),
            "dg_dmso_kcal": None,
            "dg_h2o_kcal": None,
            "dg_dmso_per_ha": None,
            "dg_h2o_per_ha": None,
            "esp_min_top": None,
            "q_min_top": None,
            "headgroup_source": "minimal_fallback",
            "from_headgroup_cache": False,
        }

    m = Chem.Mol(dec["head_mol"])
    cap_idxs, arom_idxs = [], []
    for a in m.GetAtoms():
        if a.GetAtomMapNum() == 99:
            cap_idxs.append(a.GetIdx())
            a.SetAtomMapNum(0)
        elif a.GetIsAromatic():
            arom_idxs.append(a.GetIdx())
    if not cap_idxs or not arom_idxs:
        return None

    core_idxs, _, sub_idxs = _primary_core_and_sub_atoms(m, cap_idxs)
    m_h = Chem.AddHs(m)
    core_with_h = set(core_idxs) | set(cap_idxs)
    for i in list(core_with_h):
        for nb in m_h.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetAtomicNum() == 1:
                core_with_h.add(nb.GetIdx())
    core_with_h = sorted(core_with_h)
    n_confs = 1 if int(dec["n_rot_head"]) == 0 else min(6, 2 * int(dec["n_rot_head"]) + 2)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.pruneRmsThresh = 0.35
    cids = list(AllChem.EmbedMultipleConfs(m_h, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        c0 = AllChem.EmbedMolecule(m_h, params)
        cids = [c0] if c0 >= 0 else []
    if not cids:
        return None

    xtb_bin = _find_xtb()
    alpha_mr = 0.3964 * Crippen.MolMR(dec["head_mol"])
    n_ha = max(1, dec["head_mol"].GetNumHeavyAtoms())
    head_charge = int(Chem.GetFormalCharge(m_h))

    flex = headgroup_flexibility_metrics(dec["head_mol"])
    if xtb_bin:
        confs = []
        for cid in cids:
            m_one = Chem.Mol(m_h)
            m_one.RemoveAllConformers()
            m_one.AddConformer(m_h.GetConformer(cid), assignId=True)
            try:
                AllChem.MMFFOptimizeMolecule(m_one, maxIters=300)
            except Exception:
                pass
            xyz = Chem.MolToXYZBlock(m_one)
            rg = _run_xtb(xtb_bin, xyz, ["--scc"], timeout=15, charge=head_charge)
            if rg.get("ok"):
                confs.append((xyz, rg))
        if confs:
            e_ev = np.array([rg["e_eh"] * HARTREE_TO_EV for _, rg in confs])
            w = np.exp(-(e_ev - e_ev.min()) / VT)
            w /= w.sum()
            k_best = int(np.argmin(e_ev))
            xyz_best, rg_best = confs[k_best]

            mu_pars = []
            mu_pars_mdp = []
            mu_tops = []
            mdp_best_info = None
            for idx_c, (xyz, rg) in enumerate(confs):
                c_coords, c_elems, _, c_nhat, _, mp, _, _ = _geom_and_area(xyz, cap_idxs, arom_idxs, rg["vec_D"], core_idxs=core_idxs)
                mu_pars.append(mp)
                c_qs = np.array([rg["charges"].get(i, (c_elems[i], 0.0))[1] for i in range(len(c_elems))])
                c_rcore = c_coords[core_idxs].mean(axis=0)
                z_rel = (c_coords - c_rcore) @ c_nhat
                top_mask = z_rel > 0.0
                mu_tops.append(float(np.sum(c_qs[top_mask] * z_rel[top_mask]) * 4.803204))
                mi = _predict_mdp_headgroup(c_elems, c_coords, c_nhat)
                if mi is not None:
                    mu_pars_mdp.append(float(mi["mu_head_par_mdp_D"]))
                    if idx_c == k_best:
                        mdp_best_info = mi
            mu_par_avg = float(np.sum(w * np.array(mu_pars)))
            mu_top_avg = float(np.sum(w * np.array(mu_tops)))
            if dec["has_iodine"] and dft_dipole_D is not None and abs(mu_par_avg) > dft_dipole_D + 1.0:
                mu_par_avg = math.copysign(float(dft_dipole_D), mu_par_avg)

            coords, elems, radii, n_hat, r_cap, _, d_head, area = _geom_and_area(xyz_best, cap_idxs, arom_idxs, rg_best["vec_D"], core_idxs=core_idxs)
            area_core = _proj_area_A2(coords, radii, core_with_h, n_hat, r_cap)
            qs = np.array([rg_best["charges"].get(i, (elems[i], 0.0))[1] for i in range(len(elems))])
            esp_min_top, q_min_top = _compute_esp_top(coords, elems, radii, qs, n_hat, r_cap)

            mdp_info = None
            if len(mu_pars_mdp) == len(confs) and mdp_best_info is not None:
                mdp_info = dict(mdp_best_info)
                mdp_info["mu_head_par_mdp_D"] = round(float(np.sum(w * np.array(mu_pars_mdp))), 4)
            elif mdp_best_info is not None:
                mdp_info = dict(mdp_best_info)
            else:
                mdp_info = _predict_mdp_headgroup(elems, coords, n_hat)
            mu_par_primary = mu_par_avg
            hg_src = "xtb_gfn2_rigid"
            if mode == "mdp" and mdp_info is not None:
                mu_par_primary = float(mdp_info["mu_head_par_mdp_D"])
                hg_src = "mdp_s2_boltz"

            r_dmso = _run_xtb(xtb_bin, xyz_best, ["--scc", "--alpb", "dmso"], timeout=15, charge=head_charge)
            r_h2o = _run_xtb(xtb_bin, xyz_best, ["--scc", "--alpb", "water"], timeout=15, charge=head_charge)
            dg_dmso = float((r_dmso["e_eh"] - rg_best["e_eh"]) * HARTREE_TO_KCAL) if r_dmso.get("ok") else None
            dg_h2o = float((r_h2o["e_eh"] - rg_best["e_eh"]) * HARTREE_TO_KCAL) if r_h2o.get("ok") else None

            entry = {
                "smiles": cs,
                "anchor_type": anchor_type,
                "n_anchors": dec["n_anchors"],
                "d_bridge_A": round(d_bridge, 3),
                "d_bridge_topo_A": round(d_bridge_topo, 3),
                "d_bridge_3d_A": round(d_bridge_3d, 3),
                "is_conj_bridge": bool(is_conj_br),
                "mu_head_par_D": round(mu_par_primary, 4),
                "mu_head_par_xtb_D": round(mu_par_avg, 4),
                "mu_head_par_xtb_v39_D": round(mu_par_avg, 4),
                "mu_top_par_xtb_D": round(mu_top_avg, 4),
                "area_mol_A2": round(area, 2),
                "area_mol_v39_A2": round(area, 2),
                "area_core_A2": round(area_core, 2),
                "d_head_A": round(d_head, 3),
                "d_head_v39_A": round(d_head, 3),
                "n_confs_v39": len(confs),
                "has_sub_ring": len(sub_idxs) > 0,
                "alpha_mr_A3": round(alpha_mr, 3),
                "dg_dmso_kcal": round(dg_dmso, 3) if dg_dmso is not None else None,
                "dg_h2o_kcal": round(dg_h2o, 3) if dg_h2o is not None else None,
                "dg_dmso_per_ha": round(dg_dmso / n_ha, 4) if dg_dmso is not None else None,
                "dg_h2o_per_ha": round(dg_h2o / n_ha, 4) if dg_h2o is not None else None,
                "esp_min_top": round(esp_min_top, 3),
                "q_min_top": round(q_min_top, 4),
                "n_rot_head": flex["n_rot_head"],
                "max_top_chain_ha": flex["max_top_chain_ha"],
                "max_top_sub_ha": flex["max_top_sub_ha"],
                "headgroup_source": hg_src,
                "from_headgroup_cache": False,
            }
            if mdp_info is not None:
                entry.update({
                    "mu_head_par_mdp_D": mdp_info["mu_head_par_mdp_D"],
                    "mu_head_par_mdp_v39_D": mdp_info["mu_head_par_mdp_D"],
                    "mu_head_perp_mdp_D": mdp_info["mu_head_perp_mdp_D"],
                    "mu_head_mag_mdp_D": mdp_info["mu_head_mag_mdp_D"],
                    "mu_head_vec_mdp_D": mdp_info["mu_head_vec_mdp_D"],
                })
            if use_cache:
                _save_cache_entry(cp, cs, {k: v for k, v in entry.items() if k != "from_headgroup_cache"})
            return entry

    # Graceful RDKit-only fallback if xtb is absent on the user's machine
    m_one = Chem.Mol(m_h)
    m_one.RemoveAllConformers()
    m_one.AddConformer(m_h.GetConformer(cids[0]), assignId=True)
    try:
        AllChem.MMFFOptimizeMolecule(m_one, maxIters=300)
    except Exception:
        pass
    AllChem.ComputeGasteigerCharges(m_one)
    xyz = Chem.MolToXYZBlock(m_one)
    conf = m_one.GetConformer()
    qs = np.array([
        float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") and math.isfinite(float(a.GetProp("_GasteigerCharge"))) else 0.0
        for a in m_one.GetAtoms()
    ])
    pos = np.array([list(conf.GetAtomPosition(i)) for i in range(m_one.GetNumAtoms())])
    pos_centered = pos - pos.mean(axis=0, keepdims=True)
    # Dipole in Debye: sum(q_i * (r_i - r_mean) [A]) * 4.8032 (gauge-invariant even if sum(q) != 0)
    vec_D = np.sum(qs[:, None] * pos_centered, axis=0) * 4.803204
    coords, elems, radii, n_hat, r_cap, mu_par, d_head, area = _geom_and_area(xyz, cap_idxs, arom_idxs, vec_D)
    esp_min_top, q_min_top = _compute_esp_top(coords, elems, radii, qs, n_hat, r_cap)
    mdp_info = _predict_mdp_headgroup(elems, coords, n_hat)
    fb_src = "rdkit_fallback"
    if mdp_info is not None:
        mu_par = float(mdp_info["mu_head_par_mdp_D"])
        fb_src = "mdp_mmff_fallback"
    out_fb = {
        "smiles": cs,
        "anchor_type": anchor_type,
        "n_anchors": dec["n_anchors"],
        "d_bridge_A": round(d_bridge, 3),
        "is_conj_bridge": bool(is_conj_br),
        "mu_head_par_D": round(mu_par, 4),
        "area_mol_A2": round(area, 2),
        "d_head_A": round(d_head, 3),
        "alpha_mr_A3": round(alpha_mr, 3),
        "dg_dmso_kcal": None,
        "dg_h2o_kcal": None,
        "dg_dmso_per_ha": None,
        "dg_h2o_per_ha": None,
        "esp_min_top": round(esp_min_top, 3),
        "q_min_top": round(q_min_top, 4),
        "n_rot_head": flex["n_rot_head"],
        "max_top_chain_ha": flex["max_top_chain_ha"],
        "max_top_sub_ha": flex["max_top_sub_ha"],
        "headgroup_source": fb_src,
        "from_headgroup_cache": False,
    }
    if mdp_info is not None:
        out_fb.update({
            "mu_head_par_mdp_D": mdp_info["mu_head_par_mdp_D"],
            "mu_head_perp_mdp_D": mdp_info["mu_head_perp_mdp_D"],
            "mu_head_mag_mdp_D": mdp_info["mu_head_mag_mdp_D"],
            "mu_head_vec_mdp_D": mdp_info["mu_head_vec_mdp_D"],
        })
    return out_fb
