"""xtb_cache.py — xTB 几何的磁盘缓存（每分子 2.1 s，现在每轮都在重算）。

    from xtb_cache import geom
    mol, why = geom(smiles, seed=42)     # 命中就直接读 .mol，不跑 xtb

缓存键 = sha1(canonical SMILES + seed)，存 SDF（带键级 + 3D 坐标，不是裸 xyz）。
为什么存 SDF：`Chem.MolToMolBlock` 保留键级和显式氢，读回来和原分子等价；
存 xyz 则要靠 DetermineBonds 猜键，偶极/对称性都会受影响。

下游共用：`scorer._backend_local`（打分）和 `g16._build_coms`（DFT 验证）都走这里，
所以同一分子在「打分 → 验证」之间不会再算第二遍 xTB。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "xtb_geom"
SKILLS = HERE.parent / "skills"


def _use(mod: str) -> None:
    p = str(SKILLS / mod)
    if p not in sys.path:
        sys.path.insert(0, p)


def key_of(smiles: str, seed: int = 42) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    can = Chem.MolToSmiles(mol) if mol else smiles
    return hashlib.sha1(f"{can}|{seed}".encode()).hexdigest()[:16]


def _save_dip(dip_path: Path, info: dict) -> None:
    import json
    import os
    import uuid

    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = dip_path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dip_path)
    except Exception:                                  # noqa: BLE001
        tmp.unlink(missing_ok=True)


def _load_dip(dip_path: Path):
    import json

    if not dip_path.is_file():
        return None
    try:
        d = json.loads(dip_path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("vec_D") and d.get("axial_cos") is not None:
            return d
    except Exception:                                  # noqa: BLE001
        return None
    return None


def _extract_dip_from_mol(mol):
    if mol is None or not mol.HasProp("xtb_dipole_vec_D"):
        return None
    try:
        vec = [float(x) for x in mol.GetProp("xtb_dipole_vec_D").split(",")]
        tot = float(mol.GetProp("xtb_dipole_tot_D")) if mol.HasProp("xtb_dipole_tot_D") else None
        cos_v = float(mol.GetProp("xtb_axial_cos")) if mol.HasProp("xtb_axial_cos") else None
        return {"vec_D": vec, "tot_D": tot, "axial_cos": cos_v}
    except Exception:                                  # noqa: BLE001
        return None


def geom_and_dipole(smiles: str, seed: int = 42, use_cache: bool = True, need_dipole: bool = True):
    """SMILES -> (Mol | None, dip_info | None, reason | None)。

    dip_info = {'vec_D': [vx, vy, vz], 'tot_D': float, 'axial_cos': float}。
    当 need_dipole=False 时（如仅需 3D 构象做 MACE 偶极/PySCF/3D 预览），命中 .mol 后直接返回，
    避免为已弃用的 axial_cos 重复启动 xtb --scc 子进程。
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    _use("conformer3d")
    from conformer3d import compute_axial_cos, xtb_conformer, xtb_dipole_vector

    key = key_of(smiles, seed)
    p = CACHE / f"{key}.mol"
    dp = CACHE / f"{key}.dip.json"

    if use_cache and p.is_file():
        try:
            mol = Chem.MolFromMolBlock(p.read_text(encoding="utf-8"),
                                       removeHs=False, sanitize=True)
            if mol is not None and mol.GetNumConformers():
                dip = _load_dip(dp)
                if need_dipole and dip is None:
                    dip, _ = xtb_dipole_vector(mol)
                    if dip is not None:
                        _save_dip(dp, dip)
                return mol, dip, None
        except Exception:                             # noqa: BLE001
            pass

    mol, why = xtb_conformer(smiles, seed=seed)
    if mol is None:
        return None, None, why
    CACHE.mkdir(parents=True, exist_ok=True)
    import os
    import uuid
    tmp = p.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:                                  # noqa: BLE001
        tmp.unlink(missing_ok=True)

    dip = _extract_dip_from_mol(mol)
    if dip is not None and dip.get("axial_cos") is None and dip.get("vec_D"):
        dip["axial_cos"] = compute_axial_cos(mol, dip["vec_D"])
    if dip is not None:
        _save_dip(dp, dip)
    return mol, dip, None


def geom(smiles: str, seed: int = 42, use_cache: bool = True):
    """SMILES -> (带显式氢 + xTB 几何的 Mol | None, reason | None)。"""
    mol, _, why = geom_and_dipole(smiles, seed=seed, use_cache=use_cache, need_dipole=False)
    return mol, why


def stats() -> dict:
    n = len(list(CACHE.glob("*.mol"))) if CACHE.is_dir() else 0
    size = sum(f.stat().st_size for f in CACHE.glob("*.mol")) if n else 0
    return {"n": n, "MB": round(size / 2**20, 2), "dir": str(CACHE)}


if __name__ == "__main__":
    import time

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cases = ["O=P(O)(O)CCn1c2ccccc2c2ccccc21",
             "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21",
             "C1=CC2=C(C=C1)OC3=C2C=CC4=C3C5=C(C=C(C=C5)Cl)N4CCCCP(=O)(O)O"]
    for tag, uc in (("冷缓存", False), ("热缓存", True)):
        t0 = time.time()
        for s in cases:
            mol, why = geom(s, use_cache=uc)
            assert mol is not None, why
        dt = (time.time() - t0) / len(cases)
        print(f"{tag}: {dt:.2f} s/个   （{len(cases)} 个共 {time.time() - t0:.1f}s）")
    print("缓存:", stats())
