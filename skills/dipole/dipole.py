"""dipole — 二次微调的 MACE 模型预测分子偶极（Debye）。

链路：SMILES →(3D 构象)→ ase.Atoms → MACE → **Debye**。

⚠️ 三个必须知道的坑：

1. **`atoms.get_potential_energy()` 返回的是偶极，单位 D，不是 eV。**
   训练时用 `energy_key=dipole_mag` 把偶极塞进了能量位，接口没改名。
2. **几何决定一切。** ft204 是在 **xTB 优化几何** 上训的：
   | 几何 | MAE | Spearman |
   |---|---|---|
   | xTB（与训练同源） | **0.41 D** | 0.82 |
   | ETKDG+MMFF（本模块默认） | **1.47 D** | 0.41 |
   所以 ETKDG 只能当定性；要数值就传 `geom=`。
3. **这台机器的 CUDA 用不了**（GTX 1060 是 sm_61，装的 torch 只支持 sm_75+）。
   默认强制 CPU；有可用 GPU 的机器用 `PEROV_MACE_DEVICE=cuda` 覆盖。

    dipole(smiles_or_mol, geom=None, seed=42) -> (D | None, reason | None)
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

REASONS = {
    "UNPARSABLE": "SMILES 解析失败",
    "NO_CONFORMER": "3D 构象没建出来（见 conformer3d 的 reason）",
    "UNSUPPORTED_ELEMENT": "分子含 MACE 词表外的元素",
    "BAD_GEOMETRY": "原子重叠（最小间距 < 0.70 Å）或坐标非有限",
    "MODEL_UNAVAILABLE": "权重文件或 mace 包不可用",
    "INFERENCE_FAILED": "前向传播抛异常",
}

# MACE SAM-domain 词表（z_table）：H C N O F P S Cl Br I
SUPPORTED_Z = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
MIN_PAIR_DISTANCE_A = 0.70

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
_DEFAULT_MODEL = _REPO / "models" / "samdomain_dipole_ft821.model"
MODEL = Path(os.environ.get("PEROV_MACE_MODEL", _DEFAULT_MODEL))

_CALC = None
_LOCK = threading.Lock()


def _device() -> str:
    return os.environ.get("PEROV_MACE_DEVICE", "cpu")


def _calc():
    global _CALC
    if _CALC is not None:
        return _CALC
    if not MODEL.is_file():
        raise RuntimeError(f"权重不在: {MODEL}")
    try:
        from mace.calculators import MACECalculator
    except ImportError as exc:
        raise RuntimeError(f"mace 包不可用: {exc}") from exc
    _CALC = MACECalculator(model_paths=str(MODEL), device=_device(), default_dtype="float64")
    return _CALC


def env_info() -> dict:
    import mace
    import torch
    return {"model": MODEL.name, "device": _device(), "mace": getattr(mace, "__version__", "?"),
            "torch": torch.__version__}


def _as_geom(mol_or_smiles, geom, seed):
    """-> (numbers, positions) 或 (None, reason)。"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else None
    if mol is None:
        try:
            mol = Chem.MolFromSmiles(mol_or_smiles)
        except Exception:                                  # noqa: BLE001
            mol = None
        if mol is None:
            return None, "UNPARSABLE"

    if geom is None:                                       # 自己建构象
        sys.path.insert(0, str(_HERE.parents[1] / "conformer3d"))
        from conformer3d import conformer
        built, why = conformer(mol, seed=seed, max_atoms=0)   # MACE 没有 max_nodes 限制
        if built is None:
            return None, why or "NO_CONFORMER"
        numbers = [a.GetAtomicNum() for a in built.GetAtoms()]
        pos = np.asarray(built.GetConformer().GetPositions(), dtype=float)
    elif isinstance(geom, Chem.Mol):
        if geom.GetNumConformers() == 0:
            return None, "NO_CONFORMER"
        numbers = [a.GetAtomicNum() for a in geom.GetAtoms()]
        pos = np.asarray(geom.GetConformer().GetPositions(), dtype=float)
    else:                                                  # (symbols, positions) 或 (numbers, positions)
        syms, pos = geom
        conv = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16,
                "Cl": 17, "Br": 35, "I": 53}
        numbers = []
        for s in syms:
            # 词表外的元素给 -1，交给下面 SUPPORTED_Z 挡掉（不能直接 int('Se') 崩掉）
            numbers.append(conv.get(s, -1) if isinstance(s, str) else int(s))
        pos = np.asarray(pos, dtype=float)

    unsupported = sorted(set(int(z) for z in numbers) - SUPPORTED_Z)
    if unsupported:
        return None, f"UNSUPPORTED_ELEMENT: {unsupported}"
    if not np.isfinite(pos).all():
        return None, "BAD_GEOMETRY: 坐标含 NaN/inf"
    if len(pos) > 1:
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((d * d).sum(-1))
        np.fill_diagonal(dist, np.inf)          # 只为了排除自身，不能拿它判有限性
        if float(dist.min()) < MIN_PAIR_DISTANCE_A:
            return None, f"BAD_GEOMETRY: 最小原子间距 {float(dist.min()):.2f} Å"
    return (numbers, pos), None


def dipole(mol_or_smiles, geom=None, seed: int = 42) -> Tuple[Optional[float], Optional[str]]:
    """-> (偶极 D | None, reason | None)。

    geom=None       用 ETKDG+MMFF 构象（快，MAE ~1.5 D，只当定性）
    geom=(sym, pos) 用给定几何（传 xTB 几何时 MAE ~0.41 D，与训练同源）
    """
    got, why = _as_geom(mol_or_smiles, geom, seed)
    if got is None:
        return None, why or "NO_CONFORMER"
    numbers, pos = got

    try:
        from ase import Atoms
        # ASE MACECalculator 在实例上持有可变 atoms/results，多线程必须串行加锁防止串数
        with _LOCK:
            calc = _calc()
            atoms = Atoms(numbers=numbers, positions=pos)
            atoms.calc = calc
            val = float(atoms.get_potential_energy())          # ← Debye，不是 eV
    except RuntimeError as exc:
        msg = str(exc)
        if "权重不在" in msg or "mace 包不可用" in msg:
            return None, f"MODEL_UNAVAILABLE: {msg[:140]}"
        return None, f"INFERENCE_FAILED: {msg[:140]}"
    except Exception as exc:                               # noqa: BLE001
        return None, f"INFERENCE_FAILED: {str(exc)[:140]}"
    if not np.isfinite(val):
        return None, "INFERENCE_FAILED: non-finite"
    return round(val, 3), None


if __name__ == "__main__":
    import time

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    info = env_info()
    print(f"dipole — {info['model']}  device={info['device']}  mace {info['mace']}")
    print("  口径: ETKDG 构象 MAE ~1.5 D（只当定性）｜xTB 几何 MAE ~0.41 D（与训练同源）")

    if len(sys.argv) > 1:
        v, why = dipole(" ".join(sys.argv[1:]))
        print(v if v is not None else why)
        raise SystemExit(0)

    t0 = time.time()
    CASES = [("4PACz 型", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"),
             ("苯", "c1ccccc1"),
             ("水", "O"),
             ("含 Si（不支持）", "[Si](C)(C)(C)C")]
    for name, smi in CASES:
        v, why = dipole(smi)
        print(f"  {name:<14} {v if v is not None else why}")
    print(f"  ({time.time() - t0:.1f}s / {len(CASES)} 个，CPU)")
