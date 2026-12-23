"""dipole — 微调 MACE 模型预测分子偶极（标量模长 + 3D 矢量分量 μx/μy/μz，单位 Debye）。

默认模型：`samdomain_dipole_mdp_s2_821.model`（`AtomicDielectricMACE` 矢量头，基于 `MACE-MDP`
在 641 条自有 `G16 B3LYP/def2-SVP // GFN2-xTB` 偶极三分量上二次微调）。
实测（同 ft821 切分；641/151 为家族分层同分布内插，非跨骨架泛化）：
  - VAL151：MAE 0.0534 D / RMSE 0.0732 D / r 0.9993 / cos +0.9996（原 ft821: 0.7710 D）
  - 严格 OOD17（未见 B/D/E 核；原 OOD18 含 1 条训练重叠 C0_Me_Me-4PACz 已剔除）：
    MAE 0.0387 D / r 0.9995 / Spearman 1.0000 / cos +0.9997（原 ft821: 0.6580 D）
  - 外部零泄漏中性集 n=109：MAE 0.1407 D（ft821: 1.2321 D / GFN2-xTB: 0.6626 D）

权重查找顺序（不依赖固定目录层级，git worktree 也可用）：
  1. `PEROV_MACE_MODEL`（显式文件路径，相对路径会回退到仓库根解析）；
  2. `PEROV_MACE_MODEL_DIR`（目录环境变量，优先于仓库内 models/）；
  3. 当前仓库 `models/`；
  4. 通过 `.git` / git common-dir 解析出的主仓库根 `models/`。

兼容回退：
  - 通过环境变量 `PEROV_MACE_MODEL` 指向 `samdomain_dipole_ft821.model`（或任意旧标量 `MACE` 权重）
    即可一键回退，无需改调用代码。

注意：
  1. **几何决定精度**：模型在 **GFN2-xTB 优化几何** 上微调，要数值请传 `geom=`。
  2. **词表 10 元素**：H C N O F P S Cl Br I（含 Si/Se 会返回 `UNSUPPORTED_ELEMENT`）。
  3. **勿用 `mdp_s2_prod1` 的 `polarizability` 输出**：训练时极化率 readout 冻结而 `products.1` 为偶极微调，
     本模块只对外提供 `dipole`、`vec_D`、以及可选原子 `charges` / `atomic_dipoles_D`。
  4. **GPU 自动选择**：优先使用算力 >= sm_75 的 CUDA（如 RTX 3050 sm_86）；sm_61 等老卡或显式设
     `PEROV_MACE_DEVICE=cpu` 时走 CPU。

公开接口：
    dipole(mol_or_smiles, geom=None, seed=42) -> (D | None, reason | None)
    dipole_vector(mol_or_smiles, geom=None, seed=42, include_atomic=False) -> (dict | None, reason | None)
    dipole_batch(items, include_atomic=False) -> list[(dict | None, reason | None)]
    env_info() -> dict
    model_tag() -> str
"""
from __future__ import annotations

import inspect
import os
import sys
import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

DEBYE_PER_EA = 4.803204712570263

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
_SYM_TO_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16,
             "Cl": 17, "Br": 35, "I": 53}
MIN_PAIR_DISTANCE_A = 0.70
VECTOR_MODEL_CLASSES = ("AtomicDielectricMACE", "AtomicDipolesMACE")
MAX_BATCH_SIZE = 8     # RTX 3050 8GB sweet spot (cap by molecule count)
MAX_BATCH_ATOMS = 240  # Atom-budget cap to prevent WDDM shared-memory spill on large biaryl/dimer SAMs

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
_MODEL_FILENAMES = (
    "samdomain_dipole_mdp_s2_821.model",
    "samdomain_dipole_ft821.model",
)


def _git_common_root() -> Optional[Path]:
    """解析当前 checkout 的主仓库根目录（兼容 linked worktree 的 `.git` 文件）。"""
    for parent in _HERE.parents:
        g = parent / ".git"
        if not g.exists():
            continue
        try:
            if g.is_dir():
                common = g
            else:
                text = g.read_text(encoding="utf-8", errors="replace").strip()
                if not text.lower().startswith("gitdir:"):
                    return parent
                raw = text.split(":", 1)[1].strip()
                gitdir = Path(raw)
                if not gitdir.is_absolute():
                    gitdir = (parent / gitdir).resolve()
                cd_file = gitdir / "commondir"
                if cd_file.is_file():
                    cd = cd_file.read_text(encoding="utf-8", errors="replace").strip()
                    common = (gitdir / cd).resolve() if cd else gitdir
                else:
                    common = gitdir.resolve()
            return common.parent
        except Exception:                              # noqa: BLE001
            return parent
    return None


def _model_search_dirs() -> List[Path]:
    dirs: List[Path] = []
    env_dir = os.environ.get("PEROV_MACE_MODEL_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.append(_REPO / "models")
    common_root = _git_common_root()
    if common_root is not None and common_root != _REPO:
        dirs.append(common_root / "models")
    seen: set[str] = set()
    uniq: List[Path] = []
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    return uniq


def _resolve_default_model() -> Path:
    dirs = _model_search_dirs()
    for d in dirs:
        for name in _MODEL_FILENAMES:
            p = d / name
            if p.is_file():
                return p
    return dirs[0] / _MODEL_FILENAMES[0]


def _candidate_model_paths() -> List[Path]:
    """仅供诊断/测试：列出当前权重查找顺序中的全部候选路径。"""
    return [d / name for d in _model_search_dirs() for name in _MODEL_FILENAMES]


_DEFAULT_MODEL = _resolve_default_model()
MODEL = Path(os.environ.get("PEROV_MACE_MODEL", str(_DEFAULT_MODEL)))

_HANDLE_CACHE: dict[Tuple[str, str], dict[str, Any]] = {}
_LOCK = threading.Lock()


def _current_model_path() -> Path:
    env = os.environ.get("PEROV_MACE_MODEL", "").strip()
    if env:
        p = Path(env).expanduser()
        if p.is_file() or p.is_absolute():
            return p
        for base in (_REPO, _git_common_root()):
            if base is not None and (base / p).is_file():
                return base / p
        return p
    if MODEL != _DEFAULT_MODEL:
        return Path(MODEL)
    return _resolve_default_model()


def model_tag(path: Optional[Path] = None) -> str:
    """短标识，用于 score_cache 分桶与 campaign 记账（mdp821 / offmu821 / ft821 / ft204）。"""
    name = (path or _current_model_path()).name.lower()
    if "mdp" in name:
        return "mdp821"
    if "offmu" in name:
        return "offmu821"
    if "ft204" in name:
        return "ft204"
    if "ft821" in name:
        return "ft821"
    return Path(name).stem[:24]


def _device() -> str:
    env = os.environ.get("PEROV_MACE_DEVICE", "").strip().lower()
    if env:
        return env
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            if (major, minor) >= (7, 5):
                return "cuda"
    except Exception:                                  # noqa: BLE001
        pass
    return "cpu"


def _make_vector_kwargs(model) -> dict[str, bool]:
    sig = inspect.signature(model.forward)
    kwargs: dict[str, bool] = {}
    for k, v in (
        ("training", False),
        ("compute_force", False),
        ("compute_virials", False),
        ("compute_stress", False),
        ("compute_displacement", False),
        ("compute_dielectric_derivatives", False),
        ("compute_polarizability", False),
        ("compute_edge_forces", False),
        ("compute_atomic_stresses", False),
        ("compute_dipole", True),
    ):
        if k in sig.parameters:
            kwargs[k] = v
    return kwargs


def _safe_torch_load(path: Path, map_location: str):
    import torch

    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _load_handle(model_path: Optional[Path] = None, dev: Optional[str] = None) -> dict[str, Any]:
    """加载并缓存模型句柄（必须在 _LOCK 内调用）。"""
    mp = Path(model_path) if model_path is not None else _current_model_path()
    dv = dev or _device()
    key = (str(mp.resolve()) if mp.exists() else str(mp), dv)
    if key in _HANDLE_CACHE:
        return _HANDLE_CACHE[key]
    if not mp.is_file():
        raise RuntimeError(f"权重不在: {mp}")
    try:
        import torch
        import mace  # noqa: F401
        from mace.tools.utils import AtomicNumberTable
    except ImportError as exc:
        raise RuntimeError(f"mace 包不可用: {exc}") from exc

    raw = _safe_torch_load(mp, map_location=dv)
    cls_name = raw.__class__.__name__
    if cls_name in VECTOR_MODEL_CLASSES:
        import torch

        # float32 实测在 RTX 3050 上提速 25x (28.6 ms/mol @ bs=8)，且与 HPC A800 float64 偏差仅 7.3e-6 D
        raw = raw.to(dtype=torch.float32, device=dv)
        raw.eval()
        z_table = AtomicNumberTable([int(z) for z in raw.atomic_numbers])
        r_max = float(raw.r_max)
        call_kw = _make_vector_kwargs(raw)
        handle: dict[str, Any] = {
            "kind": "vector",
            "model_class": cls_name,
            "model_path": mp,
            "model_name": mp.name,
            "device": dv,
            "dtype": torch.float32,
            "model": raw,
            "z_table": z_table,
            "r_max": r_max,
            "call_kwargs": call_kw,
            "sign": 1,
        }
    else:
        del raw
        from mace.calculators import MACECalculator

        calc = MACECalculator(model_paths=str(mp), device=dv, default_dtype="float64")
        handle = {
            "kind": "scalar",
            "model_class": cls_name,
            "model_path": mp,
            "model_name": mp.name,
            "device": dv,
            "calc": calc,
        }
    _HANDLE_CACHE[key] = handle
    return handle


def reload_model() -> None:
    """清空模型缓存，便于测试或热切换 `PEROV_MACE_MODEL`。"""
    with _LOCK:
        _HANDLE_CACHE.clear()


def env_info() -> dict:
    import mace
    import torch

    mp = _current_model_path()
    dv = _device()
    cls_name = "?"
    is_vec = False
    try:
        with _LOCK:
            h = _load_handle(mp, dv)
            cls_name = h["model_class"]
            is_vec = h["kind"] == "vector"
    except Exception:                                  # noqa: BLE001
        pass
    return {
        "model": mp.name,
        "model_path": str(mp),
        "model_tag": model_tag(mp),
        "model_class": cls_name,
        "is_vector": is_vec,
        "device": dv,
        "mace": getattr(mace, "__version__", "?"),
        "torch": torch.__version__,
    }


def _as_geom(mol_or_smiles, geom, seed):
    """-> (numbers, positions) 或 (None, reason)。"""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    if geom is None:                                       # 自己建构象
        mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else None
        if mol is None:
            try:
                mol = Chem.MolFromSmiles(mol_or_smiles)
            except Exception:                              # noqa: BLE001
                mol = None
            if mol is None:
                return None, "UNPARSABLE"
        sys.path.insert(0, str(_HERE.parents[1] / "conformer3d"))
        from conformer3d import conformer

        built, why = conformer(mol, seed=seed, max_atoms=0)
        if built is None:
            return None, why or "NO_CONFORMER"
        numbers = [a.GetAtomicNum() for a in built.GetAtoms()]
        pos = np.asarray(built.GetConformer().GetPositions(), dtype=np.float64)
    elif isinstance(geom, Chem.Mol):
        if geom.GetNumConformers() == 0:
            return None, "NO_CONFORMER"
        numbers = [a.GetAtomicNum() for a in geom.GetAtoms()]
        pos = np.asarray(geom.GetConformer().GetPositions(), dtype=np.float64)
    else:                                                  # (symbols, positions) 或 (numbers, positions)
        syms, pos = geom
        numbers = []
        for s in syms:
            numbers.append(_SYM_TO_Z.get(s, -1) if isinstance(s, str) else int(s))
        pos = np.asarray(pos, dtype=np.float64)

    if len(numbers) == 0 or pos.shape != (len(numbers), 3):
        return None, "BAD_GEOMETRY: 原子数与坐标维度不匹配"
    unsupported = sorted(set(int(z) for z in numbers) - SUPPORTED_Z)
    if unsupported:
        return None, f"UNSUPPORTED_ELEMENT: {unsupported}"
    if not np.isfinite(pos).all():
        return None, "BAD_GEOMETRY: 坐标含 NaN/inf"
    if len(pos) > 1:
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((d * d).sum(-1))
        np.fill_diagonal(dist, np.inf)
        min_d = float(dist.min())
        if min_d < MIN_PAIR_DISTANCE_A:
            return None, f"BAD_GEOMETRY: 最小原子间距 {min_d:.2f} Å"
    return (numbers, pos), None


def _run_vector_batch(
    handle: dict[str, Any],
    geoms: List[Tuple[List[int], np.ndarray]],
    include_atomic: bool = False,
) -> List[dict[str, Any]]:
    import torch
    from ase import Atoms
    from mace.data import AtomicData
    from mace.data.utils import config_from_atoms
    from mace.tools.torch_geometric.dataloader import DataLoader

    z_table = handle["z_table"]
    r_max = handle["r_max"]
    dev = handle["device"]
    dtype = handle.get("dtype", torch.float32)
    model = handle["model"]
    sign = handle["sign"]
    call_kw = handle["call_kwargs"]

    data_list = []
    counts = []
    for numbers, pos in geoms:
        at = Atoms(numbers=numbers, positions=pos)
        at.arrays["charges"] = np.zeros(len(at), dtype=np.float64)
        cfg = config_from_atoms(at)
        ad = AtomicData.from_config(cfg, z_table=z_table, cutoff=r_max)
        data_list.append(ad)
        counts.append(len(numbers))

    # Pack by ascending atom count respecting BOTH MAX_BATCH_SIZE and MAX_BATCH_ATOMS
    # so large biaryl/dimer SAMs never trigger WDDM VRAM->system RAM spill on 8 GB GPUs.
    order = sorted(range(len(data_list)), key=lambda idx: counts[idx])
    chunks: List[List[int]] = []
    cur: List[int] = []
    cur_atoms = 0
    for idx in order:
        na = counts[idx]
        if cur and (len(cur) >= MAX_BATCH_SIZE or cur_atoms + na > MAX_BATCH_ATOMS):
            chunks.append(cur)
            cur = []
            cur_atoms = 0
        cur.append(idx)
        cur_atoms += na
    if cur:
        chunks.append(cur)

    results: List[Optional[dict[str, Any]]] = [None] * len(data_list)
    for idxs in chunks:
        chunk = [data_list[idx] for idx in idxs]
        loader = DataLoader(dataset=chunk, batch_size=len(chunk), shuffle=False, drop_last=False)
        batch = next(iter(loader))
        bdict = {}
        for k, v in batch.to_dict().items():
            if isinstance(v, torch.Tensor):
                v = v.to(dev)
                if v.is_floating_point():
                    v = v.to(dtype)
            bdict[k] = v

        with torch.no_grad():
            out = model(bdict, **call_kw)

        dip_t = out.get("dipole")
        if dip_t is None:
            raise RuntimeError("模型输出缺少 dipole 键")
        vecs_D = (sign * dip_t * DEBYE_PER_EA).detach().cpu().numpy().reshape(-1, 3)

        charges_all = None
        atom_dip_all = None
        if include_atomic:
            if out.get("charges") is not None:
                charges_all = out["charges"].detach().cpu().numpy().reshape(-1)
            if out.get("atomic_dipoles") is not None:
                atom_dip_all = (sign * out["atomic_dipoles"] * DEBYE_PER_EA).detach().cpu().numpy().reshape(-1, 3)

        del batch, bdict, out, dip_t
        if dev == "cuda" and torch.cuda.is_available() and torch.cuda.memory_reserved() > 1600 * 1024 * 1024:
            torch.cuda.empty_cache()

        offset = 0
        for i, orig_idx in enumerate(idxs):
            n_at = counts[orig_idx]
            vx, vy, vz = [float(x) for x in vecs_D[i]]
            mag = float(np.linalg.norm(vecs_D[i]))
            item: dict[str, Any] = {
                "dipole_D": round(mag, 4),
                "vec_D": [round(vx, 4), round(vy, 4), round(vz, 4)],
                "model": handle["model_name"],
                "model_tag": model_tag(handle["model_path"]),
                "is_vector_model": True,
            }
            if include_atomic:
                item["charges"] = (
                    [float(q) for q in charges_all[offset : offset + n_at]]
                    if charges_all is not None and len(charges_all) >= offset + n_at
                    else None
                )
                item["atomic_dipoles_D"] = (
                    atom_dip_all[offset : offset + n_at].tolist()
                    if atom_dip_all is not None and len(atom_dip_all) >= offset + n_at
                    else None
                )
            offset += n_at
            results[orig_idx] = item
    return results  # type: ignore[return-value]


def _run_scalar_batch(
    handle: dict[str, Any],
    geoms: List[Tuple[List[int], np.ndarray]],
) -> List[dict[str, Any]]:
    from ase import Atoms

    calc = handle["calc"]
    out = []
    for numbers, pos in geoms:
        atoms = Atoms(numbers=numbers, positions=pos)
        atoms.calc = calc
        val = float(atoms.get_potential_energy())
        out.append({
            "dipole_D": round(val, 4),
            "vec_D": None,
            "model": handle["model_name"],
            "model_tag": model_tag(handle["model_path"]),
            "is_vector_model": False,
        })
    return out


def dipole_batch(
    items: Sequence[Any],
    *,
    include_atomic: bool = False,
    seed: int = 42,
    model_path: Optional[Path] = None,
) -> List[Tuple[Optional[dict[str, Any]], Optional[str]]]:
    """批量偶极预测（支持一次前向打包多个分子，显著降低推理开销）。

    items 元素可为：
      - `smiles` 或 `rdkit.Chem.Mol`（走 `geom=None`）
      - `(mol_or_smiles, geom)` 二元组
    """
    n = len(items)
    if n == 0:
        return []
    out: List[Tuple[Optional[dict[str, Any]], Optional[str]]] = [(None, None)] * n
    valid_idxs: List[int] = []
    valid_geoms: List[Tuple[List[int], np.ndarray]] = []
    for i, it in enumerate(items):
        if isinstance(it, tuple) and len(it) == 2:
            mol_or_smi, gm = it
        else:
            mol_or_smi, gm = it, None
        got, why = _as_geom(mol_or_smi, gm, seed)
        if got is None:
            out[i] = (None, why or "NO_CONFORMER")
            continue
        valid_idxs.append(i)
        valid_geoms.append(got)
    if not valid_geoms:
        return out

    try:
        with _LOCK:
            mp = Path(model_path) if model_path is not None else _current_model_path()
            dev = _device()
            try:
                handle = _load_handle(mp, dev)
                preds = (
                    _run_vector_batch(handle, valid_geoms, include_atomic=include_atomic)
                    if handle["kind"] == "vector"
                    else _run_scalar_batch(handle, valid_geoms)
                )
            except Exception as exc:
                msg = str(exc)
                if dev == "cuda" and (
                    "no kernel image" in msg.lower()
                    or "cuda" in msg.lower()
                    or "capability" in msg.lower()
                ):
                    handle = _load_handle(mp, "cpu")
                    preds = (
                        _run_vector_batch(handle, valid_geoms, include_atomic=include_atomic)
                        if handle["kind"] == "vector"
                        else _run_scalar_batch(handle, valid_geoms)
                    )
                else:
                    raise
    except RuntimeError as exc:
        msg = str(exc)
        code = "MODEL_UNAVAILABLE" if ("权重不在" in msg or "mace 包不可用" in msg) else "INFERENCE_FAILED"
        for i in valid_idxs:
            out[i] = (None, f"{code}: {msg[:140]}")
        return out
    except Exception as exc:                               # noqa: BLE001
        for i in valid_idxs:
            out[i] = (None, f"INFERENCE_FAILED: {str(exc)[:140]}")
        return out

    for i, res in zip(valid_idxs, preds):
        val = res.get("dipole_D")
        vec = res.get("vec_D")
        if val is None or not np.isfinite(val):
            out[i] = (None, "INFERENCE_FAILED: non-finite")
        elif vec is not None and not np.isfinite(vec).all():
            out[i] = (None, "INFERENCE_FAILED: non-finite vector")
        else:
            out[i] = (res, None)
    return out


def dipole_vector(
    mol_or_smiles,
    geom=None,
    seed: int = 42,
    include_atomic: bool = False,
) -> Tuple[Optional[dict[str, Any]], Optional[str]]:
    """-> ({dipole_D, vec_D, [charges, atomic_dipoles_D], model, model_tag, is_vector_model} | None, reason | None)。"""
    return dipole_batch([(mol_or_smiles, geom)], include_atomic=include_atomic, seed=seed)[0]


def dipole(mol_or_smiles, geom=None, seed: int = 42) -> Tuple[Optional[float], Optional[str]]:
    """-> (偶极模长 D | None, reason | None)。保持与历史标量接口 100% 兼容。"""
    res, why = dipole_vector(mol_or_smiles, geom=geom, seed=seed, include_atomic=False)
    if res is None:
        return None, why
    return round(float(res["dipole_D"]), 3), None


if __name__ == "__main__":
    import time

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    info = env_info()
    print(f"dipole — {info['model']} ({info['model_class']}, vec={info['is_vector']})  device={info['device']}  mace {info['mace']}")
    if len(sys.argv) > 1:
        res, why = dipole_vector(" ".join(sys.argv[1:]))
        print(res if res is not None else why)
        raise SystemExit(0)

    t0 = time.time()
    CASES = [
        ("4PACz 型", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"),
        ("苯", "c1ccccc1"),
        ("水", "O"),
        ("含 Si（不支持）", "[Si](C)(C)(C)C"),
    ]
    for name, smi in CASES:
        res, why = dipole_vector(smi)
        print(f"  {name:<14} {res if res is not None else why}")
    print(f"  ({time.time() - t0:.2f}s / {len(CASES)} 个)")
