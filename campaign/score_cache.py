"""score_cache.py — 分子级物理量缓存（按 backend + model_version + smiles）。

只缓存纯物理量（HOMO_eV / dipole_raw_D / dipole_xtb_D / SA / MW / f_sym / sim_max），
**不缓存 fitness**：改 goal.json 阈值时物理量仍可直接复用，无需重跑模型。
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "score_cache.json"
_LOCK = threading.Lock()

PHYS_COLS = (
    "HOMO_eV", "dipole_raw_D", "dipole_xtb_D", "dipole_vec_D", "axial_cos",
    "logP", "SA", "MW", "f_sym", "sim_max", "nearest_known",
)


def _canon_smi(smiles: str) -> str:
    s = (smiles or "").strip()
    if not s:
        return ""
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m, canonical=True) if m is not None else s
    except Exception:                                 # noqa: BLE001
        return s


def _key(backend: str, model_version: str, smiles: str) -> str:
    return f"{backend}|{model_version}|{_canon_smi(smiles)}"


def load(path: Path = CACHE) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save(data: dict, path: Path = CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    os.replace(tmp, path)


def get_many(smiles_list: list[str], backend: str, model_version: str,
             path: Path = CACHE) -> tuple[dict[str, dict], list[str]]:
    """返回 (hits_by_smiles, misses_list)。"""
    db = load(path)
    hits, misses = {}, []
    for s in smiles_list:
        rec = db.get(_key(backend, model_version, s)) or db.get(f"{backend}|{model_version}|{s}")
        if isinstance(rec, dict) and rec.get("HOMO_eV") not in (None, ""):
            row = {"smiles": s, "error": "", "backend": backend, "cached": True}
            for c in PHYS_COLS:
                row[c] = rec.get(c, "")
            hits[s] = row
        else:
            misses.append(s)
    return hits, misses


def put_many(rows: list[dict], backend: str, model_version: str,
             path: Path = CACHE) -> int:
    """只缓存无 error 且拿到了 HOMO_eV 的行。"""
    with _LOCK:
        db = load(path)
        added = 0
        for r in rows:
            if r.get("error") or r.get("HOMO_eV") in (None, ""):
                continue
            s = r.get("smiles")
            if not s:
                continue
            db[_key(backend, model_version, s)] = {c: r.get(c, "") for c in PHYS_COLS}
            added += 1
        if added:
            save(db, path)
        return added
