"""dft_truth.py — 统一真 DFT (B3LYP/def2-SVP) 真值查表层。

核心口径边界：
  - 所有已有 DFT 实算数据（821 DFT 库 + 19 个裸核基准 + 269 文献库真 DFT 缓存
    + 20 历史回收 Gaussian 16 真 DFT + 本机 PySCF 验真回流）按 Canonical SMILES 统一索引；
  - 任何路线（快速设计 / 步进设计 / 完整探索 / 自定义验算）只要命中真 DFT 库，
    一律直接使用真 DFT 的 HOMO、LUMO（含 Gap）与偶极矩，打标 `metric_source = "dft_B3LYP_def2SVP"`
    且关闭代理模型 OOD 警报；
  - 只有未命中真 DFT 库的新生成/未算分子，才采用代理模型预测并显式打标
    `metric_source = "surrogate_pred"`。
"""
from __future__ import annotations

import csv
import json
import math
import os
import threading
import uuid
from pathlib import Path
from typing import Optional

from rdkit import Chem

HERE = Path(__file__).resolve().parent
DFT_821_CSV = HERE / "data" / "tm_pass_821.csv"
CORE_DFT_JSON = HERE / "data" / "core_dft_benchmarks.json"
REF_269_DFT_JSON = HERE / "data" / "ref_kb_dft_269.json"
G16_RECOVERED_DFT_JSON = HERE / "data" / "g16_recovered_dft.json"
LOCAL_PYSCF_DFT_JSON = HERE / "data" / "pyscf_local_dft.json"
_WRITE_LOCK = threading.RLock()

_CACHE_KEY: tuple[float, float, float, float, float] | None = None
_EXACT_MAP: dict[str, dict] = {}
_NOSTEREO_MAP: dict[str, dict] = {}


def _canon(smiles: str, isomeric: bool = True) -> str:
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def _finite(val) -> Optional[float]:
    if val in (None, ""):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.is_file() else -1.0


def _register(exact: dict, nostereo: dict, smi: str, entry: dict) -> None:
    c1 = _canon(smi, isomeric=True)
    if not c1:
        return
    prev = exact.get(c1)
    if entry.get("LUMO_eV") is None and prev is not None and prev.get("LUMO_eV") is not None:
        entry = {**entry, "LUMO_eV": prev["LUMO_eV"]}
    exact[c1] = entry
    c0 = _canon(smi, isomeric=False)
    if c0:
        nostereo[c0] = entry


def _ensure_loaded() -> None:
    global _CACHE_KEY, _EXACT_MAP, _NOSTEREO_MAP
    key = (
        _mtime(DFT_821_CSV),
        _mtime(CORE_DFT_JSON),
        _mtime(REF_269_DFT_JSON),
        _mtime(G16_RECOVERED_DFT_JSON),
        _mtime(LOCAL_PYSCF_DFT_JSON),
    )
    if _CACHE_KEY == key:
        return
    with _WRITE_LOCK:
        key = (
            _mtime(DFT_821_CSV),
            _mtime(CORE_DFT_JSON),
            _mtime(REF_269_DFT_JSON),
            _mtime(G16_RECOVERED_DFT_JSON),
            _mtime(LOCAL_PYSCF_DFT_JSON),
        )
        if _CACHE_KEY == key:
            return
        _reload_unlocked(key)


def _reload_unlocked(key: tuple[float, float, float, float, float]) -> None:
    global _CACHE_KEY, _EXACT_MAP, _NOSTEREO_MAP

    exact: dict[str, dict] = {}
    nostereo: dict[str, dict] = {}

    # 1. 821 统一 B3LYP/def2-SVP DFT 库
    if DFT_821_CSV.is_file():
        with DFT_821_CSV.open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                smi = (r.get("smiles") or "").strip()
                homo = _finite(r.get("dft_homo_eV"))
                dip = _finite(r.get("dft_dipole_D"))
                if not smi or homo is None:
                    continue
                _register(exact, nostereo, smi, {
                    "HOMO_eV": round(homo, 4),
                    "dipole_D": round(dip, 4) if dip is not None else None,
                    "LUMO_eV": _finite(r.get("dft_lumo_eV")),
                    "dft_source": "821_dft_B3LYP_def2SVP",
                })

    # 2. 19 个裸核 B3LYP/def2-SVP 基准
    if CORE_DFT_JSON.is_file():
        try:
            data = json.loads(CORE_DFT_JSON.read_text(encoding="utf-8"))
            for c in data.get("cores") or []:
                smi = (c.get("smiles") or "").strip()
                homo = _finite(c.get("dft_homo_eV"))
                dip = _finite(c.get("dft_dipole_D"))
                if not smi or homo is None:
                    continue
                _register(exact, nostereo, smi, {
                    "HOMO_eV": round(homo, 4),
                    "dipole_D": round(dip, 4) if dip is not None else None,
                    "LUMO_eV": _finite(c.get("dft_lumo_eV")),
                    "dft_source": "core_dft_B3LYP_def2SVP",
                })
        except Exception:                             # noqa: BLE001
            pass

    # 3. 269 文献库 B3LYP/def2-SVP 真 DFT 缓存（含离线补算结果，热加载）
    if REF_269_DFT_JSON.is_file():
        try:
            data = json.loads(REF_269_DFT_JSON.read_text(encoding="utf-8"))
            entries = data.get("entries") if isinstance(data, dict) else {}
            if isinstance(entries, dict):
                for smi, rec in entries.items():
                    if not isinstance(rec, dict) or rec.get("error"):
                        continue
                    homo = _finite(rec.get("dft_homo_eV") if rec.get("dft_homo_eV") is not None else rec.get("HOMO_eV"))
                    dip = _finite(rec.get("dft_dipole_D") if rec.get("dft_dipole_D") is not None else rec.get("dipole_D"))
                    if homo is None:
                        continue
                    _register(exact, nostereo, rec.get("smiles") or smi, {
                        "HOMO_eV": round(homo, 4),
                        "dipole_D": round(dip, 4) if dip is not None else None,
                        "LUMO_eV": _finite(rec.get("dft_lumo_eV") if rec.get("dft_lumo_eV") is not None else rec.get("LUMO_eV")),
                        "dft_source": "269_dft_B3LYP_def2SVP",
                    })
        except Exception:                             # noqa: BLE001
            pass

    # 4. 历史归档回收的 Gaussian 16 B3LYP/def2-SVP @ GFN2-xTB 真 DFT 记录（热加载）
    if G16_RECOVERED_DFT_JSON.is_file():
        try:
            data = json.loads(G16_RECOVERED_DFT_JSON.read_text(encoding="utf-8"))
            entries = data.get("entries") if isinstance(data, dict) else {}
            if isinstance(entries, dict):
                for smi, rec in entries.items():
                    if not isinstance(rec, dict) or rec.get("error"):
                        continue
                    homo = _finite(rec.get("dft_homo_eV") if rec.get("dft_homo_eV") is not None else rec.get("HOMO_eV"))
                    dip = _finite(rec.get("dft_dipole_D") if rec.get("dft_dipole_D") is not None else rec.get("dipole_D"))
                    if homo is None:
                        continue
                    _register(exact, nostereo, rec.get("smiles") or smi, {
                        "HOMO_eV": round(homo, 4),
                        "dipole_D": round(dip, 4) if dip is not None else None,
                        "LUMO_eV": _finite(rec.get("dft_lumo_eV") if rec.get("dft_lumo_eV") is not None else rec.get("LUMO_eV")),
                        "dft_source": "g16_recovered_B3LYP_def2SVP",
                    })
        except Exception:                             # noqa: BLE001
            pass

    # 5. 本机 PySCF 快速 DFT 验真回流缓存（热加载）
    if LOCAL_PYSCF_DFT_JSON.is_file():
        try:
            data = json.loads(LOCAL_PYSCF_DFT_JSON.read_text(encoding="utf-8"))
            entries = data.get("entries") if isinstance(data, dict) else {}
            if isinstance(entries, dict):
                for smi, rec in entries.items():
                    if not isinstance(rec, dict) or rec.get("error"):
                        continue
                    homo = _finite(rec.get("dft_homo_eV") if rec.get("dft_homo_eV") is not None else rec.get("HOMO_eV"))
                    dip = _finite(rec.get("dft_dipole_D") if rec.get("dft_dipole_D") is not None else rec.get("dipole_D"))
                    if homo is None:
                        continue
                    _register(exact, nostereo, rec.get("smiles") or smi, {
                        "HOMO_eV": round(homo, 4),
                        "dipole_D": round(dip, 4) if dip is not None else None,
                        "LUMO_eV": _finite(rec.get("dft_lumo_eV") if rec.get("dft_lumo_eV") is not None else rec.get("LUMO_eV")),
                        "dft_source": "pyscf_local_B3LYP_def2SVP",
                    })
        except Exception:                             # noqa: BLE001
            pass

    _EXACT_MAP = exact
    _NOSTEREO_MAP = nostereo
    _CACHE_KEY = key


def record_local_dft(
    smiles: str,
    *,
    homo_eV: float,
    dipole_D: Optional[float],
    lumo_eV: Optional[float] = None,
    gap_eV: Optional[float] = None,
    method: str = "RI-B3LYP/def2-SVP (fast)",
) -> None:
    """将本机 PySCF def2-SVP 验真结果持久化到 pyscf_local_dft.json 并立即热刷新真值表。"""
    global _CACHE_KEY
    import time

    can = _canon(smiles, isomeric=True)
    if not can:
        return
    with _WRITE_LOCK:
        entries: dict = {}
        if LOCAL_PYSCF_DFT_JSON.is_file():
            try:
                old = json.loads(LOCAL_PYSCF_DFT_JSON.read_text(encoding="utf-8"))
                if isinstance(old.get("entries"), dict):
                    entries.update(old["entries"])
            except Exception:                             # noqa: BLE001
                pass
        entries[can] = {
            "smiles": smiles.strip(),
            "method": method,
            "dft_homo_eV": round(float(homo_eV), 4),
            "dft_lumo_eV": round(float(lumo_eV), 4) if lumo_eV is not None else None,
            "dft_gap_eV": round(float(gap_eV), 4) if gap_eV is not None else None,
            "dft_dipole_D": round(float(dipole_D), 3) if dipole_D is not None else None,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        payload = {
            "basis": "B3LYP/def2-SVP",
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(entries),
            "entries": entries,
        }
        LOCAL_PYSCF_DFT_JSON.parent.mkdir(parents=True, exist_ok=True)
        tmp = LOCAL_PYSCF_DFT_JSON.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, LOCAL_PYSCF_DFT_JSON)
        _CACHE_KEY = None
        _ensure_loaded()


def lookup(smiles: str) -> Optional[dict]:
    """按 Canonical SMILES 查询 B3LYP/def2-SVP 真 DFT 指标，未命中返回 None。"""
    _ensure_loaded()
    c1 = _canon(smiles, isomeric=True)
    if not c1:
        return None
    hit = _EXACT_MAP.get(c1)
    if hit is not None:
        return dict(hit)
    c0 = _canon(smiles, isomeric=False)
    hit = _NOSTEREO_MAP.get(c0)
    return dict(hit) if hit is not None else None


def apply_to_row(row: dict) -> bool:
    """若该行分子命中真 DFT 库，覆写 HOMO/偶极并打标真 DFT；否则标记为代理模型预测。"""
    smi = (row.get("smiles") or "").strip()
    hit = lookup(smi) if smi else None
    if hit is not None:
        row["HOMO_eV"] = hit["HOMO_eV"]
        row["HOMO_raw_eV"] = hit["HOMO_eV"]
        if hit.get("LUMO_eV") is not None:
            lumo_v = round(float(hit["LUMO_eV"]), 4)
            row["LUMO_eV"] = lumo_v
            row["dft_lumo_eV"] = lumo_v
            row["gap_eV"] = round(lumo_v - float(hit["HOMO_eV"]), 4)
        if hit.get("dipole_D") is not None:
            row["dipole_xtb_D"] = hit["dipole_D"]
            row["dipole_D"] = hit["dipole_D"]
        row["metric_source"] = "dft_B3LYP_def2SVP"
        row["dft_source"] = hit["dft_source"]
        row["homo_ood"] = False
        row["homo_ood_reason"] = ""
        return True
    row.setdefault("metric_source", "surrogate_pred")
    row.setdefault("dft_source", "")
    return False


def stats() -> dict:
    """返回当前真 DFT 真值表覆盖统计。"""
    _ensure_loaded()
    by_src: dict[str, int] = {}
    for v in _EXACT_MAP.values():
        s = v.get("dft_source") or "unknown"
        by_src[s] = by_src.get(s, 0) + 1
    return {"total_unique": len(_EXACT_MAP), "by_source": by_src}
