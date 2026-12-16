"""homo_cal.py — 分族 HOMO 偏移校准表 + 外域族（OOD）识别。

依据 `WORKLOG_dft_expansion.md`：
1. 旧 188 头在 634 条新空间上 MAE 0.268 eV，误差主要是系统性的；
   按 (site, sub_family) 做留一校准可把 MAE 降到 0.100 eV（-62%）。
2. 新 821 头（tm_homo_ft_head_821.pt）已在 821 条上重新微调（val MAE 0.094, bias +0.008），
   **不要**把旧 188 头的偏移直接叠到 821 头上；但外域族标记（如 SO2Me）仍共用。
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "data" / "dft_ledger.csv"
DFT_821_CSV = HERE / "data" / "tm_pass_821.csv"
CAL_PATH = HERE / "data" / "homo_family_cal.json"

KNOWN_OOD_FAMILIES = {"SO2Me", "CF3", "CN", "N"}


def families_of(subs: str | list | None) -> list[str]:
    """提取全部取代基族（去重保序），确保非对称双取代如 Me,SO2Me 不会漏检第二个 OOD 基团。"""
    if isinstance(subs, list):
        raw_items = [str(x) for x in subs if str(x).strip()]
    else:
        raw_items = [x.strip() for x in (subs or "").split(",") if x.strip()]
    out: list[str] = []
    for item in raw_items:
        fam = item.split("(")[0].strip()
        if fam and fam != "-" and fam not in out:
            out.append(fam)
    return out or ["?"]


def family_of(subs: str | list | None) -> str:
    """从 subs 字符串或列表提取主取代基族（与 dft_ledger_report 口径一致）。"""
    return families_of(subs)[0]


def _rows_from_sources(ledger_path: Path, csv_821: Path = DFT_821_CSV) -> list[tuple[str, str, float]]:
    """收集 (site, fam, delta_eV = dft - pred)；优先用 dft_ledger，缺台账时无缝从 tm_pass_821.csv 构建。"""
    out: list[tuple[str, str, float]] = []
    seen_smis: set[str] = set()
    if ledger_path.is_file():
        for r in csv.DictReader(ledger_path.open(newline="", encoding="utf-8-sig")):
            try:
                d = float(r.get("delta_eV", ""))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(d):
                continue
            smi = (r.get("smiles") or "").strip()
            if smi:
                seen_smis.add(smi)
            site = (r.get("site") or "?").strip() or "?"
            fam = family_of(r.get("subs"))
            out.append((site, fam, d))

    if csv_821.is_file() and len(out) < 50:
        for r in csv.DictReader(csv_821.open(newline="", encoding="utf-8-sig")):
            smi = (r.get("smiles") or "").strip()
            if smi and smi in seen_smis:
                continue
            try:
                tm_v = float(r.get("tm_homo_eV", ""))
                dft_v = float(r.get("dft_homo_eV", ""))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(tm_v) and math.isfinite(dft_v)):
                continue
            site = (r.get("site") or "").strip()
            subs = (r.get("subs") or "").strip()
            if not site and not subs:
                continue
            out.append((site or "?", family_of(subs), dft_v - tm_v))
    return out


def build_table(ledger_path: Path = LEDGER, min_n: int = 3,
                ood_abs_thresh: float = 0.40) -> dict:
    """从 DFT 台账（或内置 821 基准库）构建 (site/family) 校准偏移表与 OOD 列表。"""
    triples = _rows_from_sources(ledger_path)
    if not triples:
        return {"n": 0, "global_offset": 0.0, "cells": {},
                "ood_families": sorted(KNOWN_OOD_FAMILIES), "ood_cells": []}

    fam_deltas: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []

    for site, fam, d in triples:
        key = f"{site}/{fam}"
        fam_deltas[key].append(d)
        all_deltas.append(d)

    global_off = round(st.mean(all_deltas), 4) if all_deltas else 0.0
    cells = {}
    ood_cells = []
    ood_fams = set(KNOWN_OOD_FAMILIES)

    for key, ds in sorted(fam_deltas.items()):
        n = len(ds)
        bias = st.mean(ds)
        mae = st.mean(abs(x) for x in ds)
        use_off = bias if n >= min_n else global_off
        is_ood = abs(bias) >= ood_abs_thresh or mae >= ood_abs_thresh or key.rsplit("/", 1)[-1] in KNOWN_OOD_FAMILIES
        cells[key] = {
            "n": n,
            "offset_eV": round(use_off, 4),
            "raw_bias_eV": round(bias, 4),
            "mae_eV": round(mae, 4),
            "ood": is_ood,
        }
        if is_ood:
            ood_cells.append(key)
            ood_fams.add(key.rsplit("/", 1)[-1])

    return {
        "n": len(all_deltas),
        "min_n": min_n,
        "ood_abs_thresh": ood_abs_thresh,
        "global_offset": global_off,
        "cells": cells,
        "ood_families": sorted(ood_fams),
        "ood_cells": ood_cells,
    }


def save_table(out_path: Path = CAL_PATH, ledger_path: Path = LEDGER) -> dict:
    import os
    import uuid
    tab = build_table(ledger_path=ledger_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(tab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return tab


def load_table(path: Path = CAL_PATH) -> dict:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("n", 0) > 0:
                return data
        except json.JSONDecodeError:
            pass
    if LEDGER.is_file() or DFT_821_CSV.is_file():
        return save_table(out_path=path, ledger_path=LEDGER)
    return {"n": 0, "global_offset": 0.0, "cells": {},
            "ood_families": sorted(KNOWN_OOD_FAMILIES), "ood_cells": []}


def lookup(site: str | None, subs: str | list | None, table: dict | None = None,
           mode: str = "off") -> dict:
    """查询单分子的校准偏移与外域标记。

    mode:
      off    不做数值校准（如已用 821 新头），仅返回 OOD 标记
      family 优先命中 (site/family) 偏移，未命中回落 global_offset
      global 统一加 global_offset
    """
    tab = table if table is not None else load_table()
    fams = families_of(subs)
    fam = fams[0]
    key = f"{site or '?'}/{fam}"
    cells = tab.get("cells") or {}
    cell = cells.get(key)

    ood_set = set(tab.get("ood_families") or KNOWN_OOD_FAMILIES)
    ood_hits: list[str] = []
    for fm in fams:
        ck = f"{site or '?'}/{fm}"
        c_obj = cells.get(ck)
        if fm in ood_set or (c_obj and c_obj.get("ood")):
            ood_hits.append(ck)
    ood = bool(ood_hits)
    reason = f"OOD:{','.join(ood_hits)}" if ood else ""

    if mode == "family":
        off = float(cell["offset_eV"]) if cell else float(tab.get("global_offset", 0.0))
    elif mode == "global":
        off = float(tab.get("global_offset", 0.0))
    else:
        off = 0.0

    return {"cell": key, "offset_eV": off, "ood": ood, "ood_reason": reason}


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tab = save_table()
    print(f"校准表: n={tab['n']}  global_offset={tab['global_offset']:+.4f} eV  "
          f"cells={len(tab['cells'])}  ood_cells={len(tab['ood_cells'])}")
    print("OOD 族:", tab["ood_families"])
