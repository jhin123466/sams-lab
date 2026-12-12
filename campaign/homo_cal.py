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
CAL_PATH = HERE / "data" / "homo_family_cal.json"

KNOWN_OOD_FAMILIES = {"SO2Me"}


def family_of(subs: str | list | None) -> str:
    """从 subs 字符串或列表提取主取代基族（与 dft_ledger_report 口径一致）。"""
    if isinstance(subs, list):
        first = str(subs[0]) if subs else "?"
    else:
        first = (subs or "?").split(",")[0].strip()
    return first.split("(")[0].strip() or "?"


def build_table(ledger_path: Path = LEDGER, min_n: int = 3,
                ood_abs_thresh: float = 0.40) -> dict:
    """从 DFT 台账构建 (site/family) 校准偏移表与 OOD 列表。"""
    if not ledger_path.is_file():
        return {"n": 0, "global_offset": 0.0, "cells": {},
                "ood_families": sorted(KNOWN_OOD_FAMILIES), "ood_cells": []}

    rows = list(csv.DictReader(ledger_path.open(newline="", encoding="utf-8-sig")))
    fam_deltas: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []

    for r in rows:
        try:
            d = float(r.get("delta_eV", ""))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(d):
            continue
        site = (r.get("site") or "?").strip() or "?"
        fam = family_of(r.get("subs"))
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
    tab = build_table(ledger_path=ledger_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return tab


def load_table(path: Path = CAL_PATH) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    if LEDGER.is_file():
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
    fam = family_of(subs)
    key = f"{site or '?'}/{fam}"
    cell = (tab.get("cells") or {}).get(key)

    ood = fam in set(tab.get("ood_families") or KNOWN_OOD_FAMILIES)
    if cell and cell.get("ood"):
        ood = True
    reason = f"OOD:{key}" if ood else ""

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
