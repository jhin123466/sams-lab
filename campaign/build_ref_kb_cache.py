"""build_ref_kb_cache.py — 为 269 只读文献参考库离线生成本系统统一物理口径缓存（ADR-0004）。

严格只读 `data/sams_db/05_kg/nodes_molecules.csv`，绝不改动原表或掺入生成种子池；
输出至独立只读缓存 `campaign/cache/ref_kb_self_scored.json`。

默认先极速补齐全部 269 分子的 `TM-HOMO 821`、`SA`、`logP`（约 5 秒），
再用 6 线程补齐 `GFN2-xTB` 几何 + 3D 偶极矢量 + `MACE-MDP s2` 偶极（断点续跑、每 20 条落盘）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent / "skills"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
for mod in ("tm-homo", "sa-score", "mol-logp", "dipole", "conformer3d"):
    p = str(SKILLS / mod)
    if p not in sys.path:
        sys.path.insert(0, p)

import ref_kb      # noqa: E402
import xtb_cache   # noqa: E402

try:
    import torch
    if torch.cuda.is_available():
        os.environ.setdefault("PEROV_MACE_DEVICE", "cuda")
except Exception:                                     # noqa: BLE001
    pass


def _save(out: Path, entries: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "TM-HOMO_821 + MACE-MDP_s2_821 + GFN2-xTB(seed=42) + Crippen_logP + RDKit_SA",
        "updated": time.strftime("%Y-%m-%d %H:%M"),
        "count": len(entries),
        "entries": entries,
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="仅算 TM-HOMO + SA + logP（不跑 xTB/MACE 偶极）")
    ap.add_argument("--workers", type=int, default=6, help="xTB 并行线程数，默认 6")
    ap.add_argument("--limit", type=int, default=0, help="调试用：仅处理前 N 个分子")
    a = ap.parse_args()

    from mol_logp import logp as calc_logp
    from sa_score import sa
    from tm_homo import homo

    db = ref_kb.load_db()
    if a.limit > 0:
        db = db[:a.limit]
    out = ref_kb.SELF_SCORED_CACHE
    entries = dict(ref_kb.load_self_scored(out))

    t0 = time.time()
    n_basic = 0
    for x in db:
        mol = Chem.MolFromSmiles(x["smiles"])
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol)
        rec = dict(entries.get(can) or {})
        changed = False
        if rec.get("HOMO_eV") in (None, ""):
            h, _ = homo(can)
            if h is not None:
                rec["HOMO_eV"] = round(float(h), 4)
                changed = True
        if rec.get("SA") in (None, ""):
            sv, _ = sa(can)
            if sv is not None:
                rec["SA"] = round(float(sv), 3)
                changed = True
        if rec.get("logP") in (None, ""):
            lp, _ = calc_logp(can)
            if lp is not None:
                rec["logP"] = round(float(lp), 3)
                changed = True
        if changed:
            entries[can] = rec
            n_basic += 1

    _save(out, entries)
    print(f"[1/2] 基础物理量完成: 覆盖 {len(entries)}/{len(db)}（新增 {n_basic}），耗时 {time.time() - t0:.1f}s")

    if a.fast:
        return 0

    import numpy as np
    from dipole import dipole

    todo = [
        can for can, rec in entries.items()
        if rec.get("dipole_xtb_D") in (None, "") or rec.get("axial_cos") in (None, "")
    ]
    print(f"[2/2] 补齐 GFN2-xTB + MACE-MDP 矢量偶极: 待算 {len(todo)} 个（{a.workers} 线程）...")
    t1 = time.time()
    done = 0
    for i in range(0, len(todo), 24):
        chunk = todo[i:i + 24]
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            results = list(ex.map(lambda s: (s, xtb_cache.geom_and_dipole(s, seed=42)), chunk))
        for can, (mol, dinfo, why) in results:
            if mol is None:
                entries[can]["dipole_error"] = why
                continue
            geom = ([at.GetSymbol() for at in mol.GetAtoms()],
                    np.asarray(mol.GetConformer().GetPositions()))
            d, dwhy = dipole(can, geom=geom)
            if d is not None:
                entries[can]["dipole_xtb_D"] = round(float(d), 4)
            else:
                entries[can]["dipole_error"] = dwhy
            if dinfo and dinfo.get("axial_cos") is not None:
                entries[can]["axial_cos"] = round(float(dinfo["axial_cos"]), 4)
            done += 1
        _save(out, entries)
        print(f"  进度 {min(i + 24, len(todo))}/{len(todo)}（累计成功 {done}，耗时 {time.time() - t1:.1f}s）", flush=True)

    print(f"完成 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
