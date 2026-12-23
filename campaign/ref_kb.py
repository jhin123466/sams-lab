"""ref_kb.py — 269 分子文献知识图谱的只读参考层（绝不掺入生成/种子池）。

数据来源：`data/sams_db/05_kg/nodes_molecules.csv`（269 个 InChIKey 去重 SAM 分子）。
两个用途：
  1. 计算本机 `local` 模式的 `sim_max`（Morgan Tanimoto 最大相似度），激活 `f_novelty`；
  2. 为 ③ 筛选与 ⑤ 反思提供按母核检索的文献对照（器件数 / PCE 统计）。

⚠️ 口径硬提示：
  文献库中若涉及 HOMO / LUMO，因来自 359 篇不同论文（泛函/基组/溶剂/UPS 实验口径各异），
  **仅供参考**，严禁与本流程 B3LYP/def2-SVP 或 FT_821 模型数值直接对比或混用。
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
REF_CSV = HERE.parent / "data" / "sams_db" / "05_kg" / "nodes_molecules.csv"
SELF_SCORED_CACHE = HERE / "data" / "ref_kb_self_scored.json" if (HERE / "data" / "ref_kb_self_scored.json").is_file() else HERE / "cache" / "ref_kb_self_scored.json"

CALIBRATION_DISCLAIMER = (
    "【口径纪律】已有母核与文献/基准库分子优先使用统一 B3LYP/def2-SVP 真 DFT 指标（彻底隐藏原始杂口径文献 HOMO/LUMO）；"
    "仅对新生成或暂未补齐真 DFT 的分子采用代理模型预测（tm-homo + MACE-MDP 矢量偶极模长），并在每张分子卡片上明确标注口径。"
)

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_DB_CACHE: Optional[list[dict]] = None
_SCORED_CACHE: Optional[dict] = None


def _fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _FP_GEN.GetFingerprint(mol)


def _float_or_none(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_db(csv_path: Path = REF_CSV) -> list[dict]:
    """只读加载 269 分子参考库并缓存 Morgan 指纹。"""
    global _DB_CACHE
    if _DB_CACHE is not None and csv_path == REF_CSV:
        return _DB_CACHE
    if not csv_path.is_file():
        return []
    out = []
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            smi = (r.get("smiles") or "").strip()
            fp = _fp(smi) if smi else None
            if fp is None:
                continue
            pce_b = _float_or_none(r.get("pce_best"))
            arch = (r.get("architecture") or "").strip() or (
                "tandem_or_above_sq" if (pce_b is not None and pce_b > 33.7) else "single_junction"
            )
            out.append({
                "name": (r.get("name") or "").strip() or r.get("mol_id", ""),
                "smiles": smi,
                "backbone": (r.get("backbone") or "").strip().lower(),
                "anchor": (r.get("anchor") or "").strip(),
                "n_devices": int(float(r.get("n_devices") or 0)),
                "pce_best": pce_b,
                "pce_median": _float_or_none(r.get("pce_median")),
                "architecture": arch,
                "above_sq_limit": bool(pce_b is not None and pce_b > 33.7),
                "fp": fp,
            })
    if csv_path == REF_CSV:
        _DB_CACHE = out
    return out


def load_self_scored(cache_path: Path = SELF_SCORED_CACHE) -> dict:
    """加载 269 分子只读自算缓存（canonical SMILES -> {HOMO_eV, dipole_xtb_D, axial_cos, SA, logP}）。"""
    global _SCORED_CACHE
    import json

    if _SCORED_CACHE is not None and cache_path == SELF_SCORED_CACHE:
        return _SCORED_CACHE
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else {}
        if not isinstance(entries, dict):
            entries = {}
    except Exception:                                 # noqa: BLE001
        entries = {}
    if cache_path == SELF_SCORED_CACHE:
        _SCORED_CACHE = entries
    return entries


def merged_db(csv_path: Path = REF_CSV, cache_path: Path = SELF_SCORED_CACHE) -> list[dict]:
    """返回合并了统一 B3LYP/def2-SVP 真 DFT（优先）与自算缓存（未补 DFT 时回退）的 269 文献只读记录。"""
    import dft_truth as DT

    db = load_db(csv_path)
    sc = load_self_scored(cache_path)
    out = []
    for x in db:
        mol = Chem.MolFromSmiles(x["smiles"])
        can = Chem.MolToSmiles(mol) if mol else x["smiles"]
        rec = dict(x)
        hit = sc.get(can) or sc.get(x["smiles"])
        if hit:
            for k in ("HOMO_eV", "dipole_xtb_D", "axial_cos", "SA", "logP"):
                if hit.get(k) not in (None, ""):
                    rec[k] = hit[k]
        dft = DT.lookup(x["smiles"])
        if dft is not None:
            rec["HOMO_eV"] = dft["HOMO_eV"]
            if dft.get("LUMO_eV") is not None:
                lumo_v = round(float(dft["LUMO_eV"]), 4)
                rec["LUMO_eV"] = lumo_v
                rec["gap_eV"] = round(lumo_v - float(dft["HOMO_eV"]), 4)
            if dft.get("dipole_D") is not None:
                rec["dipole_xtb_D"] = dft["dipole_D"]
                rec["dipole_D"] = dft["dipole_D"]
            rec["metric_source"] = "dft_B3LYP_def2SVP"
            rec["dft_source"] = dft["dft_source"]
        else:
            rec["metric_source"] = "surrogate_pred"
            rec["dft_source"] = ""
        out.append(rec)
    return out


def nearest(smiles: str, csv_path: Path = REF_CSV) -> dict:
    """计算与 269 文献库的最大 Morgan Tanimoto 相似度及最相似分子信息。"""
    db = load_db(csv_path)
    fp = _fp(smiles)
    if not db or fp is None:
        return {"sim_max": None, "nearest_known": ""}
    sims = DataStructs.BulkTanimotoSimilarity(fp, [e["fp"] for e in db])
    best_i = max(range(len(sims)), key=lambda i: sims[i])
    best = db[best_i]
    sim = round(float(sims[best_i]), 4)
    return {
        "sim_max": sim,
        "nearest_known": f"{best['name']} ({sim:.2f})",
        "nearest_smiles": best["smiles"],
        "nearest_pce_median": best["pce_median"],
    }


def knowledge_for_cores(cores: list[str] | None = None, top_k: int = 3,
                        csv_path: Path = REF_CSV) -> str:
    """按母核生成供 ③/⑤ 使用的只读参考片段，带强制口径免责声明。"""
    db = load_db(csv_path)
    if not db:
        return ""
    wanted = [c.lower() for c in (cores or []) if c]
    lines = [CALIBRATION_DISCLAIMER]
    if not wanted:
        top = sorted(db, key=lambda x: -x["n_devices"])[:top_k]
        lines.append("高频文献 SAM 参考：" + "；".join(
            f"{x['name']}({x['backbone'] or 'other'}, {x['n_devices']}器件, PCE中位{x['pce_median']}%)"
            for x in top))
        return "\n".join(lines)

    for c in dict.fromkeys(wanted):
        hits = [x for x in db if x["backbone"] == c or c in x["backbone"]]
        if not hits:
            continue
        hits.sort(key=lambda x: -x["n_devices"])
        desc = "；".join(
            f"{x['name']}({x['anchor']}, {x['n_devices']}器件, PCE中位{x['pce_median']}%)"
            for x in hits[:top_k]
        )
        lines.append(f"- {c} 文献参考（共 {len(hits)} 个）：{desc}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    db = load_db()
    print(f"加载参考库: {len(db)} 个分子")
    for s in ("Cc1ccc2c(c1)c1cc(C)ccc1n2CCCCP(=O)(O)O",
              "O=P(O)(O)CCCCn1c2ccc(-c3ccc(Cl)cc3)cc2c2cc(-c3ccc(Cl)cc3)ccc21"):
        print(" ", s[:44], "->", nearest(s))
    print("\n" + knowledge_for_cores(["carbazole", "phenothiazine", "phenoxazine"]))
