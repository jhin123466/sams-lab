#!/usr/bin/env python3
"""structural.py — 把化学先验做成**声明式因子**，写进 goal.json 的 `structural` 段。

为什么单独一层：物理量（HOMO/偶极/SA）说不清「裸卤素是不是在偷懒」「2/7 位是不是偏了」。
这两件事是**结构**信息，得从 split_core + fragments 拿。

    annotate(smiles) -> dict          结构画像（位点 / 取代基名 / 体积）
    factors(ann, terms) -> dict       三个因子 f_site / f_sub / f_bulk

LLM 能改的是 goal.json 里那几个数字，不是这里的代码——和 11 条化学 filter 同一个道理。
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HALOGENS = {"F", "Cl", "Br", "I"}

DEFAULTS = {
    "site_factor": {"3/6": 1.0, "2/7": 0.92, "default": 1.0},
    "bare_halogen_factor": 0.7,     # 直接连在核上的裸卤素：历史单目标陷阱
    "thioether_factor": 0.85,       # 硫醚易氧化
    "iodo_factor": 0.80,            # C-I 光不稳定
    "bulk_heavy": 30,               # 取代基总重原子超过这个数开始扣
    "bulk_factor": 0.7,             # 超到 2 倍时的下限
    "pi_factor": {"aromatic": 1.05, "hydrocarbon": 0.85, "hetero": 1.0},
    "conf_base": 0.9,               # f_conf = conf_base + conf_span * confidence
    "conf_span": 0.2,
}

AROMATIC_PREFIX = ("Ph", "Th", "Fu", "Py", "Cz", "Ar", "N(Tol", "Ring")
HYDROCARBON = {"Me", "tBu", "Et", "F", "Cl", "Br", "I"}


def _use(mod: str) -> None:
    p = str(HERE.parent / "skills" / mod)
    if p not in sys.path:
        sys.path.insert(0, p)


def annotate(smiles: str) -> dict:
    """结构画像。拆不开就返回空画像（各因子 = 1.0，不静默惩罚）。"""
    _use("split-core")
    from split_core import split
    import fragments as F

    parts, why = split(smiles)
    if parts is None:
        return {"ok": False, "why": why, "site": None, "subs": [],
                "n_heavy_subs": 0, "bare_halogen": False,
                "thioether": False, "iodo": False}

    names = []
    raw = parts.get("ring_subs") or []
    if isinstance(raw, dict):           # 单位点时 split_core 直接给 dict，不是 list
        raw = [raw]
    for block in raw:
        if isinstance(block, dict):
            for markers in block.values():
                mk = markers if isinstance(markers, list) else [markers]
                names += [F.name_of(m) or "?" for m in mk]
        else:
            names.append(F.name_of(block) or "?")

    table = {e["name"]: e for e in F.load().values()}
    heavy = sum(table[n]["n_heavy"] for n in names if n in table)
    sites = parts.get("sites") or []
    return {"ok": True, "why": None,
            "site": sites[0] if sites else None,
            "subs": names, "n_heavy_subs": heavy,
            "bare_halogen": any(n in HALOGENS for n in names),
            "thioether": any(n.startswith("SMe") for n in names),
            "iodo": "I" in names}


def kind_of(name: str) -> str:
    """取代基归类：芳香 / 纯烃与卤素 / 带杂原子。"""
    if name.startswith(AROMATIC_PREFIX):
        return "aromatic"
    if name in HYDROCARBON:
        return "hydrocarbon"
    return "hetero"


def factors(ann: dict, terms: dict | None = None) -> dict:
    """结构画像 -> 因子。terms 缺省就用 DEFAULTS（便于单独跑）。"""
    t = dict(DEFAULTS)
    t.update(terms or {})

    site = ann.get("site")
    sf = t["site_factor"]
    f_site = float(sf.get(site, sf.get("default", 1.0))) if site else 1.0

    f_sub = 1.0
    if ann.get("bare_halogen"):
        f_sub *= float(t["bare_halogen_factor"])
    if ann.get("thioether"):
        f_sub *= float(t["thioether_factor"])
    if ann.get("iodo"):
        f_sub *= float(t["iodo_factor"])

    h, cap = ann.get("n_heavy_subs", 0), float(t["bulk_heavy"])
    floor = float(t["bulk_factor"])
    if h <= cap:
        f_bulk = 1.0
    elif h >= 2 * cap:
        f_bulk = floor
    else:                                   # 线性插值，不制造台阶
        f_bulk = 1.0 - (1.0 - floor) * (h - cap) / cap

    # 功能正项：芳香取代基提供 π–π 堆积，纯烃/裸卤素什么都不提供。
    # 用几何平均，对称双取代不会因为多一个就线性放大。
    names = ann.get("subs") or []
    pf = t["pi_factor"]
    if names:
        vals = [float(pf.get(kind_of(n), 1.0)) for n in names]
        f_pi = float(__import__("math").prod(vals) ** (1.0 / len(vals)))
    else:
        f_pi = 1.0

    # ③ 的置信度入分：化学上更可信的分子先出。没有置信度就是中性 1.0。
    conf = ann.get("confidence")
    if conf is None:
        f_conf = 1.0
    else:
        f_conf = float(t["conf_base"]) + float(t["conf_span"]) * float(conf)

    return {"f_site": f_site, "f_sub": f_sub, "f_bulk": f_bulk,
            "f_pi": f_pi, "f_conf": f_conf}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cases = [
        "O=P(O)(O)CCCCCCn1c2cc(F)ccc2c2ccc(F)cc21",                    # 裸 F
        "Cc1ccc2c3ccc(C)cc3n(CCCCCCP(=O)(O)O)c2c1",                    # 二甲基
        "O=P(O)(O)CCn1c2ccc(-c3cccc(Cl)c3)cc2c2cc(-c3cccc(Cl)c3)ccc21",  # 双 m-Cl-Ph
        "O=P(O)(O)CCCCn1c2cc(-c3ccc(OC)c(OC)c3)ccc2c2ccc(-c3ccc(OC)c(OC)c3)cc21",  # 大体积
    ]
    print(f"{'site':<6} {'subs':<34} {'heavy':>5} {'f_site':>6} {'f_sub':>6} {'f_bulk':>6}")
    for s in cases:
        a = annotate(s)
        f = factors(a)
        subs = ",".join(a["subs"])[:32]
        print(f"{str(a['site']):<6} {subs:<34} {a['n_heavy_subs']:>5} "
              f"{f['f_site']:>6.2f} {f['f_sub']:>6.2f} {f['f_bulk']:>6.2f}")
