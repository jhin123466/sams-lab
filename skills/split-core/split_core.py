"""split_core — 分子拆成「注册核 + 整块取代基」，并能原样装回去。

切几条键很容易，**拆完信息不丢**才是难的。`join(split(m)) == m` 是唯一验收标准。
槽位沿用生成器约定：`"N"` = 核氮上的支链，`"a<idx>"` = 核原子 idx 上的环取代基；
片段带 `[13C]` 标记（不是 `[*]`），直接对得上白名单。

依赖 janusfc（核注册表 / 模板 / 渲染都在那里，不复制）。找不到就报 NO_SPACE，不猜。

    split(smiles) -> (parts | None, reason)
    join(parts)   -> (smiles | None, reason)
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REASONS = {
    "UNPARSABLE": "SMILES 解析失败（先用 smiles_parse 看原因）",
    "NO_SPACE": "找不到 janusfc（设 PEROV_JANUSFC_ROOT）",
    "NO_CORE": "分子里没有注册核（咔唑 / 苯并呋喃并咔唑）",
    "NOT_IN_SPACE": "有核但槽位/片段超出当前空间（如核外并环）",
    "EMPTY_PARTS": "parts 缺 core 或 slots",
    "JOIN_FAILED": "片段拼不回去（标记或价态问题）",
}

_SIBLING = Path(__file__).resolve().parents[3]          # .../project
_EVID = _SIBLING / "Perovskite_SAMs_Research" / "tmp" / "2026-12-07_janus_latest" / "evidence"
_DEFAULT_SEEDS = (_EVID / "fc_seeds68.remote.txt", _EVID / "fc_v3_extra_seeds.remote.txt")
_DATA = Path(__file__).resolve().parents[2] / "data" / "candidate_pool"


def _ensure_janusfc() -> None:
    try:
        import janusfc  # noqa: F401
        return
    except ImportError:
        pass
    root = os.environ.get("PEROV_JANUSFC_ROOT")
    cand = Path(root) if root else _SIBLING / "janus_fc_ga"
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


_EXTRA_SEEDS: list[str] = []


def set_extra_seeds(seeds: list[str]) -> None:
    """注入额外核种子并清空缓存，使动态注册的新核可被 split/join 识别。"""
    _EXTRA_SEEDS[:] = [s for s in seeds if s and s.strip()]
    _space.cache_clear()


@lru_cache(maxsize=4)
def _space(seed_files: Tuple[str, ...] = ()):
    """按种子文件建空间。空元组 = 默认 76 条（咔唑 + 苯并呋喃并咔唑都已注册）。"""
    _ensure_janusfc()
    from janusfc.fixedcore import FixedCoreSpace
    seeds = []
    for p in [Path(p) for p in seed_files] or list(_DEFAULT_SEEDS):
        if p.is_file():
            seeds += [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not seed_files and _EXTRA_SEEDS:
        seeds += _EXTRA_SEEDS
    return FixedCoreSpace.from_seeds(seeds) if seeds else None


def split(smiles: str, seed_files: Tuple[str, ...] = ()) -> Tuple[Optional[dict], Optional[str]]:
    """分子 -> {core, slots, chain, ring_subs, sites, n_ring_subs}；失败 (None, 原因)。"""
    space = _space(tuple(seed_files))
    if space is None:
        return None, "NO_SPACE"
    from janusfc import filter as jf

    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:                                    # noqa: BLE001
        mol = None
    if mol is None:
        return None, "UNPARSABLE"

    cand = space.candidate_from_smiles(smiles)
    if cand is None:
        name, _ = jf.identify_core(mol)
        return None, "NO_CORE" if name is None else "NOT_IN_SPACE"

    # 槽位索引用的是**模板原子空间**，不是原分子的 —— 必须问模板要位点标签
    slot_label = getattr(space.templates.get(cand.core), "slot_label", None) or {}
    slots, ring_subs, chain = {}, {}, None
    for slot, frag in cand.substituents:
        slots[slot] = frag
        if slot == "N":
            chain = frag.replace("[13CH3]", "*", 1)
        else:
            ring_subs.setdefault(str(slot_label.get(slot, slot)), []).append(frag)

    # 链里是否又套了一个注册核：这批分子是两个核相连，governance 判 multi_core。
    # 拆开之后才能一眼挑出来（否则得重新跑 classify）。
    chain_core = False
    if chain:
        m = Chem.MolFromSmiles(chain.replace("*", "[H]"))
        chain_core = bool(m is not None and jf.identify_core(m)[0])

    return {
        "smiles": Chem.MolToSmiles(mol),
        "core": cand.core,
        "slots": slots,
        "chain": chain,
        "chain_has_core": chain_core,
        "ring_subs": {k: sorted(v) for k, v in sorted(ring_subs.items())},
        "n_ring_subs": sum(len(v) for v in ring_subs.values()),
        "sites": sorted(ring_subs),
    }, None


def join(parts: dict, seed_files: Tuple[str, ...] = ()) -> Tuple[Optional[str], Optional[str]]:
    """{core, slots} -> SMILES。槽位与片段必须和 split 给出的一致。"""
    space = _space(tuple(seed_files))
    if space is None:
        return None, "NO_SPACE"
    if not parts or not parts.get("core") or parts.get("slots") is None:
        return None, "EMPTY_PARTS"
    from janusfc.fixedcore import Candidate
    try:
        return space.render(Candidate(core=parts["core"],
                                      substituents=tuple(sorted(parts["slots"].items())))), None
    except Exception:                                    # noqa: BLE001
        return None, "JOIN_FAILED"

def same(a: str, b: str) -> bool:
    """两个 SMILES 是不是同一分子（按规范化形式比）。"""
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    return bool(ma and mb and Chem.MolToSmiles(ma) == Chem.MolToSmiles(mb))


_CASES = ["O=P(O)(O)CCCCn1c2ccccc2c2ccccc21",
          "O=P(O)(O)CCCCn1c2cc(C)ccc2c2cc(-c3ccccc3)ccc21",
          "COCCOc1ccc2c3ccc(OCCOC)cc3n(-c3cc(-n4c5ccc(C)cc5c5cc(C)ccc54)cc(P(=O)(O)O)c3)c2c1",
          "CCO"]

def _selftest(argv=None) -> int:
    import csv
    from collections import Counter

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)

    if not args:                                       # 没有参数：跑固定 4 个 case
        for smi in _CASES:
            parts, reason = split(smi)
            if parts is None:
                print(f"  FAIL {reason:<12} {smi[:64]}")
                continue
            back, jr = join(parts)
            ok = back is not None and same(back, smi)
            print(f"  {'OK  ' if ok else 'BAD '} {parts['core']:<18} n_sub={parts['n_ring_subs']} "
                  f"sites={parts['sites']} chain={(parts['chain'] or '')[:26]}")
        return 0

    src = Path(args[0])                                # 有参数：整池拆 + 建候选池
    out = Path(args[1]) if len(args) > 1 else _DATA / "candidate_pool.csv"
    rows = list(csv.DictReader(src.open(newline="", encoding="utf-8-sig")))
    key = "smiles" if "smiles" in (rows[0] if rows else {}) else "canonical_smiles"
    fails, cores, nsubs, sites, table, good = Counter(), Counter(), Counter(), Counter(), [], 0
    ncore = 0
    for r in rows:
        smi = (r.get(key) or "").strip()
        if not smi:
            continue
        parts, reason = split(smi)
        if parts is None:
            fails[reason] += 1
            table.append({"smiles": smi, "ok": 0, "reason": reason})
            continue
        back, jr = join(parts)
        rt = int(back is not None and same(back, smi))
        good += rt
        fails["ROUNDTRIP_FAIL"] += 1 - rt
        cores[parts["core"]] += 1
        nsubs[parts["n_ring_subs"]] += 1
        sites.update(parts["sites"])
        subs = [f for v in parts["ring_subs"].values() for f in v]
        ncore += parts["chain_has_core"]
        table.append({"smiles": smi, "ok": rt, "reason": "" if rt else (jr or "ROUNDTRIP_FAIL"),
                      "core": parts["core"], "n_ring_subs": parts["n_ring_subs"],
                      "chain_has_core": int(parts["chain_has_core"]),
                      "sites": ";".join(parts["sites"]), "chain": parts["chain"] or "",
                      "subs": ";".join(subs)})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles", "ok", "reason", "core", "n_ring_subs",
                                           "chain_has_core", "sites", "chain", "subs"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    print(f"pool {len(table)}  split+roundtrip ok {good} ({good / max(1, len(table)):.2%})  "
          f"chain_has_core {ncore} ({ncore / max(1, len(table)):.2%})")
    print("cores: ", dict(cores.most_common()), "\nn_subs:", dict(sorted(nsubs.items())),
          "\nsites: ", dict(sites.most_common()))
    if fails:
        print("fail:  ", dict(fails.most_common()))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
