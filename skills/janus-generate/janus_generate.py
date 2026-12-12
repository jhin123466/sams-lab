"""janus_generate — 正向生成：固定核 × 白名单取代基的枚举（JANUS 的 P2 主线）。

为什么不直接调 `run_janus_fc_v3.py`：那条是 GA，要 TM + MACE 权重和 GPU（在远端 GPU 节点上）。
这个 skill 只封**枚举**——纯 RDKit、无模型、无 GPU、结果确定，
也就是项目自己定的主线（"枚举为主，GA 只做局部精修"）。

    whitelist(learn_source, extra=None)       -> (dict | None, reason)   白名单 = 搜索空间的边界
    pool(learn_source, ..., mode="pairs")     -> (list[str] | None, reason)

**learn_source 同时定义搜索空间。** 白名单从它学（`learn_whitelists`），
改它就是改空间，而且不会报错——想扩空间只能改它，不要绕。

    GA（局部精修）不在这里：用 `janusfc.runner`，在远端 GPU 节点上跑。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

REASONS = {
    "NO_JANUSFC": "找不到 janusfc 包（设 PEROV_JANUSFC_ROOT）",
    "LEARN_SOURCE_MISSING": "learn_source 或 seeds 文件不存在",
    "EMPTY_SPACE": "枚举出 0 个分子（种子太少 / 白名单太空）",
    "BAD_MODE": "mode 只能是 single / pairs / both",
    "ENUM_FAILED": "枚举过程抛异常",
}

_REPO = Path(__file__).resolve().parents[2]
_SEEDS_DIR = _REPO / "data" / "seeds"
DEFAULT_SEEDS = (_SEEDS_DIR / "fc_seeds68.remote.txt", _SEEDS_DIR / "fc_v3_extra_seeds.remote.txt")
DEFAULT_EXTRA = _SEEDS_DIR / "enum_meoph_smiles.txt"


def _ensure_janusfc() -> None:
    try:
        import janusfc  # noqa: F401
        return
    except ImportError:
        pass
    root = os.environ.get("PEROV_JANUSFC_ROOT")
    cand = Path(root) if root else _REPO / "vendor" / "janus_fc_ga"
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


def _read(path) -> list:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    return [ln.strip() for ln in p.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]


def whitelist(learn_source, extra_learn_source=None) -> Tuple[Optional[dict], Optional[str]]:
    """从学习源学出「环取代基 + N-链」集合。这就是搜索空间的边界。"""
    try:
        _ensure_janusfc()
        from janusfc.filter import learn_whitelists
    except Exception as exc:                               # noqa: BLE001
        return None, f"NO_JANUSFC: {exc}"
    try:
        src = _read(learn_source)
        if extra_learn_source:
            src += _read(extra_learn_source)
    except FileNotFoundError as exc:
        return None, f"LEARN_SOURCE_MISSING: {exc}"
    subs, chains, heavy_max, skipped = learn_whitelists(src)
    return {"substituents": sorted(subs), "chains": sorted(chains),
            "n_substituents": len(subs), "n_chains": len(chains),
            "heavy_max_seen": heavy_max, "n_skipped": skipped,
            "n_learn_mols": len(src)}, None


def pool(learn_source, extra_learn_source=None, seeds: Sequence = (),
         mode: str = "pairs", max_substituents: int = 2,
         per_core_budget: Optional[int] = None, limit: int = 200000,
         apply_filter: bool = True) -> Tuple[Optional[list], Optional[str]]:
    """正向生成。返回去重后的 SMILES 列表。

    mode: single（0..N 个环取代基）/ pairs（对称双取代）/ both
    seeds: 额外种子文件，**决定注册了哪些核**——缺 BFPCz 种子，空间就只剩咔唑
    per_core_budget: 每个核的候选上限（平衡 BFPCz 多出来的位点）
    """
    if mode not in ("single", "pairs", "both"):
        return None, "BAD_MODE"
    try:
        _ensure_janusfc()
        from janusfc.filter import make_core_family_filter
        from janusfc.fixedcore import FixedCoreSpace
    except Exception as exc:                               # noqa: BLE001
        return None, f"NO_JANUSFC: {exc}"

    try:
        seed_list = []
        for p in ([learn_source] + list(seeds)):
            seed_list += _read(p)
        if extra_learn_source:
            _read(extra_learn_source)
    except FileNotFoundError as exc:
        return None, f"LEARN_SOURCE_MISSING: {exc}"

    try:
        filt = (make_core_family_filter(str(learn_source), extra_smiles_file=extra_learn_source,
                                        verbose=False)[0] if apply_filter else (lambda s: True))
        space = FixedCoreSpace.from_seeds(seed_list)
        if not space.members:
            return None, "EMPTY_SPACE"

        seen, out = set(), []

        def _take(pairs):
            for smi, _cand in pairs:
                if smi not in seen:
                    seen.add(smi)
                    out.append(smi)

        def _render(cands):
            for cand in cands:
                try:
                    smi = space.render(cand)
                except (ValueError, RuntimeError):
                    continue
                # pairs 分支必须自己过 filter：enumerate_pairs 不过滤，
                # 不过就是一堆只有 COOH / 没有锚的分子混进池子
                if apply_filter and not filt(smi):
                    continue
                yield smi, cand

        if mode in ("single", "both"):
            if per_core_budget:
                for name in space.templates:
                    _take(space.enumerate_valid(filt, max_substituents=max_substituents,
                                                limit=per_core_budget, core=name))
            else:
                _take(space.enumerate_valid(filt, max_substituents=max_substituents, limit=limit))
        if mode in ("pairs", "both"):
            if per_core_budget:
                for name in space.templates:
                    _take(_render(space.enumerate_pairs(symmetric=True,
                                                        limit=per_core_budget, core=name)))
            else:
                _take(_render(space.enumerate_pairs(symmetric=True, limit=limit)))
    except Exception as exc:                               # noqa: BLE001
        return None, f"ENUM_FAILED: {exc}"

    if not out:
        return None, "EMPTY_SPACE"
    return out, None


def env_info() -> dict:
    _ensure_janusfc()
    import janusfc
    return {"janusfc": getattr(janusfc, "__version__", "?"),
            "package": janusfc.__file__,
            "default_seeds": [str(p) for p in DEFAULT_SEEDS if p.is_file()]}


if __name__ == "__main__":
    import time

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    info = env_info()
    print(f"janus_generate — janusfc {info['janusfc']}")
    print(f"  默认学习源 {DEFAULT_SEEDS[0].name} + extra；种子 {len(info['default_seeds'])} 个文件")

    w, why = whitelist(DEFAULT_SEEDS[0], DEFAULT_EXTRA)
    if w is None:
        print(f"  白名单 FAIL {why}")
        raise SystemExit(1)
    print(f"  白名单: {w['n_substituents']} 个取代基 / {w['n_chains']} 条链 "
          f"(从 {w['n_learn_mols']} 条学习源)")

    t0 = time.time()
    smis, why = pool(DEFAULT_SEEDS[0], DEFAULT_EXTRA, seeds=DEFAULT_SEEDS[1:])
    if smis is None:
        print(f"  枚举 FAIL {why}")
        raise SystemExit(1)
    print(f"  枚举: {len(smis)} 个唯一分子  {time.time() - t0:.0f}s")
    print(f"  前 3 个:")
    for s in smis[:3]:
        print(f"    {s[:88]}")

    # 确定性：同参数跑两次必须完全一致
    t1 = time.time()
    a1, r1 = pool(DEFAULT_SEEDS[0], DEFAULT_EXTRA, seeds=DEFAULT_SEEDS[1:], limit=500)
    a2, r2 = pool(DEFAULT_SEEDS[0], DEFAULT_EXTRA, seeds=DEFAULT_SEEDS[1:], limit=500)
    if a1 is None or a2 is None:
        print(f"  确定性: 跳过（{r1 or r2}）")
    else:
        print(f"  确定性: {'一致' if a1 == a2 else '不一致'}  ({len(a1)} 个, 两次各跑 1 遍, {time.time() - t1:.0f}s)")
