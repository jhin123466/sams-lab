"""decisions_apply.py — 把 ⑤ 的提案安全地落到 goal 上，并算 diff。

两条规矩：
1. 先 `decide.validate_patch` 校验，越界直接抛（agent 不能改化学 filter）。
2. diff 只记**变了的叶子**，不整份复制 goal（否则 config diff 没法读）。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decide as D  # noqa: E402


def _walk(old, new, prefix=""):
    out = {}
    if isinstance(old, dict) and isinstance(new, dict):
        for k in set(old) | set(new):
            if k.startswith("_"):
                continue
            out.update(_walk(old.get(k), new.get(k), f"{prefix}{k}."))
    elif old != new:
        out[prefix.rstrip(".")] = [old, new]
    return out


def diff(old: dict, new: dict) -> dict:
    return _walk(old, new)


def apply_patch(goal: dict, patch: dict) -> dict:
    """原地改 goal。`structural` 段是嵌套的，要合并而不是替换。"""
    D.validate_patch(patch)
    for k, v in patch.items():
        if k == "structural":
            st = dict(goal.get("structural") or {})
            for sk, sv in v.items():
                st[sk] = dict(sv) if isinstance(sv, dict) and isinstance(st.get(sk), dict) \
                    else sv
            goal["structural"] = st
        else:
            goal[k] = v
    return goal


if __name__ == "__main__":
    g = {"target_homo": -5.6, "homo_sigma": 0.25,
         "structural": {"site_factor": {"3/6": 1.0, "2/7": 0.85}}}
    p = {"structural": {"site_factor": {"3/6": 1.0, "2/7": 0.75}}}
    new = copy.deepcopy(g)
    apply_patch(new, p)
    print("diff:", diff(g, new))
    try:
        apply_patch(new, {"structural": {"site_factor": {"3/6": 5.0}}})
    except ValueError as exc:
        print("越界被拦:", exc)
