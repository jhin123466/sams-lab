#!/usr/bin/env python3
"""board.py — Campaign 的 Blackboard。

两个文件，不是一个：

    boards/<id>/board.json   决策要看的十几个数（小到能一眼读完、能 diff）
    boards/<id>/pool.jsonl   每轮算出来的行（只追加，不重写）

为什么拆：board 每次决策都要读，必须小；pool 只增不减，迟早几万行，
塞进同一个 JSON 里就没人读得动了。

**正式流程不包含候选池**。`data/candidate_pool/` 那 8,233 个只做 skill 回归测试，
不进 board、不进学习源、不进种子集。board 的起点是人给的 seeds + learn_source。

用法：
    b = board.new(goal, constraints, budget, cid="c0")
    board.save(b, path)
    rows = board.add_rows(b, path, scored_rows)      # 去重、保留 fitness 更高的
    board.summarize(b, rows)                          # 刷新 health / 核集中度
    board.record(b, decision, outcome)                # 落一次动作 + config diff
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARDS = HERE / "boards"

DEFAULT_BUDGET = {"iterations_left": 20, "dft_jobs_left": 40, "xtb_jobs_left": 200}
DEFAULT_CONSTRAINTS = {
    "learn_source": None,          # 人给的学习源 txt（决定白名单 = 搜索空间）
    "seeds": None,                 # 人给的起始种群 txt
    "allowed_atoms": ["C", "N", "O", "P", "S", "F", "Cl", "Br"],
    "heavy_atom_cap": 60,
    "filter": {                    # 只能开/关预定义规则，不能改规则本身
        "anchor_chain_pure": True,
        "single_chain_symmetric": False,
        "max_rings": 10,
    },
}


# ------------------------------------------------------------------ 生命周期

def new(goal: dict, constraints: dict | None = None, budget: dict | None = None,
        cid: str = "c0") -> dict:
    cons = json.loads(json.dumps(DEFAULT_CONSTRAINTS))
    cons.update(constraints or {})
    bud = dict(DEFAULT_BUDGET)
    bud.update(budget or {})
    return {
        "v": 1,
        "id": cid,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "goal": dict(goal),
        "constraints": cons,
        "budget": bud,
        "pool_n": 0,
        "health": {},
        "core_concentration": {},
        "rounds": [],
        "principle_ledger": [],
        "failure_log": [],
        "playbook": [],
        "last_config_diff": {},
    }


def dir_of(path) -> Path:
    return Path(path).parent


def pool_path(path) -> Path:
    return dir_of(path) / "pool.jsonl"


def save(board: dict, path) -> Path:
    """原子写。写一半被打断不会留下坏 board。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(board, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ pool

def read_pool(path) -> list:
    p = pool_path(path)
    if not p.is_file():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def write_pool(path, rows: list) -> None:
    p = pool_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


STICKY = ("validated", "dft_homo_eV", "dft_dipole_D", "dft_basis")   # 重算时不能被新行盖掉的标记
_LEGACY_STICKY = {"dft_homo": "dft_homo_eV", "dft_dipole": "dft_dipole_D"}


def add_rows(board: dict, path, rows: list, round_id: str = "") -> list:
    """合并新行：同 SMILES 只留 fitness 更高那条（重算可能变好），返回合并后的全池。

    但 `validated` / DFT 真值这类**花过钱拿到的标记**必须粘住，不能因为重算一次
    就把「已验证」洗掉 —— 否则 VALIDATE 会每轮重复，白白烧预算。
    """
    old = {r.get("smiles"): r for r in read_pool(path)}
    n_new = 0
    for r in rows:
        s = r.get("smiles")
        if not s:
            continue
        r.setdefault("round", round_id)
        prev = old.get(s)
        if prev is None:
            n_new += 1
            old[s] = r
            continue
        for old_k, new_k in _LEGACY_STICKY.items():
            if prev.get(old_k) not in (None, False, "") and prev.get(new_k) in (None, False, ""):
                prev[new_k] = prev[old_k]
        for k in STICKY:
            if prev.get(k) not in (None, False, "") and r.get(k) in (None, False, ""):
                r[k] = prev[k]
        if _fit(r) > _fit(prev):
            old[s] = r            # 重算变好才覆盖；变差就保留旧行（池子只增不减）
    merged = list(old.values())
    write_pool(path, merged)
    board["pool_n"] = len(merged)
    return merged


def _fit(r) -> float:
    try:
        return float(r.get("fitness") or -1)
    except (TypeError, ValueError):
        return -1.0


# ------------------------------------------------------------------ 派生视图

_SPLIT_CACHE: dict[str, str] = {}
_SPLIT_CACHE_LOCK = threading.Lock()
_CORES_BOOTSTRAPPED = False


def clear_core_cache() -> None:
    with _SPLIT_CACHE_LOCK:
        _SPLIT_CACHE.clear()


def core_of(smiles: str) -> str:
    global _CORES_BOOTSTRAPPED
    with _SPLIT_CACHE_LOCK:
        cached = _SPLIT_CACHE.get(smiles)
    if cached is not None:
        return cached
    p = str(HERE.parent / "skills" / "split-core")
    if p not in sys.path:
        sys.path.insert(0, p)
    from split_core import split
    parts, _ = split(smiles)
    out = (parts or {}).get("core") or "?"
    if out == "?" and not _CORES_BOOTSTRAPPED:
        _CORES_BOOTSTRAPPED = True
        try:
            import core_registry as CR
            CR.register_cores()
            parts, _ = split(smiles)
            out = (parts or {}).get("core") or "?"
        except Exception:                             # noqa: BLE001
            pass
    with _SPLIT_CACHE_LOCK:
        if len(_SPLIT_CACHE) >= 8192:
            _SPLIT_CACHE.clear()
        _SPLIT_CACHE[smiles] = out
    return out


def core_stats(rows: list) -> dict:
    """护栏 A：单核占比过高 = 搜索空间在塌。拆不开的 SMILES 单独计数，不进分母。"""
    cnt: dict = {}
    unparsed = 0
    for r in rows:
        if r.get("error") or not r.get("smiles"):
            continue
        c = core_of(r["smiles"])
        if c == "?":
            unparsed += 1
            continue
        cnt[c] = cnt.get(c, 0) + 1
    n = sum(cnt.values()) or 1
    top = max(cnt.items(), key=lambda kv: kv[1]) if cnt else ("-", 0)
    return {"counts": cnt, "top_share": round(top[1] / n, 3), "top_core": top[0],
            "unparsed": unparsed, "warning": bool(cnt) and top[1] / n > 0.6}


def untested_in_band(rows: list) -> list:
    """偶极在带内、还没送 DFT 的分子 —— VALIDATE 的输入。"""
    return [r for r in rows
            if not r.get("error") and not r.get("validated")
            and r.get("weakest") not in (None, "f_dip", "dipole_missing")]


def summarize(board: dict, rows: list) -> dict:
    """刷新 board 里所有派生字段。每次动完 pool 都要调一次。"""
    from score import health

    goal = board["goal"]
    h = health(rows, goal, goal.get("dipole_source"))
    board["health"] = h
    board["pool_n"] = h["n_ok"]
    board["core_concentration"] = core_stats(rows)
    board["candidates_untested"] = len(untested_in_band(rows))
    return board


# ------------------------------------------------------------------ 动作记账

def spend(board: dict, key: str, n: int = 1) -> bool:
    left = board["budget"].get(key, 0)
    if left < n:
        return False
    board["budget"][key] = left - n
    return True


def record(board: dict, decision: dict, outcome: dict | None = None) -> dict:
    """一次动作 = 一条可审计记录。config diff 单独拎出来，因为那是 agent 唯一真正的产出。"""
    entry = {
        "t": time.strftime("%H:%M:%S"),
        "round": len(board["rounds"]) + 1,
        "action": decision.get("action"),
        "rationale": decision.get("rationale"),
        "params": decision.get("params"),
        "expected": decision.get("expected_outcome"),
        "outcome": outcome or {},
    }
    board["rounds"].append(entry)
    if decision.get("config_diff"):
        board["last_config_diff"] = decision["config_diff"]
    if decision.get("action") == "RECONFIGURE":
        board["goal"] = decision.get("goal_after", board["goal"])
    return entry


def add_failure(board: dict, reason: str, n: int, example: str = "") -> None:
    board["failure_log"].append({"round": len(board["rounds"]), "reason": reason,
                                 "n": n, "example": example[:160]})


def add_experience(board: dict, rec: dict) -> dict:
    """写一条经验。**结构是骨架，自然语言只占 `takeaway` 一个字段。**

    rec 必填：action / trigger{"rule"} / outcome / verdict / takeaway。
    verdict: effective | no_effect | worse | blocked | noop
    """
    rec = dict(rec)
    rec.setdefault("round", len(board.get("rounds", [])))
    rec.setdefault("ts", time.strftime("%Y-%m-%d %H:%M"))
    rec.setdefault("model_version", board.get("model_version"))
    rec.setdefault("reusable", rec.get("verdict") == "effective")
    rec.setdefault("expires", None)
    rec["id"] = f"r{rec['round']}-{str(rec.get('action', '?'))[:8].lower()}-{len(board.get('playbook', [])) + 1}"
    board.setdefault("playbook", []).append(rec)
    return rec


def recall(board: dict, action: str | None = None, rule: str | None = None,
           model_version: str | None = None,
           verdicts: tuple = ("no_effect", "blocked")) -> list:
    """按字段查经验（**不做模糊/向量检索**）。条件空间小，精确匹配就够。"""
    out = []
    for e in board.get("playbook", []):
        if model_version and e.get("model_version") != model_version:
            continue                       # 换模型后旧经验失效
        if action and e.get("action") != action:
            continue
        if rule and (e.get("trigger") or {}).get("rule") != rule:
            continue
        if verdicts and e.get("verdict") not in verdicts:
            continue
        out.append(e)
    return out


def view(board: dict, role: str = "planner") -> dict:
    """视野裁剪（照抄 PerovAgent 的分工）。role: planner | proposer | summarizer"""
    goal = board["goal"]
    base = {
        "goal": goal,
        "budget": board["budget"] if role != "proposer" else None,
        "constraints": {k: v for k, v in board["constraints"].items() if k != "seeds"}
        if role != "summarizer" else board["constraints"],
        "health": board.get("health", {}),
        "core_concentration": board.get("core_concentration", {}) if role != "proposer" else {},
        "candidates_untested": board.get("candidates_untested", 0),
        "rounds": len(board["rounds"]),
        "rounds_detail": board["rounds"],
        "last_config_diff": board.get("last_config_diff", {}) if role != "proposer" else {},
        "principle_ledger": [p for p in board.get("principle_ledger", [])
                             if role == "summarizer" or p.get("status") != "rejected"],
        "failure_log": (board.get("failure_log", []) if role != "summarizer"
                        else board.get("failure_log", [])[-8:]),
        "playbook": board.get("playbook", []),
    }
    return {k: v for k, v in base.items() if v is not None}
