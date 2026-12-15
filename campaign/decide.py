#!/usr/bin/env python3
"""decide.py — 规则 Decider（阶段 1）。五个动作，纯 if-else，可离线跑。

为什么先写规则版：LLM 表达不出来的决策，规则版一样表达不出来。先把动作空间和阈值
跑通，这条 if-else 就是将来 prompt 里「正确做法」的参考。

优先级（顺序本身是策略，所以只在一处出现）：

    1 STOP         迭代预算耗尽
    2 SEARCH       池子空 —— 第一轮永远先出货
    3 RECONFIGURE  fitness 归零率 > 50%：按**归零主因**松一档，不是瞎调
    4 RECONFIGURE  单核占比 > 60%：请求扩种子（agent 只提请求，种子由人给）
    5 VALIDATE     带内未验证的 ≥ 2：先花钱在已有候选上
    6 SEARCH(GA)   连续 2 轮最优不涨：换 GA 越界探测
    7 SEARCH(enum) 默认：语法封闭，枚举比 GA 划算

硬边界：`RECONFIGURE` 只能改 ALLOWED 里的键，每个键都有取值范围。11 条化学 filter
是 13 轮翻车换来的，不许模型自己发明参数。

    from decide import decide
    d = decide(board.view(b, "planner"))
"""
from __future__ import annotations

POLICY = {
    "stop_budget_frac": 0.05,   # 迭代预算剩 < 5% 就停
    "zero_rate_hi": 0.5,
    "core_share_hi": 0.6,
    "validate_min": 2,          # 带内未验证到几个才值得开一次 DFT
    "validate_n": 8,
    "stall_rounds": 2,
    "stall_eps": 1e-3,
    "max_same_action": 3,       # 同一动作（同 params.why）连做 N 次没改变状态 -> 交给人
}

# key -> (lo, hi)；dipole_mode 是枚举，单独处理
ALLOWED = {
    "perovskite_vbm": (-6.40, -4.80),
    "target_homo": (-6.40, -5.00),
    "homo_sigma": (0.05, 0.40),
    "homo_sigma_deep": (0.05, 0.40),
    "homo_sigma_shallow": (0.10, 0.60),
    "dipole_window": (-2.0, 8.0),
    "dipole_out_factor": (0.0, 1.0),
    "logp_window": (-1.0, 8.0),
    "logp_margin": (0.5, 4.0),
    "sa_easy": (1.0, 4.0),
    "sa_hard": (3.0, 8.0),
    "mw_ok": (350.0, 900.0),
    "novelty_ref": (0.60, 0.99),
    "novelty_floor": (0.0, 1.0),
}
ENUM_KEYS = {"dipole_mode": ("gate", "hard", "off"), "dipole_source": ("xtb",),
             "homo_cal_mode": ("off", "family", "global")}
# anchor_chain_pure（仅限膦酸/羧酸锚定链）为硬约束，禁止 agent 通过 patch 关闭
FILTER_KEYS = {"single_chain_symmetric": bool}

# structural 段里允许 agent 改的子键及其取值范围（factor 类都在 0–2）
STRUCT_KEYS = {
    "site_factor": (0.50, 1.20),
    "bare_halogen_factor": (0.30, 1.00),
    "thioether_factor": (0.30, 1.00),
    "iodo_factor": (0.30, 1.00),
    "bulk_heavy": (10.0, 80.0),
    "bulk_factor": (0.30, 1.00),
    "pi_factor": (0.60, 1.40),
    "conf_base": (0.50, 1.00),
    "conf_span": (0.00, 0.50),
}


# ------------------------------------------------------------------ 动作构造

def _d(action, rationale, expected, params=None, patch=None, goal=None) -> dict:
    out = {"action": action, "rationale": rationale, "expected_outcome": expected,
           "params": params or {}}
    if patch:
        new_goal = dict(goal or {})
        diff = {}
        for k, v in patch.items():
            old = new_goal.get(k)
            if old != v:
                diff[k] = [old, v]
            new_goal[k] = v
        out["config_diff"] = diff
        out["goal_after"] = new_goal
    return out


def _clamp(v, key):
    lo, hi = ALLOWED[key]
    return max(lo, min(hi, v))


def patch_for_reason(reason: str, goal: dict) -> dict:
    """fitness 归零的主因 -> 该松哪一档。只松一个键，一次一步，可回退。"""
    if reason in ("f_dip", "dipole_missing"):
        if goal.get("dipole_mode") == "hard":
            return {"dipole_mode": "gate"}
        lo, hi = goal.get("dipole_window", [2.5, 3.5])
        return {"dipole_window": [_clamp(lo - 0.25, "dipole_window"),
                                 _clamp(hi + 0.25, "dipole_window")]}
    if reason == "f_homo":
        return {"homo_sigma_shallow": _clamp(goal.get("homo_sigma_shallow", 0.18) * 1.35, "homo_sigma_shallow")}
    if reason == "f_logp":
        lo, hi = goal.get("logp_window", [2.0, 4.5])
        return {"logp_window": [_clamp(lo - 0.3, "logp_window"), _clamp(hi + 0.3, "logp_window")]}
    if reason == "f_novelty":
        return {"novelty_ref": _clamp(goal.get("novelty_ref", 0.85) + 0.05, "novelty_ref")}
    if reason == "f_sa":
        return {"sa_easy": _clamp(goal.get("sa_easy", 2.5) + 0.3, "sa_easy")}
    if reason == "f_mw":
        return {"mw_ok": _clamp(goal.get("mw_ok", 550.0) + 50.0, "mw_ok")}
    return {"homo_sigma_shallow": _clamp(goal.get("homo_sigma_shallow", 0.18) * 1.35, "homo_sigma_shallow")}


def validate_patch(patch: dict) -> None:
    """越界就抛。agent 只能在这些键上做有限幅度的改动。"""
    for k, v in patch.items():
        if k in ENUM_KEYS:
            if v not in ENUM_KEYS[k]:
                raise ValueError(f"{k} 只能取 {ENUM_KEYS[k]}，收到 {v!r}")
        elif k in ALLOWED:
            vals = v if isinstance(v, (list, tuple)) else [v]
            lo, hi = ALLOWED[k]
            if any(not (lo <= float(x) <= hi) for x in vals):
                raise ValueError(f"{k}={v} 超出 [{lo}, {hi}]")
        elif k in FILTER_KEYS:
            if not isinstance(v, bool):
                raise ValueError(f"{k} 必须是 bool")
        elif k == "structural":
            if not isinstance(v, dict):
                raise ValueError("structural 必须是 dict")
            for sk, sv in v.items():
                if sk not in STRUCT_KEYS:
                    raise ValueError(f"structural.{sk} 不允许改：{sorted(STRUCT_KEYS)}")
                lo, hi = STRUCT_KEYS[sk]
                if sk in ("site_factor", "pi_factor"):
                    vals = [x for x in sv.values()] if isinstance(sv, dict) else [sv]
                else:
                    vals = [sv]
                if any(not (lo <= float(x) <= hi) for x in vals):
                    raise ValueError(f"structural.{sk}={sv} 超出 [{lo}, {hi}]")
        else:
            raise ValueError(f"{k} 不在允许改写的键里：{sorted(list(ALLOWED) + list(ENUM_KEYS) + list(FILTER_KEYS))}")
    if "dipole_window" in patch:
        lo, hi = patch["dipole_window"]
        if lo >= hi:
            raise ValueError(f"dipole_window 下界必须小于上界：{patch['dipole_window']}")


# ------------------------------------------------------------------ 判定

def _best_trace(view) -> list:
    return [r.get("outcome", {}).get("best") for r in view.get("rounds_detail", [])]


def _stalled(rounds: list, k: int, eps: float) -> bool:
    bests = [r.get("outcome", {}).get("best") for r in rounds[-k:]]
    if len(bests) < k or any(b is None for b in bests):
        return False
    return max(bests) - min(bests) < eps


def _repeats(rounds: list, action: str, why: str | None = None) -> int:
    """尾部连续同动作条数。改不动状态的 RECONFIGURE 会每轮重复，必须能停下来。"""
    n = 0
    for r in reversed(rounds):
        if r.get("action") != action:
            break
        if why is not None and (r.get("params") or {}).get("why") != why:
            break
        n += 1
    return n


def decide(view: dict) -> dict:
    goal = view["goal"]
    budget = view.get("budget") or {}
    health = view.get("health") or {}
    rounds = view.get("rounds_detail", [])
    n_ok = health.get("n_ok", 0)
    it_left = budget.get("iterations_left", 0)
    it_total = max(budget.get("iterations_total", it_left), 1)

    if it_left <= 0 or it_left / it_total < POLICY["stop_budget_frac"]:
        return _d("STOP", f"迭代预算剩 {it_left}/{it_total}，低于 {POLICY['stop_budget_frac']:.0%}",
                  "收工，把 playbook 写满")

    if n_ok == 0:
        return _d("SEARCH", "池子是空的，没有可评估的东西",
                  "拿到第一批可行分子，建立 factor_health 基线",
                  params={"mode": "enum", "seeds": "<constraints.seeds>",
                          "per_core_budget": 200})

    zero_rate = health.get("fitness_zero_n", 0) / max(n_ok, 1)
    if zero_rate > POLICY["zero_rate_hi"]:
        reasons = health.get("fitness_zero_reasons") or {}
        reason = max(reasons, key=reasons.get) if reasons else "f_homo"
        if _repeats(rounds, "RECONFIGURE", "loosen") >= POLICY["max_same_action"]:
            return _d("STOP", f"连做 {POLICY['max_same_action']} 次 loosen（主因 {reason}）归零率仍 ≥ "
                              f"{POLICY['zero_rate_hi']:.0%}，说明靶心或空间本身不对，不是阈值问题",
                      "交给人：改靶心口径（FT vs DFT）或换学习源",
                      params={"need_human": True, "reason": reason})
        patch = patch_for_reason(reason, goal)
        validate_patch(patch)
        return _d("RECONFIGURE",
                  f"归零率 {zero_rate:.0%} 超过 {POLICY['zero_rate_hi']:.0%}，主因 {reason}（{reasons.get(reason, 0)} 个）",
                  f"归零率降到 {POLICY['zero_rate_hi']:.0%} 以下，重新拿到可比较的排序",
                  params={"why": "loosen", "reason": reason}, patch=patch, goal=goal)

    conc = view.get("core_concentration") or {}
    if conc.get("top_share", 0) > POLICY["core_share_hi"]:
        if _repeats(rounds, "RECONFIGURE", "expand_seeds") >= POLICY["max_same_action"]:
            return _d("STOP", f"连做 {POLICY['max_same_action']} 次扩种子请求，{conc.get('top_core')} 仍占 "
                              f"{conc.get('top_share'):.0%}",
                      "交给人：这一步 agent 无权自己造核",
                      params={"need_human": True, "top_core": conc.get("top_core")})
        return _d("RECONFIGURE",
                  f"{conc.get('top_core')} 占 {conc.get('top_share'):.0%}，超过 {POLICY['core_share_hi']:.0%}，搜索空间在塌",
                  "扩种子后多核占比回到阈值内",
                  params={"why": "expand_seeds", "top_core": conc.get("top_core"),
                          "request": "人给新 seeds / learn_source（agent 不自己造核）"},
                  patch={}, goal=goal)

    untested = view.get("candidates_untested", 0)
    dft_left = budget.get("dft_jobs_left", 0)
    if (untested >= POLICY["validate_min"] and dft_left > 0
            and _repeats(rounds, "VALIDATE") < POLICY["max_same_action"]):
        return _d("VALIDATE", f"带内有 {untested} 个未验证分子，先花钱在已有候选上",
                  "拿到 DFT 真值，给预测器做一次校准",
                  params={"n": min(untested, POLICY["validate_n"], dft_left),
                          "how": "verify_run.sh（xTB → G16）"})

    if _stalled(rounds, POLICY["stall_rounds"], POLICY["stall_eps"]):
        return _d("SEARCH", f"连续 {POLICY['stall_rounds']} 轮最优没涨（< {POLICY['stall_eps']}），枚举在封闭空间里挖完了",
                  "越界探测拿到新骨架，或者证明空间真的枯了",
                  params={"mode": "GA", "generations": 5, "generation_size": 30,
                          "note": "GA 只能在远端 GPU 节点上跑（Windows multiprocessing 死锁）"})

    return _d("SEARCH", "无异常信号，继续在封闭空间里枚举",
              "fitness 分布上移，候选池覆盖更多位点组合",
              params={"mode": "enum", "per_core_budget": 200})


# ------------------------------------------------------------------ 自检

if __name__ == "__main__":
    import shutil
    import sys
    import tempfile
    from pathlib import Path

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    import board as B
    import score as S

    # 假数据只为验逻辑：物理量是随机数，SMILES 是真的（core_stats 要拆得开）
    REAL = [
        "CC(C)(C)c1ccc2c3ccc(C(C)(C)C)cc3n(CCCCCCP(=O)(O)O)c2c1",
        "COCCOc1ccc2c3ccc(OCCOC)cc3n(CCCCCCP(=O)(O)O)c2c1",
        "O=P(O)(O)CCn1c2ccc(-c3cccc(Cl)c3)cc2c2cc(-c3cccc(Cl)c3)ccc21",
        "O=P(O)(O)CCn1c2cc(-c3ccc(F)cc3)ccc2c2ccc(-c3ccc(F)cc3)cc21",
        "O=P(O)(O)CCn1c2ccc(-c3ccccc3)cc2c2cc(-c3ccccc3)ccc21",
        "CC(C)(C)c1cc2c3cc4oc5ccccc5c4cc3n(CCCCCCP(=O)(O)O)c2cc1C(C)(C)C",
    ]
    EXTRA_BFCZ = [                       # 「人」看到扩种子请求后给的三个新核分子
        "Fc1cc2c3cc4oc5ccccc5c4cc3n(CCCCCCP(=O)(O)O)c2cc1F",
        "COc1cc2c3cc4oc5ccccc5c4cc3n(CCCCCCP(=O)(O)O)c2cc1OC",
        "Brc1cc2c3cc4oc5ccccc5c4cc3n(CCCCCCP(=O)(O)O)c2cc1Br",
    ]

    def fake_rows(goal, seed, extra=()):
        import random
        rng = random.Random(seed)
        rows = []
        for s in list(REAL) + list(extra):
            row = {"smiles": s,
                   "HOMO_eV": round(rng.gauss(-5.52, 0.09), 4),
                   "dipole_xtb_D": round(rng.gauss(3.0, 0.55), 4),
                   "SA": round(rng.uniform(1.6, 3.6), 3),
                   "MW": round(rng.uniform(400, 600), 1),
                   "f_sym": 1.02,
                   "sim_max": round(rng.uniform(0.5, 0.9), 4)}
            row.update(S.factors(row, goal))    # fitness 与上面这组数字一致
            rows.append(row)
        return rows

    def run(coop: bool, rounds: int = 6) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="boarddemo_"))
        bpath = tmp / "board.json"
        goal = S.load_goal(HERE / "goal.json")
        b = B.new(goal, constraints={"seeds": "（人给的种子 txt）"},
                  budget={"iterations_left": rounds, "iterations_total": rounds})
        rows, extra = [], []
        print(f"\n=== 场景：{'人配合' if coop else '人不理'} ===")
        print(f"{'轮':>3}  {'动作':<12} {'最优':>7}  理由")
        for i in range(1, rounds + 1):
            rows = B.add_rows(b, bpath, rows + fake_rows(b["goal"], i, extra),
                              round_id=f"r{i}")
            B.summarize(b, rows)
            d = decide(B.view(b, "planner"))
            best = max((S._num(r.get("fitness"), -1) for r in rows), default=-1)
            B.record(b, d, {"best": round(best, 4), "n": len(rows)})
            B.spend(b, "iterations_left", 1)
            print(f"{i:>3}  {d['action']:<12} {best:>7.3f}  {d['rationale'][:64]}")
            if d.get("config_diff"):
                print(f"      config diff: {d['config_diff']}")
            if d["action"] == "STOP":
                break
            if d["params"].get("why") == "expand_seeds" and coop and not extra:
                extra = EXTRA_BFCZ
                print("      ← 人给了 3 个新核分子")
            if d["action"] == "VALIDATE":
                for r in B.untested_in_band(rows)[: d["params"]["n"]]:
                    r["validated"] = True
                B.spend(b, "dft_jobs_left", d["params"]["n"])
        print(f"      最后 goal: target_homo {b['goal']['target_homo']}  "
              f"sigma {b['goal']['homo_sigma']}  预算剩 {b['budget']['iterations_left']}")
        shutil.rmtree(tmp, ignore_errors=True)

    run(coop=True)
    run(coop=False)
