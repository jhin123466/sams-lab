#!/usr/bin/env python3
"""campaign.py — 真正闭环：board 记账 + ⑤ 自己改 goal.json。

和 iterate.py 的区别：那几轮是**人**（我）手改 goal；这里改的是 ⑤ 的提案，
每轮一个 config diff，写进 board.rounds 和 `goal_r{n}.json`。

    python campaign.py --rounds 2 --start goal_r2.json --llm none
    python campaign.py --rounds 2 --llm openai --model gpt-4o-mini   # 换模型
    python campaign.py --rounds 2 --llm cmd --cmd "ollama run qwen2.5"
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "skills" / "janus-generate"))

import board as B            # noqa: E402
import decider               # noqa: E402
import decisions_apply       # noqa: E402  (小工具：diff + 写 goal)
import dft_ledger            # noqa: E402
import fragments as FRAG     # noqa: E402
import janus_generate as JG  # noqa: E402
import score as S            # noqa: E402


def build_cfg(ewg_seeds: bool = True, scorer: str = "local",
              extra_cores: list[str] | None = None,
              core_seed_file: Path | None = None) -> dict:
    import core_registry

    extra = HERE / "data" / "learn_plus.txt"
    seeds = [str(p) for p in JG.DEFAULT_SEEDS[1:]]
    ewg = HERE / "learn_extra_ewg.txt"
    if ewg_seeds and ewg.is_file():
        seeds.append(str(ewg))
    pi_f = HERE / "learn_extra_pi.txt"
    if pi_f.is_file():
        seeds.append(str(pi_f))
    cores = list(extra_cores or [])
    if cores:
        core_registry.register_cores(cores)
        sf = core_seed_file or (HERE / "data" / "extra_core_seeds.txt")
        core_registry.write_seed_file(sf, cores)
        seeds.append(str(sf))
    avail = [c for c in core_registry.EXTRA_CORES if c not in cores]
    return {"learn_source": str(JG.DEFAULT_SEEDS[0]),
            "extra": str(extra) if extra.is_file() else str(JG.DEFAULT_EXTRA),
            "seeds": seeds, "mode": "pairs", "scorer": scorer,
            "extra_cores": cores, "available_cores": avail}


def _settle_pending(b: dict, best_after: float, top1_after: str, dft_mae) -> None:
    """用新一轮的实际结果结算上一轮挂起的 config_patch 经验。"""
    pend = b.pop("pending_exp", None)
    if not pend:
        return
    best_before = pend.get("best_before")
    top1_before = pend.get("top1_before") or "-"
    if best_before is None and top1_before == "-":
        verdict = "baseline"
    elif top1_after != top1_before:
        verdict = "effective"
    elif best_after < best_before * 0.95:
        verdict = "worse"
    else:
        verdict = "no_effect"
    B.add_experience(b, {
        "round": pend["round"],
        "action": pend["action"],
        "patch": pend["patch"],
        "trigger": pend["trigger"],
        "outcome": {"best_before": best_before, "best_after": round(best_after, 4),
                    "top1_before": top1_before, "top1_after": top1_after,
                    "top1_changed": top1_after != top1_before,
                    "dft_mae": dft_mae},
        "verdict": verdict,
        "takeaway": pend["takeaway"],
    })


def run(rounds: int = 2, start: str = "goal_start.json", limit: int = 600,
        llm_backend: str = "none", llm_kw: dict | None = None,
        cid: str = "c1", source: str | None = None, verbose: bool = True,
        validate: int = 0, dft_basis: str = "def2svp",
        grow_limit: bool = False, validate_strategy: str = "strat",
        scorer: str = "local", resume: bool = False,
        extra_cores: list[str] | None = None,
        goal_overrides: dict | None = None) -> dict:
    import core_registry

    bdir = HERE / "boards" / cid
    bpath = bdir / "board.json"
    lpath = bdir / "ledger.json"
    bdir.mkdir(parents=True, exist_ok=True)
    core_sf = bdir / "extra_core_seeds.txt"

    if resume and bpath.is_file():
        b = B.load(bpath)
        goal = copy.deepcopy(b["goal"])
        b["budget"]["iterations_left"] = rounds
        b["budget"]["iterations_total"] = b["budget"].get("iterations_total", 0) + rounds
        start_round = len(b.get("rounds", [])) + 1
        ledger = json.loads(lpath.read_text(encoding="utf-8")) if lpath.is_file() else []
        cores = list(dict.fromkeys(list(b.get("extra_cores") or []) + list(extra_cores or [])))
    else:
        goal = S.load_goal(HERE / start)
        if goal_overrides:
            goal.update({k: v for k, v in goal_overrides.items() if v is not None})
        B.pool_path(bpath).unlink(missing_ok=True)
        b = B.new(goal, constraints={"learn_source": "", "seeds": [],
                                     "filter": {"anchor_chain_pure": True}},
                  budget={"iterations_left": rounds, "iterations_total": rounds}, cid=cid)
        if not goal.get("model_version"):
            if scorer in ("local", "auto"):
                try:
                    import scorer as _SC
                    tag = _SC._model_tag()
                except Exception:                     # noqa: BLE001
                    tag = "ft821"
                b["model_version"] = f"scorer-{scorer}-{tag}"
            elif scorer == "ft":
                b["model_version"] = "scorer-ft-ft821"
            else:
                b["model_version"] = f"scorer-{scorer}"
        else:
            b["model_version"] = goal.get("model_version")
        start_round = 1
        ledger = []
        cores = list(extra_cores or [])

    cfg = build_cfg(scorer=scorer, extra_cores=cores, core_seed_file=core_sf)
    b["constraints"]["learn_source"] = cfg["extra"]
    b["constraints"]["seeds"] = cfg["seeds"]
    b["extra_cores"] = cfg["extra_cores"]

    for i in range(start_round, start_round + rounds):
        t0 = time.time()
        lim = limit * (2 ** (i - 1)) if grow_limit else limit
        stalled = len(b["rounds"]) >= 2 and all(
            x.get("outcome", {}).get("best") is not None for x in b["rounds"][-2:]
        ) and (
            max(x["outcome"]["best"] for x in b["rounds"][-2:])
            - min(x["outcome"]["best"] for x in b["rounds"][-2:]) < 1e-3
        )
        dft_budget = b["budget"].get("dft_jobs_left", 0)
        prev_out = (b["rounds"][-1].get("outcome") or {}) if b.get("rounds") else {}
        last_dft = {k: prev_out[k] for k in ("mae", "dft_offset", "n_dft") if prev_out.get(k) is not None}
        prev_seen = {r.get("smiles") for r in B.read_pool(bpath) if r.get("smiles")} if i > start_round else None
        try:
            r = decider.run_round({**cfg, "tag": f"{cid}_r{i}",
                                   "validate_strategy": validate_strategy}, goal, limit=lim,
                                  source=source, llm_backend=llm_backend,
                                  validate=validate, dft_basis=dft_basis,
                                  playbook=b.get("playbook"),
                                  model_version=b["model_version"],
                                  dft_budget=dft_budget, stalled=stalled,
                                  last_dft=last_dft, exclude_smiles=prev_seen, **(llm_kw or {}))
        except Exception as exc:                     # noqa: BLE001  一轮挂掉不能拖垮整个 campaign
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            B.record(b, {"action": "ERROR", "rationale": f"本轮异常: {err}",
                         "params": {}, "expected_outcome": "跳到下一轮"},
                     {"error": err, "best": None, "n": 0, "top1": "-"})
            b.setdefault("failure_log", []).append(
                {"round": i, "reason": "round_exception", "error": err})
            B.spend(b, "iterations_left", 1)
            B.save(b, bpath)
            ledger.append({"round": i, "n": 0, "best": None, "error": err,
                           "patch": "（无）", "why": err, "top1": "-", "s": 0})
            print(f"\n[R{i}] 异常，已记入 failure_log，继续下一轮: {err}", file=sys.stderr)
            continue
        rows = sorted(r["rows"], key=lambda x: -S._num(x.get("fitness"), -1))
        B.add_rows(b, bpath, rows, round_id=f"r{i}")
        B.summarize(b, rows)
        best = S._num(rows[0].get("fitness"), -1) if rows else -1

        prop = r["proposal"] or {}
        patch = prop.get("patch") or {}
        top1_now = (rows[0].get("subs_named", "") + " @" + str(rows[0].get("site"))) if rows else "-"
        dft_mae = (r.get("validate") or {}).get("mae")
        _settle_pending(b, best, top1_now, dft_mae)

        new_goal = copy.deepcopy(goal)
        if patch:
            decisions_apply.apply_patch(new_goal, patch)      # 内部走 validate_patch
        expanded_cores = prop.get("cores") or [] if prop.get("kind") == "expand_cores" else []
        if expanded_cores:
            new_cores = list(dict.fromkeys(cfg["extra_cores"] + list(expanded_cores)))
            cfg = build_cfg(scorer=scorer, extra_cores=new_cores, core_seed_file=core_sf)
            b["extra_cores"] = cfg["extra_cores"]
            b["constraints"]["seeds"] = cfg["seeds"]
            if goal.get("allowed_cores"):
                goal["allowed_cores"] = list(dict.fromkeys(list(goal["allowed_cores"]) + list(expanded_cores)))
            if new_goal.get("allowed_cores"):
                new_goal["allowed_cores"] = list(dict.fromkeys(list(new_goal["allowed_cores"]) + list(expanded_cores)))
        decision = {
            "action": "EXPAND_CORES" if expanded_cores else ("RECONFIGURE" if patch else "SEARCH"),
            "rationale": prop.get("why") or "⑤ 没提改动，保持配置继续出货",
            "params": {"cores": expanded_cores} if expanded_cores else (patch or {"mode": cfg["mode"]}),
            "expected_outcome": prop.get("note") or "fitness 分布上移",
            "config_diff": decisions_apply.diff(goal, new_goal),
            "goal_after": new_goal,
        }
        B.record(b, decision, {"best": round(best, 4), "n": len(rows), "top1": top1_now,
                               "mae": dft_mae,
                               "dft_offset": (r.get("validate") or {}).get("offset"),
                               "n_dft": (r.get("validate") or {}).get("n", 0),
                               "stages": {k: v for k, v in r["stages"].items()}
                               if isinstance(r.get("stages"), dict) else {}})
        if r.get("validate") and r["validate"].get("offset") is not None:
            b["dft_offset_eV"] = r["validate"]["offset"]
            b["dft_basis"] = r["validate"].get("basis")
        if r.get("validate") and r["validate"].get("rows"):
            n_add = dft_ledger.append(r["validate"]["rows"], campaign=cid,
                                      round_id=f"r{i}", basis=dft_basis)
            b["dft_ledger_n"] = (b.get("dft_ledger_n") or 0) + n_add
        if r.get("validate") and r["validate"].get("n_sent"):
            B.spend(b, "dft_jobs_left", r["validate"]["n_sent"])
        if patch:
            goal = new_goal
            (bdir / f"goal_r{i}.json").write_text(
                json.dumps(goal, ensure_ascii=False, indent=2), encoding="utf-8")
            S.save_goal(goal, bdir / "goal_latest.json")
        B.spend(b, "iterations_left", 1)

        # ---- playbook：config_patch / expand_cores 挂起到下一轮用真实生效后的结果结算 ----
        if prop.get("kind") in ("config_patch", "expand_cores"):
            b["pending_exp"] = {
                "round": i,
                "action": decision["action"],
                "patch": decision["config_diff"] or decision["params"],
                "trigger": {"rule": prop.get("rule"), "why": prop.get("why"),
                            "n": len(rows), "top1": top1_now},
                "best_before": round(best, 4),
                "top1_before": top1_now,
                "takeaway": (prop.get("note") or decision["rationale"])[:160],
            }
        else:
            verdict = "blocked" if prop.get("kind") in ("blocked", "escalate") else "noop"
            B.add_experience(b, {
                "action": decision["action"],
                "patch": decision["config_diff"],
                "trigger": {"rule": prop.get("rule"), "why": prop.get("why"),
                            "n": len(rows), "top1": top1_now},
                "outcome": {"best_after": round(best, 4), "top1_after": top1_now,
                            "dft_mae": dft_mae},
                "verdict": verdict,
                "takeaway": (prop.get("note") or decision["rationale"])[:160],
            })
        B.save(b, bpath)

        row = {"round": i, "n": len(rows), "best": round(best, 4),
               "patch": decision["config_diff"] or "（无）",
               "why": decision["rationale"],
               "dft_mae": dft_mae,
               "dft_n": (r.get("validate") or {}).get("n", 0),
               "top1": top1_now,
               "s": round(time.time() - t0, 0)}
        ledger.append(row)
        if verbose:
            print(f"\n[R{i}] {row['n']} 个  最好 {row['best']}  ({row['s']}s)")
            print(f"     top1: {row['top1']}")
            print(f"     ⑤: {row['why']}")
            print(f"     patch: {json.dumps(row['patch'], ensure_ascii=False)}")
            if row["dft_n"]:
                v = r["validate"]
                print(f"     ⑥ DFT: {row['dft_n']} 个  MAE {v['mae']} eV  "
                      f"offset(DFT−FT) {v['offset']:+} eV  basis {v.get('basis')}")
                for x in (v.get("rows") or []):
                    print(f"        FT {x['ft']:>8.3f}  DFT {x['dft']:>8.3f}  "
                          f"Δ {x['delta']:+.3f}  {x['subs']} @{x['site']}")

    (bdir / "ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    return {"ledger": ledger, "board": str(bpath)}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--start", default="goal_start.json")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--cid", default="c1")
    ap.add_argument("--source", default=None, choices=(None, "etkdg", "xtb"),
                    help="偶极口径；不传则用 goal 里的 dipole_source")
    ap.add_argument("--llm", default="none", choices=("none", "file", "openai", "cmd"))
    ap.add_argument("--model", help="openai backend 的模型名")
    ap.add_argument("--cmd", help="cmd backend 的命令行")
    ap.add_argument("--api-path", help="file backend 的 verdict JSON 路径")
    ap.add_argument("--key", help="openai backend 的 API key（也可用环境变量）")
    ap.add_argument("--base-url", help="openai 兼容端点，如 https://api.openai.com/v1")
    ap.add_argument("--validate", type=int, default=0,
                    help="本轮送 G16 验证几个（0 = 不验证）")
    ap.add_argument("--dft-basis", default="def2svp",
                    choices=("def2svp", "631gd", "631gdp", "6311gdp", "def2tzvp"))
    ap.add_argument("--grow-limit", action="store_true",
                    help="每轮把枚举上限翻倍（不翻倍每轮生成的是同一批分子）")
    ap.add_argument("--validate-strategy", default="strat", choices=("strat", "top"))
    ap.add_argument("--scorer", default="local", choices=("ft", "local", "auto"),
                    help="预测器后端（默认 local = 本机 3050 GPU + xTB 几何）")
    ap.add_argument("--resume", action="store_true",
                    help="从已有 boards/<cid>/board.json 断点续跑")
    ap.add_argument("--cores", default="",
                    help="额外扩核列表（逗号分隔，如 phenothiazine,phenoxazine，或 all）")
    a = ap.parse_args()

    import core_registry as _CR
    extra_cores = (list(_CR.EXTRA_CORES) if a.cores.strip().lower() == "all"
                   else [x.strip() for x in a.cores.split(",") if x.strip()])

    kw = {}
    if a.model:
        kw["model"] = a.model
    if a.cmd:
        kw["cmd"] = a.cmd
    if a.api_path:
        kw["path"] = a.api_path
    if a.key:
        kw["key"] = a.key
    if a.base_url:
        kw["base_url"] = a.base_url
    out = run(a.rounds, a.start, a.limit, a.llm, kw, a.cid, a.source,
              validate=a.validate, dft_basis=a.dft_basis,
              grow_limit=a.grow_limit, validate_strategy=a.validate_strategy,
              scorer=a.scorer, resume=a.resume, extra_cores=extra_cores)
    print(f"\nboard -> {out['board']}")
