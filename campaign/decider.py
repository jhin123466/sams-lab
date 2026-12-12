"""decider.py — 一轮 campaign 的五个阶段（v0，2026-12-09）

    ① generate  核 + 取代基库 + 拼接        -> 候选 SMILES
    ② filter    11 条化学硬规则              -> 合格 SMILES（agent 不能改规则）
    ③ screen    LLM 做 SAMs 专家筛（可选知识库）-> keep / drop + 理由
    ④ score     HOMO / 偶极 / SA / MW / novelty -> 带分量的行 + fitness
    ⑤ feedback  LLM 看统计 -> 凝练核与取代方案、改参数 -> config diff

约定（沿用项目里 skill 的写法）：
- 每个阶段是 `f(输入) -> dict`，不 print、不读全局状态，`error` 字段说明失败原因。
- 串联和记账只在 `run_round()` 里；它返回一张阶段表，方便 agent 和人看同一件事。
- ③⑤ 是 LLM 位。v0 给的是**占位实现**（③ 全 keep、⑤ 走规则），接口先定死。

    python decider.py --limit 200            # 跑到 score 需要 liu
    python decider.py --limit 200 --no-score # 只跑 ①→③
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent / "skills"
PROMPTS = HERE / "prompts"


def _use(mod: str) -> None:
    p = str(SKILLS / mod)
    if p not in sys.path:
        sys.path.insert(0, p)


def _num(v, default=float("nan")):
    """decider 自己的一份，别依赖 score 的内部函数（之前因此报过 NameError）。"""
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if out == out and abs(out) != float("inf") else default


# ------------------------------------------------------------------ ① 生成

def stage_generate(learn_source, extra=None, seeds=(), mode="pairs",
                   per_core_budget=None, limit: int = 200000) -> dict:
    """核 + 取代基库 → 拼接。这里的「取代基库」就是 learn_source 学出来的白名单。

    先不过滤：过滤是 ②，要能单独看到「生成多少 / 滤掉多少」。
    """
    _use("janus-generate")
    from janus_generate import pool, whitelist

    wl, why = whitelist(learn_source, extra)
    t0 = time.time()
    smis, err = pool(learn_source, extra, seeds=seeds, mode=mode,
                     per_core_budget=per_core_budget, limit=limit, apply_filter=False)
    return {"smiles": smis or [], "error": err, "seconds": round(time.time() - t0, 1),
            "whitelist": wl, "whitelist_error": why,
            "mode": mode, "per_core_budget": per_core_budget}


# ------------------------------------------------------------------ ② 过滤

def stage_filter(smiles: list, learn_source, extra=None) -> dict:
    """硬规则过滤。规则本体在 janusfc.filter，**这里不重写、不调参**。"""
    _use("janus-generate")
    import janus_generate as JG

    JG._ensure_janusfc()
    from janusfc.filter import make_core_family_filter

    try:
        filt, subs, chains = make_core_family_filter(
            str(learn_source), extra_smiles_file=extra, verbose=False)
    except Exception as exc:                                # noqa: BLE001
        return {"kept": [], "n_in": len(smiles), "n_kept": 0, "error": f"FILTER_BUILD: {exc}"}

    t0 = time.time()
    import core_registry as CR
    kept = [s for s in smiles if filt(s) and not CR.has_nonaromatic_alkene(s)]
    return {"kept": kept, "n_in": len(smiles), "n_kept": len(kept),
            "drop_rate": round(1 - len(kept) / max(len(smiles), 1), 3),
            "n_subs": len(subs), "n_chains": len(chains),
            "seconds": round(time.time() - t0, 1), "error": None}


# ------------------------------------------------------------------ ③ LLM 筛

VERDICTS = ("keep", "drop")
REASON_CODES = ("OK", "NO_ANCHOR", "ODD_SUBSTITUENT", "TOO_BULKY",
                "UNSTABLE", "SYNTH_HARD", "DUPLICATE_SPACE", "OTHER")


def attach_parts(smiles: list) -> list:
    """用 split_core 把 SMILES 拆成 LLM 能读的字段（核 / 链 / 取代基 / 位点）。

    **取代基和链只出名字，不出 SMILES。** 名字从 fragments.py 的权威表查
    （名字 ↔ 结构一一对应，结构由 RDKit 定）。查不到就写 `unknown:{marker}`,
    并把整行标 parts_error —— 宁可疑不可静默。

    拆不开的分子**保留但标 parts_error**：LLM 看完整 SMILES 也能判断，
    直接丢掉等于让拆解失败的分子静默消失。
    """
    _use("split-core")
    from split_core import split
    import fragments as F

    def _nm(frag):
        n = F.name_of(frag)
        return n if n else f"unknown:{frag[:24]}"

    out = []
    for s in smiles:
        parts, why = split(s)
        if parts is None:
            out.append({"smiles": s, "core": None, "chain": None, "subs": None,
                        "sites": None, "parts_error": why})
            continue
        raw = parts.get("ring_subs") or []
        if isinstance(raw, dict):
            raw = [raw]
        subs = []
        for item in raw:
            if isinstance(item, dict):
                for site, markers in item.items():
                    mk = markers if isinstance(markers, list) else [markers]
                    subs.append({"site": site, "subs": [_nm(m) for m in mk]})
            else:
                subs.append({"site": None, "subs": [_nm(item)]})
        chain = parts.get("chain")
        bad = any("unknown:" in x for blk in subs for x in blk["subs"])
        out.append({"smiles": s, "core": parts.get("core"),
                    "chain": _nm(chain) if chain else None,
                    "subs": subs, "sites": parts.get("sites"),
                    "parts_error": "UNKNOWN_FRAGMENT" if bad else None})
    return out


def validate_screen(raw, expected_smiles: list) -> tuple:
    """把 LLM 的返回逐条对齐、逐字段校验。返回 (rows, report)。

    LLM 会四种出错方式：少返回几个、改写 SMILES、给不存在的 verdict、
    返回带 ```json 的一大段文字。直接信它 = 静默丢分子，所以这里逐条对账：
    对不上的 SMILES 不算数，缺的按 keep 兜底。
    """
    report = {"n_returned": 0, "n_unknown": 0, "n_bad_verdict": 0, "n_missing": 0}
    want = set(expected_smiles)
    rows = []
    for item in raw or []:
        if not isinstance(item, dict):
            report["n_unknown"] += 1
            continue
        smi = item.get("smiles")
        if smi not in want:
            report["n_unknown"] += 1
            continue
        verdict = item.get("verdict")
        if verdict not in VERDICTS:
            report["n_bad_verdict"] += 1
            verdict = "keep"
        code = item.get("reason_code")
        rows.append({"smiles": smi, "verdict": verdict,
                     "reason_code": code if code in REASON_CODES else "OTHER",
                     "confidence": item.get("confidence"),
                     "note": str(item.get("note") or "")[:60]})
    report["n_returned"] = len(rows)
    got = {r["smiles"] for r in rows}
    for s in expected_smiles:
        if s not in got:
            rows.append({"smiles": s, "verdict": "keep", "reason_code": "OTHER",
                         "confidence": None, "note": "LLM_MISSING"})
            report["n_missing"] += 1
    return rows, report


def stage_screen(candidates: list, prompt: str | None = None,
                 raw=None, backend: str = "none", policy: dict | None = None,
                 knowledge: str = "", **llm_kw) -> dict:
    """LLM 专家筛。三种入口，优先级：raw > backend > 占位。

    raw      已经拿到的 items（人写的 / 缓存回放的）
    backend  交给 llm.py 去调（none/file/openai/cmd）
    """
    import llm as LLM

    cands = attach_parts(candidates) if candidates and isinstance(candidates[0], str) else candidates
    ptxt = ""
    if prompt:
        ptxt = Path(prompt).read_text(encoding="utf-8") if Path(prompt).is_file() else prompt
        ptxt = ptxt.replace("{{KNOWLEDGE}}", knowledge.strip() if knowledge else "（无外部知识库片段）")

    if raw is None and backend != "none":
        res = LLM.screen(cands, prompt=ptxt, backend=backend, **llm_kw)
        raw = res["items"]
        note = f"backend={backend} batches={res['batches']}"
    elif raw is None:
        rows = [{"smiles": c["smiles"], "verdict": "pending", "reason_code": "OK",
                 "confidence": None} for c in cands]
        return {"rows": rows, "candidates": cands, "report": None,
                "n_in": len(cands), "n_kept": len(cands), "prompt": prompt,
                "implemented": False, "note": "占位：没调 LLM（backend=none）"}
    else:
        note = "raw"

    rows, report = validate_screen(raw, [c["smiles"] for c in cands])

    # 策略门：模型说 keep 不代表真留——置信度/理由不达标就转 drop。
    # confidence 为空的行（LLM 没返回/解析失败兑底）**不按门砍**，否则变成静默丢分子。
    gate = policy or {}
    if gate:
        lo = float(gate.get("min_confidence", 0))
        codes = set(gate.get("keep_codes") or [])
        n_gated = 0
        for r in rows:
            if r["verdict"] != "keep" or r.get("confidence") is None:
                continue
            bad_conf = float(r["confidence"]) < lo
            bad_code = bool(codes) and r.get("reason_code") not in codes
            if bad_conf or bad_code:
                r["verdict"] = "drop"
                r["note"] = (str(r.get("note") or "") + " | below_policy")[:80]
                n_gated += 1
        report["n_gated"] = n_gated

    kept = [r for r in rows if r["verdict"] in ("keep", "pending")]
    return {"rows": rows, "candidates": cands, "report": report,
            "n_in": len(cands), "n_kept": len(kept), "prompt": prompt,
            "implemented": True, "note": note}


# ------------------------------------------------------------------ ④ 打分

def stage_score(smiles: list, goal: dict, tag: str = "r0", xtb_top: int = 0,
                source: str | None = None, conf: dict | None = None,
                backend: str = "local") -> dict:
    """走 score.py：物理量在 liu，fitness 在本地 goal.json。

    打分前先把**结构因子**（位点 / 裸卤素 / 体积）贴到行上——它们不靠模型，
    只靠 split_core + fragments，所以跟物理量一起进连乘。
    """
    import score as S
    import structural as ST

    t0 = time.time()
    rows = S.score(smiles, goal=goal, tag=tag, backend=backend)
    terms = goal.get("structural") or {}
    n_bad = 0
    for r in rows:
        if r.get("error"):
            continue
        ann = ST.annotate(r["smiles"])
        if not ann.get("ok"):
            n_bad += 1
        if conf:
            ann["confidence"] = conf.get(r["smiles"])
        r.update(ST.factors(ann, terms))
        r["site"] = ann.get("site")
        r["subs_named"] = ",".join(ann.get("subs") or [])
    info = {}
    if xtb_top:
        info = S.add_xtb_dipole(rows, top=xtb_top)
    src = source or goal.get("dipole_source")
    S.compose(rows, goal, src)
    return {"rows": rows, "health": S.health(rows, goal, src),
            "xtb": info, "source": src, "n_ann_failed": n_bad,
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ ④' 真值验证

def _kind(subs: str) -> str:
    """粗分族：芳基 / 裸卤素 / 小基团 / 杂原子基。用于分层抽样。"""
    s = (subs or "").split(",")[0].strip()
    if s.startswith(("Ph", "Th", "Cz", "N(Tol", "Fu", "Py")):
        return "aryl"
    if s in ("F", "Cl", "Br", "I"):
        return "halo"
    if s in ("Me", "tBu", "Et"):
        return "alkyl"
    return "hetero"


def _pick_strat(cand: list, n: int) -> list:
    """按 (位点 × 族) 轮流取，每格最多一个，保证覆盖面而不是全取最高分。"""
    groups = {}
    for r in cand:
        key = (r.get("site"), _kind(r.get("subs_named")))
        groups.setdefault(key, []).append(r)
    for g in groups.values():
        g.sort(key=lambda x: -_num(x.get("fitness"), -1))
    picks, i = [], 0
    while len(picks) < n and any(len(g) > i for g in groups.values()):
        for _k, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
            if len(g) > i and len(picks) < n:
                picks.append(g[i])
        i += 1
    return picks


def stage_validate(rows: list, n: int = 5, basis: str = "def2svp",
                   only_in_band: bool = True, workers: int = 5,
                   strategy: str = "strat", dft_budget: int | None = None) -> dict:
    """挑 top-N 送 G16，把 `dft_homo_eV` 写回行，并算 FT 预测 vs DFT 的偏差。

    选谁：偶极在带内（f_dip=1.0）优先，其次 fitness 高的，跳过已验证的。
    写回：`dft_homo_eV / dft_dipole_D / validated=True`（STICKY，重算不被覆盖）。
    """
    import g16

    if dft_budget is not None:
        if dft_budget <= 0:
            return {"n": 0, "rows": [], "mae": None, "offset": None, "error": None,
                    "n_sent": 0, "note": "DFT 预算已耗尽（dft_jobs_left <= 0）"}
        n = min(n, dft_budget)

    cand = [r for r in rows if not r.get("error") and not r.get("dft_homo_eV")]
    # 已经进过台账的（smiles, basis）不再送算——否则每轮都验同一批，白花机时
    try:
        import dft_ledger
        done = {(x["smiles"], x["basis"]) for x in dft_ledger._read()}
    except Exception:                                  # noqa: BLE001
        done = set()
    cand = [r for r in cand if (r.get("smiles"), basis) not in done]
    if only_in_band:
        band = [r for r in cand if _num(r.get("f_dip"), 0.0) >= 1.0 - 1e-9]
        cand = band or cand
    cand.sort(key=lambda r: -_num(r.get("fitness"), -1))
    picks = _pick_strat(cand, n) if strategy == "strat" else cand[:n]
    if not picks:
        return {"n": 0, "rows": [], "mae": None, "offset": None, "error": None,
                "note": "没有可验证的候选"}

    t0 = time.time()
    got, errs = g16.homo_batch([r["smiles"] for r in picks], basis=basis,
                               workers=min(len(picks), workers))
    fatal = (errs or {}).get("_fatal")
    failures = [{"smiles": s, "reason": r} for s, r in (errs or {}).items()
                if not s.startswith("_")]
    if fatal or not got:
        return {"n": 0, "rows": [], "mae": None, "offset": None, "basis": basis,
                "error": fatal or "ALL_FAILED", "failures": failures,
                "n_failed": len(failures), "seconds": round(time.time() - t0, 1)}

    by_smi = {g["smiles"]: g for g in got}
    diffs, out = [], []
    for r in picks:
        g = by_smi.get(r["smiles"])
        if not g:
            continue
        r["dft_homo_eV"] = g["HOMO_eV"]
        r["dft_dipole_D"] = g.get("dipole_D")
        r["dft_basis"] = basis
        r["validated"] = True
        ft = _num(r.get("HOMO_eV"))
        d = g["HOMO_eV"] - ft if ft == ft else None      # NaN 检查
        if d is not None:
            diffs.append(d)
        out.append({"smiles": r["smiles"], "ft": ft, "dft": g["HOMO_eV"],
                    "delta": None if d is None else round(d, 4),
                    "dipole": g.get("dipole_D"),
                    "core": r.get("core"), "chain": r.get("chain"),
                    "site": r.get("site"), "subs": r.get("subs_named")})

    mae = round(sum(abs(x) for x in diffs) / len(diffs), 4) if diffs else None
    off = round(sum(diffs) / len(diffs), 4) if diffs else None
    return {"n": len(out), "rows": out, "mae": mae, "offset": off,
            "basis": basis, "error": None, "seconds": round(time.time() - t0, 1),
            "strategy": strategy, "failures": failures, "n_failed": len(failures),
            "n_sent": len(picks)}


# ------------------------------------------------------------------ ⑤ LLM 反馈

def stage_feedback(health: dict, goal: dict, rows: list | None = None,
                   top_n: int = 12, playbook: list | None = None,
                   model_version: str | None = None,
                   core_conc: dict | None = None, stalled: bool = False,
                   available_cores: list | None = None,
                   last_dft: dict | None = None,
                   llm_backend: str = "none", **llm_kw) -> dict:
    """看统计 + 查经验 → 提改动。**每条提案带 rule id，供 playbook 精确召回。**

    当 `llm_backend != 'none'` 时，先走 LLM 反思（消费 health/DFT/OOD/playbook），
    产出经 `validate_patch` 与硬边界校验；不合法或调用失败时安全回退规则引擎。
    """
    import decide as D
    import llm as LLM

    book = playbook or []
    n_ok = max(health.get("n_ok", 0), 1)
    if health.get("n_ok", 0) == 0:
        return {"kind": "none", "rule": "empty_pool", "patch": {}, "why": "-",
                "note": "本轮没有分子通过（池子空），不根据空池子改参数"}

    def _seen(rule: str):
        hits = [e for e in book
                if (e.get("trigger") or {}).get("rule") == rule
                and (model_version is None or e.get("model_version") == model_version)]
        return hits[-1] if hits else None

    if llm_backend not in ("none", "file"):
        fp_prompt = PROMPTS / "feedback.md"
        ptxt = fp_prompt.read_text(encoding="utf-8") if fp_prompt.is_file() else ""
        ctx = {
            "goal": {k: v for k, v in goal.items() if not k.startswith("_")},
            "health": health,
            "core_concentration": core_conc or {},
            "last_dft": last_dft or {},
            "stalled": stalled,
            "available_cores": list(available_cores or []),
            "playbook": book[-6:],
            "allowed_bounds": {
                "numeric": D.ALLOWED,
                "enum": D.ENUM_KEYS,
                "structural": D.STRUCT_KEYS,
            },
        }
        try:
            import ref_kb
            cores_seen = list((core_conc or {}).get("counts", {}).keys())
            ctx["ref_kb"] = ref_kb.knowledge_for_cores(cores_seen, top_k=2)
        except Exception:                             # noqa: BLE001
            pass
        res = LLM.reflect(ctx, prompt=ptxt, backend=llm_backend, **llm_kw)
        item = res.get("item")
        if item and item.get("kind") in ("config_patch", "expand_cores", "none", "escalate"):
            kind = item["kind"]
            rule = str(item.get("rule") or f"llm_{kind}")
            prev = _seen(rule)
            if not (prev and prev.get("verdict") == "no_effect" and kind == "config_patch"):
                if kind == "config_patch":
                    patch = item.get("patch") or {}
                    try:
                        if not isinstance(patch, dict) or not patch:
                            raise ValueError("config_patch 的 patch 为空")
                        D.validate_patch(patch)
                        return {"kind": "config_patch", "rule": rule, "patch": patch,
                                "why": str(item.get("why") or "LLM 反思调参")[:80],
                                "note": str(item.get("note") or "")[:80],
                                "source": f"llm:{llm_backend}"}
                    except Exception as exc:  # noqa: BLE001
                        res["error"] = f"PATCH_REJECTED: {exc}"
                elif kind == "expand_cores":
                    avail_set = set(available_cores or [])
                    cores = [c for c in (item.get("cores") or []) if c in avail_set]
                    if cores:
                        return {"kind": "expand_cores", "rule": rule, "patch": {}, "cores": cores,
                                "why": str(item.get("why") or "LLM 反思扩核")[:80],
                                "note": str(item.get("note") or "")[:80],
                                "source": f"llm:{llm_backend}"}
                    res["error"] = "EXPAND_CORES_EMPTY"
                else:
                    return {"kind": kind, "rule": rule, "patch": {},
                            "why": str(item.get("why") or "-")[:80],
                            "note": str(item.get("note") or "")[:80],
                            "source": f"llm:{llm_backend}"}
        fallback_note = res.get("error") or "LLM_FALLBACK"
    else:
        fallback_note = None

    def _skip_or_none(rule: str) -> dict | None:
        prev = _seen(rule)
        if prev and prev.get("verdict") == "no_effect":
            return {"kind": "none", "rule": rule, "patch": {},
                    "why": f"rule {rule} 在本模型下已试过且无效（{prev['id']}）",
                    "note": f"上一轮同样动作没改变排序，跳过：{prev.get('takeaway', '')[:60]}"}
        return None

    in_band = health.get("dipole_in_band_n", 0) / n_ok
    fit50 = (health.get("fitness_p10_p50_p90") or [None, None, None])[1]
    top = (rows or [])[:top_n]
    site27 = sum(1 for r in top if r.get("site") == "2/7") / max(len(top), 1)

    # ① 偶极带内率太低
    if in_band < 0.35:
        prev = _seen("dipole_inband_low")
        if prev and prev.get("verdict") == "blocked":
            return {"kind": "escalate", "rule": "dipole_inband_low", "patch": {},
                    "why": f"偶极带内率 {in_band:.0%}，上轮扩窗也没解决（{prev['id']}）",
                    "note": "建议：扩取代基库（极性基）或换偶极口径，而不是继续扩窗"}
        skip = _skip_or_none("dipole_inband_low")
        if skip:
            return skip
        lo, hi = goal.get("dipole_window", [2.5, 3.5])
        patch = {"dipole_window": [D._clamp(lo - 0.25, "dipole_window"),
                                  D._clamp(hi + 0.25, "dipole_window")]}
        return {"kind": "config_patch", "rule": "dipole_inband_low", "patch": patch,
                "why": f"偶极带内率 {in_band:.0%} < 35%",
                "note": f"扩窗到 [{patch['dipole_window'][0]}, {patch['dipole_window'][1]}]"}

    # ② 整体物理达标率太低：温和放宽偏浅侧容忍宽度（不放松深于 VBM 的势垒惩罚）
    cur_sh = float(goal.get("homo_sigma_shallow", 0.30))
    if fit50 is not None and fit50 < 0.10 and cur_sh < 0.50:
        skip = _skip_or_none("fitness_p50_low")
        if skip:
            return skip
        patch = {"homo_sigma_shallow": D._clamp(cur_sh * 1.25, "homo_sigma_shallow")}
        return {"kind": "config_patch", "rule": "fitness_p50_low", "patch": patch,
                "why": f"整体评分中位数 {fit50:.3f} < 0.10",
                "note": f"温和放宽偏浅侧 homo_sigma_shallow → {patch['homo_sigma_shallow']}"}

    # ④ 单核塌缩警告（来自 decide.py 护栏）
    if (core_conc or {}).get("warning"):
        if available_cores:
            pick = list(available_cores[:2])
            return {"kind": "expand_cores", "rule": "core_collapse", "patch": {},
                    "cores": pick,
                    "why": f"{core_conc.get('top_core')} 占 {core_conc.get('top_share'):.0%} > 60%，搜索空间在塌",
                    "note": f"自动扩展新核: {', '.join(pick)}"}
        prev = _seen("core_collapse")
        kind = "blocked" if not prev or prev.get("verdict") != "blocked" else "escalate"
        return {"kind": kind, "rule": "core_collapse", "patch": {},
                "why": f"{core_conc.get('top_core')} 占 {core_conc.get('top_share'):.0%} > 60%，搜索空间在塌",
                "note": "建议扩种子或换核（agent 不自己造核）"}

    # ⑤ 连续停滞（来自 decide.py 护栏）
    if stalled:
        if available_cores:
            pick = list(available_cores[:2])
            return {"kind": "expand_cores", "rule": "search_stalled", "patch": {},
                    "cores": pick,
                    "why": "连续多轮最优 fitness 无提升，当前核空间已挖尽",
                    "note": f"自动扩展新核: {', '.join(pick)}"}
        return {"kind": "escalate", "rule": "search_stalled", "patch": {},
                "why": "连续多轮最优 fitness 无提升，当前封闭空间已挖尽",
                "note": "建议切 GA 越界探测或扩充取代基/核种子库"}

    return {"kind": "none", "rule": "no_trigger", "patch": {}, "why": "-",
            "note": (f"规则兜底({fallback_note})：" if fallback_note else "") + "五条诊断都没触发"}


# ------------------------------------------------------------------ 串联

def load_keep(paths) -> set:
    """从 ③ 的产出（screen_*.json）收集 keep 的 SMILES。给 ④ 当白名单用。"""
    keep = set()
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        for r in d.get("rows", []):
            if r.get("verdict") == "keep" and r.get("smiles"):
                keep.add(r["smiles"])
    return keep


def run_round(cfg: dict, goal: dict, limit: int = 200, no_score: bool = False,
               xtb_top: int = 0, source: str | None = None,
               keep: set | None = None, conf: dict | None = None,
               llm_backend: str = "none", validate: int = 0,
               dft_basis: str = "def2svp", playbook: list | None = None,
               model_version: str | None = None, dft_budget: int | None = None,
               stalled: bool = False, last_dft: dict | None = None, **llm_kw) -> dict:
    """跑一轮，返回阶段表。`limit` 为过滤后目标出货数（自动增量枚举直到达标或穷尽）。"""
    import board as B

    t0 = time.time()
    out = {}

    # ① generate + ② filter：确保所有启用母核均能分到配额，随后按母核轮转均匀采样
    n_cores = max(2, 2 + len(cfg.get("extra_cores") or []))
    pcb = cfg.get("per_core_budget") or (max(12, limit // n_cores + 6) if limit > 0 else None)
    raw_limit = max(limit * 6, n_cores * (pcb or 20)) if limit > 0 else 0
    g, f = {"smiles": [], "error": None, "seconds": 0.0, "whitelist": None}, {"kept": [], "n_kept": 0, "drop_rate": 0.0, "error": None}
    attempts, prev_raw_n = 0, -1
    for _ in range(5):
        attempts += 1
        g = stage_generate(cfg["learn_source"], cfg.get("extra"), cfg.get("seeds", ()),
                           mode=cfg.get("mode", "pairs"),
                           per_core_budget=pcb, limit=raw_limit)
        f = stage_filter(g["smiles"], cfg["learn_source"], cfg.get("extra"))
        if f["error"] or (limit > 0 and len(f["kept"]) >= limit) or len(g["smiles"]) <= prev_raw_n:
            break
        prev_raw_n = len(g["smiles"])
        raw_limit *= 2
        if pcb:
            pcb *= 2

    kept = f["kept"]
    if limit > 0 and len(kept) > limit:
        by_core: dict[str, list[str]] = {}
        for s in kept:
            by_core.setdefault(B.core_of(s), []).append(s)
        buckets = list(by_core.values())
        kept_final = []
        idx = 0
        while len(kept_final) < limit and any(idx < len(bk) for bk in buckets):
            for bk in buckets:
                if idx < len(bk):
                    kept_final.append(bk[idx])
                    if len(kept_final) >= limit:
                        break
            idx += 1
    else:
        kept_final = kept
    out["① generate"] = {"n": len(g["smiles"]), "raw_limit": raw_limit, "attempts": attempts,
                         "error": g["error"], "s": g["seconds"],
                         "whitelist": {k: g["whitelist"][k] for k in
                                       ("n_substituents", "n_chains", "n_learn_mols")
                                       if g["whitelist"]} if g["whitelist"] else None}
    out["② filter"] = {"n": len(kept_final), "n_filtered": f["n_kept"],
                       "drop_rate": f.get("drop_rate"), "error": f["error"]}
    print(f"  [{cfg.get('tag', 'r')}] ①② 生成+过滤完成: {len(kept_final)} 个 (原始 {len(g['smiles'])})",
          file=sys.stderr, flush=True)

    kb_txt = ""
    try:
        import ref_kb
        kb_cores = ["carbazole", "benzofurocarbazole"] + list(cfg.get("extra_cores") or [])
        kb_txt = ref_kb.knowledge_for_cores(kb_cores, top_k=3)
    except Exception:                                 # noqa: BLE001
        pass

    sc = stage_screen(kept_final, prompt=str(PROMPTS / "screen.md") if (PROMPTS / "screen.md").is_file() else None,
                      backend=llm_backend, policy=goal.get("screen"), knowledge=kb_txt, **llm_kw)
    print(f"  [{cfg.get('tag', 'r')}] ③ screen({llm_backend}) 完成: 保留 {sc['n_kept']}/{sc['n_in']}",
          file=sys.stderr, flush=True)
    to_score = [r["smiles"] for r in sc["rows"] if r["verdict"] in ("keep", "pending")]
    n_screen_keep = len(to_score)
    if keep:
        to_score = [s for s in to_score if s in keep]
        n_screen_keep = len(to_score)
    if conf is None:
        conf = {r["smiles"]: r["confidence"] for r in sc["rows"]
                if r.get("smiles") and r.get("confidence") is not None} or None
    out["③ screen"] = {"n": sc["n_kept"], "kept_by_llm": n_screen_keep,
                       "n_parse_fail": sum(1 for r in sc["rows"] if r.get("note") == "LLM_PARSE_FAIL"),
                       "implemented": sc["implemented"]}

    if no_score:
        out["④ score"] = {"skipped": True}
        return {"stages": out, "rows": [], "proposal": None,
                "seconds": round(time.time() - t0, 1)}

    sr = stage_score(to_score, goal, tag=cfg.get("tag", "r0"),
                     xtb_top=xtb_top, source=source, conf=conf,
                     backend=cfg.get("scorer", "local"))
    print(f"  [{cfg.get('tag', 'r')}] ④ score 完成: {sr['health']['n_ok']} 个 ({sr['seconds']}s)",
          file=sys.stderr, flush=True)
    out["④ score"] = {"n": sr["health"]["n_ok"], "source": sr["source"],
                      "zero": sr["health"].get("fitness_zero_reasons"),
                      "fitness_p50": sr["health"].get("fitness_p10_p50_p90"),
                      "s": sr["seconds"]}

    core_conc = B.core_stats(sr["rows"]) if sr["rows"] else {}
    fp = stage_feedback(sr["health"], goal, rows=sorted(sr["rows"], key=lambda x: -\
                                                       __import__('score')._num(x.get("fitness"), -1)),
                        playbook=playbook, model_version=model_version,
                        core_conc=core_conc, stalled=stalled,
                        available_cores=cfg.get("available_cores"),
                        last_dft=last_dft, llm_backend=llm_backend, **llm_kw)
    out["⑤ feedback"] = {"kind": fp["kind"], "rule": fp.get("rule"),
                         "patch": fp.get("patch"), "note": fp["note"],
                         "source": fp.get("source", "rule")}

    vres = None
    if validate:
        vres = stage_validate(sr["rows"], n=validate, basis=dft_basis,
                              strategy=cfg.get("validate_strategy", "strat"),
                              dft_budget=dft_budget)
        out["⑥ validate"] = {"n": vres["n"], "mae": vres["mae"], "offset": vres["offset"],
                             "basis": vres.get("basis"), "error": vres.get("error"),
                             "n_failed": vres.get("n_failed", 0), "s": vres.get("seconds"),
                             "note": vres.get("note")}

    return {"stages": out, "rows": sr["rows"], "proposal": fp, "validate": vres,
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ 自检

if __name__ == "__main__":
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(HERE))

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200, help="枚举上限（先小跑）")
    ap.add_argument("--mode", default="pairs")
    ap.add_argument("--no-score", action="store_true", help="只跑 ①→③，不碰 liu")
    ap.add_argument("--xtb-top", type=int, default=0, help="给 top N 补 xTB 偶极")
    ap.add_argument("--selfcheck", action="store_true", help="演示 ③ 的拆解与输出校验")
    ap.add_argument("--source", choices=("xtb", "etkdg"),
                    help="本轮偶极口径（etkdg 只配粗筛）")
    ap.add_argument("--screen", help="③ 的产出（screen_*.json，逗号分隔）-> 当 ④ 的白名单")
    ap.add_argument("--goal", type=Path, default=HERE / "goal.json")
    ap.add_argument("--out-csv", type=Path, help="把本轮打分行落盘，便于画图/复算")
    a = ap.parse_args()

    import score as S

    _use("janus-generate")
    import janus_generate as JG

    cfg = {"learn_source": str(JG.DEFAULT_SEEDS[0]),
           "extra": str(JG.DEFAULT_EXTRA),
           "seeds": [str(p) for p in JG.DEFAULT_SEEDS[1:]],
           "mode": a.mode}
    goal = S.load_goal(a.goal)

    keep = load_keep([p.strip() for p in a.screen.split(",") if p.strip()]) if a.screen else None
    r = run_round(cfg, goal, limit=a.limit, no_score=a.no_score, xtb_top=a.xtb_top,
                  source=a.source, keep=keep)
    print(f"\n一轮五个阶段（limit={a.limit}, mode={a.mode}）")
    for k, v in r["stages"].items():
        print(f"  {k:<12} {v}")
    print(f"  总用时 {r['seconds']}s")
    if a.out_csv and r["rows"]:
        S.write_csv(r["rows"], a.out_csv)
        print(f"  -> {a.out_csv}")
    if r["rows"]:
        import score as S2
        rows = r["rows"]
        print(f"\n  因子分布：HOMO {S2.health(rows, goal, a.source or goal['dipole_source'])['homo_p10_p50_p90']}"
              f"  偶极 {S2.health(rows, goal, a.source or goal['dipole_source'])['dipole_p10_p50_p90']}"
              f"  SA {S2.health(rows, goal, a.source or goal['dipole_source'])['sa_p10_p50_p90']}")
        print(f"\n  {'HOMO':>8} {'dipole':>7} {'SA':>5} {'fit':>7}  最弱因子 / 分子")
        for row in sorted(rows, key=lambda x: -S2._num(x.get("fitness"), -1))[:5]:
            print(f"  {S2._num(row.get('HOMO_eV')):>8.3f} {S2._num(row.get('dipole_D')):>7.2f} "
                  f"{S2._num(row.get('SA')):>5.2f} {S2._num(row.get('fitness'), -1):>7.3f}  "
                  f"{row.get('weakest')}  {row['smiles'][:52]}")

    if a.selfcheck:
        demo = ["O=P(O)(O)CCn1c2ccc(-c3cccc(Cl)c3)cc2c2cc(-c3cccc(Cl)c3)ccc21",
                "CC(C)(C)c1cc2c3cc4oc5ccccc5c4cc3n(CCCCCCP(=O)(O)O)c2cc1C(C)(C)C"]
        print("\n③ 的输入（split_core 拆解）")
        for c in attach_parts(demo):
            print(f"  core={c['core']:<20} chain={str(c['chain'])[:22]:<24} "
                  f"subs={c['subs']} sites={c['sites']} err={c['parts_error']}")

        print("\n输出校验：模拟 LLM 四种出错")
        bad = [
            {"smiles": demo[0], "verdict": "keep", "reason_code": "OK", "confidence": 0.8},
            {"smiles": "完全改写过的SMILES", "verdict": "keep", "reason_code": "OK"},
            {"smiles": demo[1], "verdict": "maybe", "reason_code": "WHATEVER"},
        ]                                    # demo[1] 虽然给了但 verdict 不合法；demo[0] 正常
        rows, rep = validate_screen(bad, demo + ["第三个分子没返回"])
        for k, v in rep.items():
            print(f"  {k:<16} {v}")
        print(f"  兜底后条数 {len(rows)}（输入 3 个，返回 2 个合法 SMILES，其中 1 个 verdict 非法）")
