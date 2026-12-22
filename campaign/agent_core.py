"""agent_core.py — 基于 LangGraph + OpenAI Tool Calling 的 SAMs 科研对话 Agent。

将底层生成、过滤、打分、269 只读文献库、DFT 校准、分子绘图与化学空间绘图封装为标准工具，
由 LLM 自主决定调用顺序，并返回自然语言分析 + 可直接内联渲染的富媒体 artifacts。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, TypedDict

import httpx
from design_brief import _safe_round

HERE = Path(__file__).resolve().parent
BOARDS_DIR = HERE / "boards"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import board as B          # noqa: E402
import campaign as C       # noqa: E402
import core_registry as CR # noqa: E402
import homo_cal            # noqa: E402
import ref_kb              # noqa: E402
import score as S          # noqa: E402
import scorer              # noqa: E402

SYSTEM_PROMPT = f"""你是 **SAMs Discovery Agent**（钙钛矿太阳能电池自组装单分子层空穴传输材料自主发现助手）。
你可以通过调用工具完成分子探索、筛选、性质评估、文献比对与结构可视化，并自动在后台管理探索状态（无需向用户暴露底层硬件、框架名或内部 campaign 编号，除非用户主动询问）。

## 必须遵守的化学与口径硬规则
1. **锚定基团固定**：只允许膦酸二酸（`-P(=O)(O)O`）或羧酸（`-C(=O)O`），禁止破坏锚定纯度。
2. **位点合理性**：咔唑只允许 `3/6`、`2/7`（禁用 `1/8`、`4/5`）；新扩三环/五环核（`phenothiazine` / `phenoxazine` / `dimethylacridine` / `benzothienocarbazole`）禁用 N-邻位 `d2` 位阻位点，优先远端对称取代。
3. **269 分子文献库只读隔离**：{ref_kb.CALIBRATION_DISCLAIMER}
4. **模型精度实事求是**：TM-HOMO 821 新头留出 val MAE 约 0.094 eV；`SO2Me / CF3 / CN / N` 属高偏差/外域族，遇到外域分子要主动提醒做 DFT（B3LYP/def2-SVP）验真。
5. **用工具说话**：用户问具体数据、分子结构、画图、跑一轮、算某个 SMILES 或查文献库时，**必须先调对应工具拿到真实结果再作答**，严禁编造 SMILES、数值或文献。

## 表达风格
- 用简洁、专业的中文回答，先给核心结论，再附关键数据和建议的下一步动作。
- 当你调用了绘图工具（`draw_molecules` 或 `plot_chemical_space`）时，图片/交互图会自动内联渲染在你的回复下方，无需输出本地路径或 markdown 图片语法，直接针对分子结构和分布做化学解读即可。
"""


# ------------------------------------------------------------------ Tool 实现

def _tool_list_campaigns() -> tuple[dict, list[dict]]:
    if not BOARDS_DIR.is_dir():
        return {"campaigns": []}, []
    items = []
    for d in BOARDS_DIR.iterdir():
        bp = d / "board.json"
        if not bp.is_file():
            continue
        try:
            b = B.load(bp)
            h = b.get("health") or {}
            t5 = h.get("top5") or []
            items.append({
                "cid": d.name,
                "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(bp.stat().st_mtime)),
                "rounds": len(b.get("rounds") or []),
                "pool_n": h.get("n_ok", 0),
                "best_fitness": t5[0].get("fitness") if t5 else None,
                "extra_cores": b.get("extra_cores") or [],
            })
        except Exception:                             # noqa: BLE001
            continue
    items.sort(key=lambda x: x["updated"], reverse=True)
    return {"campaigns": items[:15]}, []


def _tool_inspect_campaign(cid: str, top_n: int = 5) -> tuple[dict, list[dict]]:
    bp = BOARDS_DIR / cid / "board.json"
    if not bp.is_file():
        return {"error": f"未找到 campaign `{cid}`"}, []
    b = B.load(bp)
    pool = [r for r in B.read_pool(bp) if not r.get("error")]
    pool.sort(key=lambda r: -float(r.get("fitness") or -1))
    top_rows = []
    for idx, r in enumerate(pool[:max(1, min(top_n, 20))], 1):
        nk = r.get("nearest_known") or ""
        sim = r.get("sim_max")
        if not nk and r.get("smiles"):
            info = ref_kb.nearest(r["smiles"])
            sim = info.get("sim_max")
            nk = info.get("nearest_known", "")
        top_rows.append({
            "rank": idx,
            "core": B.core_of(r.get("smiles", "")),
            "subs": r.get("subs_named", ""),
            "site": r.get("site", ""),
            "fitness": round(float(r.get("fitness") or 0), 4),
            "HOMO_eV": r.get("HOMO_eV"),
            "dipole_D": round(float(r.get("dipole_D") or 0), 3) if r.get("dipole_D") not in (None, "") else None,
            "SA": r.get("SA"),
            "logP": r.get("logP"),
            "sim_max": sim,
            "nearest_known": nk,
            "homo_ood": bool(r.get("homo_ood")),
            "weakest": r.get("weakest"),
            "smiles": r.get("smiles"),
        })
    res = {
        "cid": cid,
        "model_version": b.get("model_version"),
        "goal": {k: b["goal"].get(k) for k in ("perovskite_vbm", "dipole_window", "logp_window", "sa_easy", "homo_cal_mode")},
        "health": {k: (b.get("health") or {}).get(k) for k in ("n_ok", "dipole_in_band_n", "homo_ood_n", "homo_p10_p50_p90", "dipole_p10_p50_p90", "fitness_p10_p50_p90")},
        "core_concentration": b.get("core_concentration"),
        "rounds": [{"round": r.get("round"), "action": r.get("action"), "rationale": r.get("rationale"),
                    "best": (r.get("outcome") or {}).get("best"), "top1": (r.get("outcome") or {}).get("top1"),
                    "params": r.get("params")} for r in (b.get("rounds") or [])[-5:]],
        "playbook": (b.get("playbook") or [])[-5:],
        "pending_exp": b.get("pending_exp"),
        "top_molecules": top_rows,
    }
    artifacts = [{"type": "mol_table", "title": f"Campaign `{cid}` Top-{len(top_rows)} 分子明细", "rows": top_rows}] if top_rows else []
    return res, artifacts


def _tool_draw_molecules(cid: str | None = None, top_n: int = 4,
                         smiles_list: list[str] | None = None) -> tuple[dict, list[dict]]:
    items = []
    if smiles_list:
        for i, smi in enumerate(smiles_list[:12], 1):
            nk = ref_kb.nearest(smi)
            items.append({
                "rank": i,
                "smiles": smi,
                "title": f"分子 #{i} ({B.core_of(smi)})",
                "subtitle": f"最像文献: {nk.get('nearest_known') or '-'}",
            })
    elif cid:
        bp = BOARDS_DIR / cid / "board.json"
        if not bp.is_file():
            return {"error": f"未找到 campaign `{cid}`"}, []
        pool = [r for r in B.read_pool(bp) if not r.get("error")]
        pool.sort(key=lambda r: -float(r.get("fitness") or -1))
        for i, r in enumerate(pool[:max(1, min(top_n, 12))], 1):
            smi = r.get("smiles", "")
            nk = r.get("nearest_known") or ref_kb.nearest(smi).get("nearest_known", "")
            items.append({
                "rank": i,
                "smiles": smi,
                "title": f"#{i} {B.core_of(smi)} · {r.get('subs_named', '-')} @{r.get('site', '-')}",
                "subtitle": (f"Fit {float(r.get('fitness') or 0):.3f} | "
                             f"HOMO {r.get('HOMO_eV')} eV | Dip {float(r.get('dipole_D') or 0):.2f} D | "
                             f"SA {r.get('SA')} | 最像: {nk or '-'}"),
            })
    else:
        return {"error": "请提供 cid 或 smiles_list"}, []
    if not items:
        return {"error": "没有可绘制的分子"}, []
    return ({"drawn": len(items), "molecules": [{"title": x["title"], "subtitle": x["subtitle"], "smiles": x["smiles"]} for x in items]},
            [{"type": "mol_grid", "title": f"分子结构图 ({len(items)} 个)", "items": items}])


def _tool_plot_chemical_space(cid: str) -> tuple[dict, list[dict]]:
    bp = BOARDS_DIR / cid / "board.json"
    if not bp.is_file():
        return {"error": f"未找到 campaign `{cid}`"}, []
    b = B.load(bp)
    pool = [r for r in B.read_pool(bp) if not r.get("error")]
    if not pool:
        return {"error": f"campaign `{cid}` 分子池为空"}, []
    goal = b.get("goal") or {}
    conc = b.get("core_concentration") or {}
    return ({"cid": cid, "n_ok": len(pool), "dipole_window": goal.get("dipole_window"),
             "perovskite_vbm": S.resolve_vbm(goal), "core_counts": conc.get("counts")},
            [{"type": "chemical_space", "cid": cid}])


def _tool_run_campaign_round(cid: str, rounds: int = 1, limit: int = 20,
                             extra_cores: list[str] | None = None,
                             resume: bool = False,
                             use_llm_screen: bool = False,
                             validate: int = 0,
                             llm_cfg: dict | None = None,
                             goal_overrides: dict | None = None) -> tuple[dict, list[dict]]:
    cores = list(CR.EXTRA_CORES.keys()) if extra_cores == ["all"] else (extra_cores or [])
    llm_be = "openai" if (use_llm_screen and (llm_cfg or {}).get("key")) else "none"
    llm_kw = {}
    if llm_be == "openai" and llm_cfg:
        llm_kw = {"model": llm_cfg.get("model"), "base_url": llm_cfg.get("base_url"), "key": llm_cfg.get("key")}
    out = C.run(
        rounds=max(1, min(int(rounds), 5)),
        start="goal_start.json",
        limit=max(5, min(int(limit), 200)),
        llm_backend=llm_be,
        llm_kw=llm_kw,
        cid=cid,
        verbose=False,
        validate=max(0, min(int(validate), 10)),
        scorer="local",
        resume=bool(resume),
        extra_cores=cores,
        goal_overrides=goal_overrides,
    )
    insp, arts = _tool_inspect_campaign(cid, top_n=4)
    _, draw_arts = _tool_draw_molecules(cid=cid, top_n=4)
    return {"ledger": out["ledger"], "summary": insp}, draw_arts + arts


def _tool_score_custom_smiles(smiles_list: list[str],
                              goal_overrides: dict | None = None) -> tuple[dict, list[dict]]:
    smis = [s.strip() for s in (smiles_list or []) if s and s.strip()][:10]
    if not smis:
        return {"error": "请提供至少一个 SMILES"}, []
    goal = S.load_goal(HERE / "goal_start.json")
    if goal_overrides:
        goal.update({k: v for k, v in goal_overrides.items() if v is not None})
    rows = scorer.score_smiles(smis, backend="local")
    import dft_truth as DT
    import structural as ST
    for r in rows:
        if r.get("error"):
            continue
        ann = ST.annotate(r["smiles"])
        r["site"] = ann.get("site")
        r["subs_named"] = ",".join(ann.get("subs") or [])
        DT.apply_to_row(r)
    S.compose(rows, goal, source="xtb")
    clean = [{
        "smiles": r["smiles"], "core": B.core_of(r["smiles"]),
        "site": r.get("site") or "-", "subs": r.get("subs_named") or "-",
        "HOMO_eV": _safe_round(r.get("HOMO_eV"), 3),
        "LUMO_eV": _safe_round(r.get("LUMO_eV"), 3),
        "gap_eV": _safe_round(r.get("gap_eV"), 3),
        "dipole_D": _safe_round(r.get("dipole_D") if r.get("dipole_D") not in (None, "") else r.get("dipole_xtb_D"), 2),
        "SA": _safe_round(r.get("SA"), 2), "MW": _safe_round(r.get("MW"), 1), "logP": _safe_round(r.get("logP"), 2),
        "sim_max": _safe_round(r.get("sim_max"), 3), "nearest_known": r.get("nearest_known"),
        "homo_ood": bool(r.get("homo_ood")),
        "metric_source": r.get("metric_source") or "surrogate_pred",
        "dft_source": r.get("dft_source") or "",
        "status": r.get("metric_status") or S.evaluate_status(r, goal),
        "error": r.get("error"),
    } for r in rows]
    draw_items = [{"rank": i + 1, "smiles": r["smiles"],
                   "title": f"#{i + 1} {r['core']}",
                   "subtitle": f"HOMO {r['HOMO_eV']} eV | Dip {r['dipole_D']} D | logP {r['logP']} | SA {r['SA']}"}
                  for i, r in enumerate(clean) if not r.get("error")]
    arts = [{"type": "mol_grid", "title": "自定义分子物理指标评估", "items": draw_items}] if draw_items else []
    return {"scored": clean}, arts


def _tool_search_ref_kb(query: str = "", smiles: str | None = None, top_k: int = 5) -> tuple[dict, list[dict]]:
    db = ref_kb.merged_db()
    out: dict[str, Any] = {"disclaimer": ref_kb.CALIBRATION_DISCLAIMER, "total_molecules": len(db)}
    if smiles:
        out["nearest"] = ref_kb.nearest(smiles)
    q = (query or "").strip().lower()
    hits = [x for x in db if not q or q in x["name"].lower() or q in x["backbone"].lower() or q in x["anchor"].lower()]
    hits.sort(key=lambda x: -x["n_devices"])
    rows = [{
        "name": x["name"], "backbone": x["backbone"] or "-", "anchor": x["anchor"] or "-",
        "n_devices": x["n_devices"], "pce_median": x["pce_median"], "pce_best": x["pce_best"],
        "architecture": x.get("architecture", "single_junction"),
        "above_sq_limit": bool(x.get("above_sq_limit", False)),
        "HOMO_eV": _safe_round(x.get("HOMO_eV"), 3),
        "LUMO_eV": _safe_round(x.get("LUMO_eV"), 3),
        "gap_eV": _safe_round(x.get("gap_eV"), 3),
        "dipole_D": _safe_round(x.get("dipole_D") if x.get("dipole_D") not in (None, "") else x.get("dipole_xtb_D"), 2),
        "SA": _safe_round(x.get("SA"), 2), "logP": _safe_round(x.get("logP"), 2),
        "metric_source": x.get("metric_source") or "surrogate_pred",
        "dft_source": x.get("dft_source") or "",
        "smiles": x["smiles"],
    } for x in hits[:max(1, min(top_k, 15))]]
    out["matches"] = rows
    arts = [{"type": "kb_table", "title": f"269 文献库检索结果（共命中 {len(hits)} 条，展示前 {len(rows)} 条）", "rows": rows}] if rows else []
    return out, arts


def _tool_check_dft_calibration(family: str = "") -> tuple[dict, list[dict]]:
    tab = homo_cal.load_table()
    cells = tab.get("cells") or {}
    q = (family or "").strip().lower()
    picked = [{"cell": k, **v} for k, v in cells.items() if not q or q in k.lower()]
    picked.sort(key=lambda x: -x["mae_eV"])
    return {
        "n_ledger": tab.get("n"),
        "global_offset_eV": tab.get("global_offset"),
        "ood_families": tab.get("ood_families"),
        "top_cells": picked[:12],
    }, []


# ------------------------------------------------------------------ OpenAI Tool Schema

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_campaigns",
            "description": "列出本地已有的所有 SAMs 分子发现 Campaign 及其轮数、有效分子数、最优 fitness。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_campaign",
            "description": "查看指定 Campaign 的详细状态、目标参数、多核分布、决策轨迹、Playbook 经验与 Top-N 分子明细。",
            "parameters": {
                "type": "object",
                "properties": {
                    "cid": {"type": "string", "description": "Campaign ID，如 step5_r2、core_test"},
                    "top_n": {"type": "integer", "description": "返回前几个最优分子，默认 5", "default": 5},
                },
                "required": ["cid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_molecules",
            "description": "绘制分子的 2D 化学结构图并内联展示给用户。可传 cid+top_n 画某次 Campaign 的前 N 名，或直接传 smiles_list。",
            "parameters": {
                "type": "object",
                "properties": {
                    "cid": {"type": "string", "description": "Campaign ID（与 smiles_list 二选一）"},
                    "top_n": {"type": "integer", "description": "画前几个分子，默认 4", "default": 4},
                    "smiles_list": {"type": "array", "items": {"type": "string"}, "description": "直接指定的 SMILES 列表"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_chemical_space",
            "description": "为指定 Campaign 生成交互式 HOMO vs 偶极散点图（带目标窗口）及各母核分布图并内联展示。",
            "parameters": {
                "type": "object",
                "properties": {"cid": {"type": "string", "description": "Campaign ID"}},
                "required": ["cid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_campaign_round",
            "description": "在本机 RTX 3050 上实际运行或续跑一轮或多轮多核 SAMs 分子发现闭环（生成→过滤→筛选→打分→反思）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "cid": {"type": "string", "description": "Campaign ID"},
                    "rounds": {"type": "integer", "description": "运行轮数（1-5）", "default": 1},
                    "limit": {"type": "integer", "description": "每轮过滤后目标分子数（如 20 或 50）", "default": 20},
                    "extra_cores": {"type": "array", "items": {"type": "string"}, "description": "扩展新核列表，可传 ['all'] 或 ['phenothiazine','phenoxazine']"},
                    "resume": {"type": "boolean", "description": "是否从已有 Campaign 断点续跑", "default": False},
                    "use_llm_screen": {"type": "boolean", "description": "是否在 ③⑤ 启用 LLM 筛选与反思", "default": False},
                    "validate": {"type": "integer", "description": "每轮送 liu 做 DFT 验证的分子数（默认 0）", "default": 0},
                },
                "required": ["cid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_custom_smiles",
            "description": "使用本机 RTX 3050 (TM-HOMO 821 + MACE xTB 偶极 + SA + 269 相似度) 实时计算用户给出的 SMILES 分子性质。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {"type": "array", "items": {"type": "string"}, "description": "SMILES 列表（最多 10 个）"},
                },
                "required": ["smiles_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_ref_kb",
            "description": "只读检索 269 分子文献知识库（分子名、母核、器件数、PCE 统计）或查询某 SMILES 与文献库的最大相似度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "按分子名、母核或锚定关键词筛选，如 phenothiazine、carbazole"},
                    "smiles": {"type": "string", "description": "可选，查该 SMILES 最相似的文献分子"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5", "default": 5},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_dft_calibration",
            "description": "查询 638 条 DFT 台账的 100 格分族偏差与 OOD 外域族（如 SO2Me/CF3/CN/N）。",
            "parameters": {
                "type": "object",
                "properties": {"family": {"type": "string", "description": "可选过滤关键词，如 CF3、SO2Me、3/6"}},
                "required": [],
            },
        },
    },
]


def dispatch_tool(name: str, args: dict, llm_cfg: dict | None = None) -> tuple[dict, list[dict]]:
    if name == "list_campaigns":
        return _tool_list_campaigns()
    if name == "inspect_campaign":
        return _tool_inspect_campaign(args["cid"], int(args.get("top_n", 5)))
    if name == "draw_molecules":
        return _tool_draw_molecules(args.get("cid"), int(args.get("top_n", 4)), args.get("smiles_list"))
    if name == "plot_chemical_space":
        return _tool_plot_chemical_space(args["cid"])
    if name == "run_campaign_round":
        return _tool_run_campaign_round(
            cid=args["cid"],
            rounds=int(args.get("rounds", 1)),
            limit=int(args.get("limit", 20)),
            extra_cores=args.get("extra_cores"),
            resume=bool(args.get("resume", False)),
            use_llm_screen=bool(args.get("use_llm_screen", False)),
            validate=int(args.get("validate", 0)),
            llm_cfg=llm_cfg,
        )
    if name == "score_custom_smiles":
        return _tool_score_custom_smiles(args.get("smiles_list") or [])
    if name == "search_ref_kb":
        return _tool_search_ref_kb(args.get("query", ""), args.get("smiles"), int(args.get("top_k", 5)))
    if name == "check_dft_calibration":
        return _tool_check_dft_calibration(args.get("family", ""))
    return {"error": f"未知工具: {name}"}, []


# ------------------------------------------------------------------ LangGraph 状态图

class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    tool_logs: list[dict[str, Any]]
    artifacts: list[dict[str, Any]]
    steps: int
    done: bool


def run_agent_turn(history: list[dict], user_text: str, active_cid: str | None = None,
                   model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1",
                   api_key: str = "", no_proxy: bool = True, max_steps: int = 6) -> dict:
    """用 LangGraph 执行一轮完整的多步工具调用对话，返回 reply + tool_logs + artifacts。"""
    from langgraph.graph import END, StateGraph
    from openai import OpenAI

    key = (api_key or os.environ.get("PEROV_LLM_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        return {
            "reply": "请在左侧设置栏填入 API Key（或设置环境变量 `PEROV_LLM_KEY`）以启用对话 Agent 自主规划与工具调用。",
            "tool_logs": [],
            "artifacts": [],
        }

    burl = base_url.rstrip("/")
    if not burl.endswith("/v1") and "/v1" not in burl:
        burl += "/v1"

    http_client = httpx.Client(trust_env=not no_proxy, timeout=120.0)
    client = OpenAI(api_key=key, base_url=burl, http_client=http_client)
    llm_cfg = {"model": model, "base_url": base_url, "key": key}

    sys_msg = SYSTEM_PROMPT
    if active_cid:
        sys_msg += f"\n\n当前界面默认聚焦的 Campaign 是 `{active_cid}`（如果用户说“当前/这个 campaign”，默认指它）。"

    init_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for m in history[-10:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            init_msgs.append({"role": m["role"], "content": m["content"]})
    init_msgs.append({"role": "user", "content": user_text})

    def llm_node(state: AgentState) -> AgentState:
        resp = client.chat.completions.create(
            model=model,
            messages=state["messages"],
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.2,
        )
        msg = resp.choices[0].message
        entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        return {
            "messages": state["messages"] + [entry],
            "tool_logs": state["tool_logs"],
            "artifacts": state["artifacts"],
            "steps": state["steps"] + 1,
            "done": not bool(msg.tool_calls),
        }

    def tool_node(state: AgentState) -> AgentState:
        last = state["messages"][-1]
        calls = last.get("tool_calls") or []
        new_msgs = list(state["messages"])
        new_logs = list(state["tool_logs"])
        new_arts = list(state["artifacts"])
        for tc in calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {}
            t0 = time.time()
            try:
                res, arts = dispatch_tool(fn_name, args, llm_cfg=llm_cfg)
            except Exception as exc:                  # noqa: BLE001
                res, arts = {"error": f"{type(exc).__name__}: {str(exc)[:240]}"}, []
            elapsed = round(time.time() - t0, 2)
            new_logs.append({"tool": fn_name, "args": args, "seconds": elapsed, "result": res})
            new_arts.extend(arts)
            new_msgs.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(res, ensure_ascii=False)[:12000],
            })
        return {
            "messages": new_msgs,
            "tool_logs": new_logs,
            "artifacts": new_arts,
            "steps": state["steps"],
            "done": False,
        }

    def should_continue(state: AgentState) -> str:
        if state["done"] or state["steps"] >= max_steps:
            return END
        return "tools"

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("llm")
    graph.add_conditional_edges("llm", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    app = graph.compile()

    try:
        final = app.invoke({
            "messages": init_msgs,
            "tool_logs": [],
            "artifacts": [],
            "steps": 0,
            "done": False,
        })
    except Exception as exc:                          # noqa: BLE001
        return {
            "reply": f"调用模型 `{model}` 失败：`{type(exc).__name__}: {exc}`",
            "tool_logs": [],
            "artifacts": [],
        }
    finally:
        http_client.close()

    reply = ""
    for m in reversed(final["messages"]):
        if m.get("role") == "assistant" and m.get("content"):
            reply = m["content"]
            break
    return {
        "reply": reply or "已完成工具调用（请查看上方工具输出与下方渲染结果）。",
        "tool_logs": final["tool_logs"],
        "artifacts": final["artifacts"],
    }
