"""chat_runtime.py — 独立前端专用的流式 Agent 对话与多步工具调用引擎。

特性：
  - 支持任意 OpenAI 兼容接口（DeepSeek / OpenRouter 等）与 Ollama Cloud（/api/chat）；
  - 原生透传思考过程（reasoning_content / thinking / <think> 标签），以 SSE 事件流实时送达前端；
  - 自动执行最多 4 轮工具调用循环，并把结构化工具结果（分子物理指标卡片、13 核基准表、逆合成审查结果）
    直接作为 `tool_result` 事件推送给前端内联渲染；
  - 严格遵守物理指标视图（ADR-0008）与标量 MACE xTB 偶极口径（ADR-0009）；
  - 凭据仅在内存中解析（请求头/环境变量/本机既有配置回退），绝不写入源码或日志。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Generator, Optional

import httpx

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ref_kb  # noqa: E402

DEFAULT_MODELS = [
    {
        "id": "deepseek-v4.1-flash:1017",
        "label": "DeepSeek V4.1 Flash (1017)",
        "provider": "ollama",
        "base_url": "https://ollama.com",
        "tag": "推荐 · 推理快",
    },
    {
        "id": "deepseek-v4-pro:0813",
        "label": "DeepSeek V4 Pro",
        "provider": "ollama",
        "base_url": "https://ollama.com",
        "tag": "深度推理",
    },
    {
        "id": "deepseek-reasoner",
        "label": "DeepSeek Reasoner (官方)",
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "tag": "OpenAI 兼容",
    },
]


def _fallback_key_from_local_db(provider: str) -> tuple[str, str]:
    """无本地数据库回退；凭据仅从请求头或环境变量读取。"""
    return "", ""


def resolve_connection(model: str, provider: str = "", base_url: str = "", api_key: str = "") -> tuple[str, str, str]:
    """返回 (provider, base_url, api_key)。"""
    preset = next((m for m in DEFAULT_MODELS if m["id"] == model), None)
    prov = (provider or (preset["provider"] if preset else "openai")).strip().lower()
    url = (base_url or (preset["base_url"] if preset else "")).strip()
    key = (api_key or "").strip()

    if not key:
        if prov == "ollama":
            key = os.environ.get("OLLAMA_API_KEY", "").strip()
        else:
            key = (os.environ.get("SAMS_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key or not url:
        fb_url, fb_key = _fallback_key_from_local_db(prov)
        url = url or fb_url
        key = key or fb_key
    return prov, url.rstrip("/"), key


def available_models() -> list[dict]:
    out = []
    for m in DEFAULT_MODELS:
        _, _, k = resolve_connection(m["id"], m["provider"], m["base_url"], "")
        out.append({**m, "configured": bool(k)})
    return out


def build_system_prompt(brief: dict, session_id: Optional[str] = None) -> str:
    vbm = brief.get("perovskite_vbm", -5.65)
    d_min = brief.get("dipole_min", 2.0)
    d_max = brief.get("dipole_max", 4.0)
    lp_min = brief.get("logp_min", 2.0)
    lp_max = brief.get("logp_max", 4.5)
    anchor = brief.get("anchor", "phosphonic")
    sa_max = brief.get("sa_max", 2.5)
    sess_line = f"当前步进协同会话 ID：`{session_id}`（调用 `stepwise_design` 时务必透传以保持跨轮去重与 Shortlist）。\n" if session_id else ""

    return (
        "你是 **SAMs Lab** —— 钙钛矿太阳能电池自组装单分子层（SAM）空穴传输材料自主发现助手。\n\n"
        "## 当前设计任务书（DesignBrief，已由界面同步）\n"
        f"- **钙钛矿 VBM**：`{vbm} eV`（紧对齐窗 `[{vbm + 0.01:.2f}, {vbm + 0.10:.2f}] eV`；排序坚持 **HOMO 先中再谈偶极/logP/SA**，深于 VBM+0.01 存在空穴提取势垒）\n"
        f"- **分子偶极窗**：`{d_min}–{d_max} D`（GFN2-xTB 唯一几何上的标量 MACE ft821 口径）\n"
        f"- **浸润性窗口（logP）**：`{lp_min}–{lp_max}`（兼顾前驱液铺展与醇类成膜稳定性）\n"
        f"- **锚定基团硬约束**：`{anchor}`（仅限膦酸或羧酸）；快速合成门槛 `SA <= {sa_max}`\n"
        f"{sess_line}\n"
        "## 三条显式设计路线\n"
        "1. **快速设计 (`quick_design`)**：按当前 DesignBrief 检索 269 只读文献库（统一自算缓存）与 821 DFT 库。\n"
        "2. **完整探索 (`explore_sams`)**：按当前 DesignBrief 在多类母核空间批量探索最优候选。\n"
        "3. **步进协同 (`list_core_benchmarks` → `stepwise_design`)**：核的选择必须由用户自己拍板，绝不代选。"
        "用户刚启动步进设计且尚未选核时，直接调用 `list_core_benchmarks`（前端会自动渲染 19 核真 DFT 交互式选核表），请用户选母核、链长与取代模式（`symmetric`/`mono`/`asymmetric`）；"
        "选定后再调用 `stepwise_design` 生成小批量候选。\n\n"
        "## 口径边界与科研纪律（极其重要）\n"
        "1. **真 DFT vs 代理预测分界**：19 个母核表、821 DFT 库及已算完的文献分子一律使用统一 `B3LYP/def2-SVP` 真 DFT 指标（`metric_source=dft_B3LYP_def2SVP`）；只有未命中真 DFT 库的新生成分子才使用代理模型预测（`metric_source=surrogate_pred`），回答时务必说明哪些是真 DFT、哪些是代理预测。\n"
        "2. **前端会自动把你调用工具返回的分子、结构图、口径徽章、红绿达标状态和 19 核表渲染为交互卡片**——因此你无需手写冗长 Markdown 图片链接或把原始 JSON 抄一遍，只需聚焦：**化学结构-性质机理分析、各候选优缺点对比、明确的下一步建议**。\n"
        "3. **严禁输出黑盒 `fitness` 小数分、`weakest`、`pool_size` 或内部调度 ID**；只讨论透明的物理与合成硬指标（HOMO、偶极矩 D、logP、SA、文献相似度、OOD 警示）。\n"
        f"4. {ref_kb.CALIBRATION_DISCLAIMER}\n"
        "5. 遇到代理预测的外域高偏差族（`SO2Me / CF3 / CN / N`）主动提醒做 `B3LYP/def2-SVP` DFT 验真；做合成可行性评估时结合 `check_synthesizability` 返回的 `SA`、`risk_flags`、`retrosynthesis_hints` 与显式分子图拓扑（`topology_graph`）直接给出简洁的 2–4 步偶联路线推断，不要提及底层编码工具名。\n"
        "6. 用专业、简洁的中文回复，重点突出、避免空话。"
    )


OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_core_benchmarks",
            "description": "获取全部 19 个可用母核（含平面并环、折角异构与非平面抗聚集核）的统一 B3LYP/def2-SVP 真 DFT 基准 HOMO/LUMO/偶极表与缩略图，供用户在步进设计中自主选核。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quick_design",
            "description": "路线1·快速设计：按当前 DesignBrief 统一检索 269 只读文献库（自算缓存）与 821 DFT 库，秒级返回最接近分子。",
            "parameters": {
                "type": "object",
                "properties": {
                    "perovskite_vbm": {"type": "number", "description": "钙钛矿 VBM (eV)"},
                    "dipole_min": {"type": "number"},
                    "dipole_max": {"type": "number"},
                    "logp_min": {"type": "number"},
                    "logp_max": {"type": "number"},
                    "anchor": {"type": "string", "enum": ["phosphonic", "carboxylic", "any"]},
                    "sa_max": {"type": "number"},
                    "core_pref": {"type": "string", "description": "可选母核关键词过滤，如 carbazole、phenothiazine、spiro_acridine"},
                    "top_n": {"type": "integer", "default": 4},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explore_sams",
            "description": "路线2·完整流程设计：按当前 DesignBrief 在多类母核空间批量生成与评估 SAM 分子，返回最优 Top-N 分子卡片。",
            "parameters": {
                "type": "object",
                "properties": {
                    "perovskite_vbm": {"type": "number"},
                    "dipole_min": {"type": "number"},
                    "dipole_max": {"type": "number"},
                    "logp_min": {"type": "number"},
                    "logp_max": {"type": "number"},
                    "anchor": {"type": "string", "enum": ["phosphonic", "carboxylic", "any"]},
                    "sa_max": {"type": "number"},
                    "limit": {"type": "integer", "default": 20, "description": "候选分子数 10-50"},
                    "rounds": {"type": "integer", "default": 1},
                    "cores": {"type": "array", "items": {"type": "string"}, "default": ["all"]},
                    "top_n": {"type": "integer", "default": 4},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stepwise_design",
            "description": "路线3·步进协同设计：按用户选定的母核、烷基链长与取代模式生成小批量候选并算完物理指标，自动跨轮去重并维护 Shortlist。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "续接当前会话 ID，实现跨轮去重"},
                    "core": {"type": "string", "description": "母核名，如 carbazole、dibenzocarbazole、asym_dibenzocarbazole、spiro_acridine"},
                    "chain_carbons": {"type": "integer", "default": 4},
                    "anchor": {"type": "string", "enum": ["phosphonic", "carboxylic"], "default": "phosphonic"},
                    "substitution_mode": {"type": "string", "enum": ["symmetric", "mono", "asymmetric"], "default": "symmetric"},
                    "preferred_subs": {"type": "array", "items": {"type": "string"}, "description": "指定取代基列表，如 ['Cl'] 或 ['F']；当用户说「只换位置/扫位点、不换取代基」时务必传入目标取代基并设 strict_subs=true"},
                    "strict_subs": {"type": "boolean", "default": True, "description": "严格锁定 preferred_subs 不混入其他取代基（默认 true）"},
                    "exclude_subs": {"type": "array", "items": {"type": "string"}},
                    "pin_smiles": {"type": "array", "items": {"type": "string"}},
                    "reject_smiles": {"type": "array", "items": {"type": "string"}},
                    "batch_size": {"type": "integer", "default": 10},
                    "top_n": {"type": "integer", "default": 4},
                    "perovskite_vbm": {"type": "number"},
                    "dipole_min": {"type": "number"},
                    "dipole_max": {"type": "number"},
                    "logp_min": {"type": "number"},
                    "logp_max": {"type": "number"},
                    "sa_max": {"type": "number"},
                },
                "required": ["core"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_smiles",
            "description": "实时计算任意 SMILES 列表的 HOMO、分子偶极、logP、SA、269 文献相似度与达标状态。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {"type": "array", "items": {"type": "string"}},
                    "perovskite_vbm": {"type": "number"},
                    "dipole_min": {"type": "number"},
                    "dipole_max": {"type": "number"},
                    "logp_min": {"type": "number"},
                    "logp_max": {"type": "number"},
                    "sa_max": {"type": "number"},
                },
                "required": ["smiles_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_synthesizability",
            "description": "基于 SA<=2.5 门槛、风险标、偶联线索与显式分子图拓扑评估合成可行性并推断关键逆合成步骤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["smiles_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_ref_kb",
            "description": "只读检索 269 分子文献库的器件数、PCE 经验与我方自算缓存值，或计算 SMILES 相似度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "smiles": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                },
            },
        },
    },
]


def _execute_local_tool(name: str, args: dict, brief: dict, session_id: Optional[str]) -> dict:
    """直接调用 agent_server.py 中已定义的端点函数，确保逻辑 100% 单一来源。"""
    import agent_server as srv

    merged_brief = {
        "perovskite_vbm": brief.get("perovskite_vbm", -5.65),
        "dipole_min": brief.get("dipole_min", 2.0),
        "dipole_max": brief.get("dipole_max", 4.0),
        "logp_min": brief.get("logp_min", 2.0),
        "logp_max": brief.get("logp_max", 4.5),
        "anchor": brief.get("anchor", "phosphonic"),
        "sa_max": brief.get("sa_max", 2.5),
    }
    a = dict(args or {})
    if name == "list_core_benchmarks":
        return srv.list_core_benchmarks()
    if name == "quick_design":
        req = srv.QuickDesignReq(**{**merged_brief, **a})
        return srv.quick_design(req)
    if name == "explore_sams":
        req = srv.ExploreReq(**{**merged_brief, **a})
        return srv.explore_sams(req)
    if name == "stepwise_design":
        if session_id and not a.get("session_id"):
            a["session_id"] = session_id
        req = srv.StepwiseReq(**{**merged_brief, **a})
        return srv.stepwise_design(req)
    if name == "score_smiles":
        req = srv.ScoreReq(**{**merged_brief, **a})
        return srv.score_smiles(req)
    if name == "check_synthesizability":
        req = srv.SynthReq(**a)
        return srv.check_synthesizability(req)
    if name == "search_ref_kb":
        req = srv.SearchKBReq(**a)
        return srv.search_ref_kb(req)
    return {"error": f"未知工具: {name}"}


def _compact_for_llm(name: str, data: dict) -> str:
    """发回给 LLM 的精简工具摘要（去掉冗长的 mermaid/markdown_table，减少上下文噪声）。"""
    d = dict(data)
    d.pop("markdown_images", None)
    if name == "list_core_benchmarks":
        d.pop("markdown_table", None)
        d["cores"] = [
            {"core": c["core"], "name_cn": c["name_cn"], "geometry_class": c.get("geometry_class"),
             "homo_eV": c.get("dft_homo_eV") if c.get("dft_homo_eV") is not None else c.get("est_homo_eV"),
             "dipole_D": c.get("dft_dipole_D") if c.get("dft_dipole_D") is not None else c.get("est_dipole_D"),
             "source": c.get("source")}
            for c in (d.get("cores") or [])
        ]
    return json.dumps(d, ensure_ascii=False)[:10000]


def discover_models(provider: str, base_url: str, api_key: str = "") -> dict:
    """探测 OpenAI 兼容端点 (/models) 或 Ollama (/api/tags) 的可用模型列表与连通性。"""
    import time

    prov = (provider or "openai").strip().lower()
    url = (base_url or "").strip().rstrip("/")
    key = (api_key or "").strip()
    if not url:
        return {"ok": False, "models": [], "error": "请先填写 Base URL"}
    if not key:
        _, fb_key = _fallback_key_from_local_db(prov)
        key = fb_key

    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    endpoint = f"{url}/api/tags" if prov == "ollama" else (url if url.endswith("/models") else f"{url}/models")
    t0 = time.time()
    try:
        with httpx.Client(timeout=httpx.Timeout(15.0, connect=8.0)) as client:
            resp = client.get(endpoint, headers=headers)
        ms = int((time.time() - t0) * 1000)
        if resp.status_code >= 400:
            return {"ok": False, "models": [], "latency_ms": ms,
                    "error": f"HTTP {resp.status_code}: {resp.text[:160]}"}
        data = resp.json()
        ids = []
        if prov == "ollama":
            ids = [m.get("name") or m.get("model") for m in (data.get("models") or []) if m.get("name") or m.get("model")]
        else:
            raw = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            ids = [m.get("id") for m in (raw or []) if isinstance(m, dict) and m.get("id")]
        return {"ok": True, "models": sorted(set(ids))[:80], "latency_ms": ms}
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "models": [], "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _stream_openai_turn(base_url: str, api_key: str, model: str,
                        messages: list[dict], temperature: float = 0.25) -> Generator[dict, None, dict]:
    """执行单轮 OpenAI 兼容流式调用，实时产出 reasoning / content，返回最终 assistant message + tool_calls。"""
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": messages,
        "tools": OPENAI_TOOLS,
        "tool_choice": "auto",
        "temperature": float(temperature),
        "stream": True,
    }
    full_content = []
    full_reason = []
    tool_calls_map: dict[int, dict] = {}
    in_think = False

    with httpx.Client(timeout=httpx.Timeout(180.0, connect=20.0)) as client:
        with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"上游模型返回 HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if rc:
                    full_reason.append(rc)
                    yield {"type": "reasoning", "delta": rc}

                txt = delta.get("content") or ""
                if txt:
                    # 兼容将思考写在 <think>...</think> 里的模型
                    if "<think>" in txt:
                        in_think = True
                        txt = txt.replace("<think>", "")
                    if "</think>" in txt:
                        pre, post = txt.split("</think>", 1)
                        if pre:
                            full_reason.append(pre)
                            yield {"type": "reasoning", "delta": pre}
                        in_think = False
                        txt = post
                    if txt:
                        if in_think:
                            full_reason.append(txt)
                            yield {"type": "reasoning", "delta": txt}
                        else:
                            full_content.append(txt)
                            yield {"type": "content", "delta": txt}

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_map.setdefault(idx, {
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

    tcs = [tool_calls_map[i] for i in sorted(tool_calls_map)]
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(full_content)}
    if tcs:
        msg["tool_calls"] = tcs
    return msg


def _stream_ollama_turn(base_url: str, api_key: str, model: str,
                        messages: list[dict], temperature: float = 0.25) -> Generator[dict, None, dict]:
    """执行单轮 Ollama /api/chat 原生流式调用（原生支持 thinking 与 tools）。"""
    endpoint = base_url if base_url.endswith("/api/chat") else f"{base_url}/api/chat"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # 把 OpenAI 格式消息轻量适配为 Ollama 格式
    ol_msgs = []
    for m in messages:
        om: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            ol_tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                ol_tcs.append({"function": {"name": fn.get("name", ""), "arguments": args or {}}})
            om["tool_calls"] = ol_tcs
        ol_msgs.append(om)

    payload = {
        "model": model,
        "messages": ol_msgs,
        "tools": OPENAI_TOOLS,
        "stream": True,
        "options": {"temperature": float(temperature)},
    }
    full_content = []
    tcs_out: list[dict] = []

    with httpx.Client(timeout=httpx.Timeout(180.0, connect=20.0)) as client:
        with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"Ollama 返回 HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                m = chunk.get("message") or {}
                th = m.get("thinking") or ""
                if th:
                    yield {"type": "reasoning", "delta": th}
                txt = m.get("content") or ""
                if txt:
                    full_content.append(txt)
                    yield {"type": "content", "delta": txt}
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments")
                    args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                    tcs_out.append({
                        "id": f"ol_call_{len(tcs_out)}",
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args_str},
                    })

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(full_content)}
    if tcs_out:
        msg["tool_calls"] = tcs_out
    return msg


def stream_agent_chat(
    messages: list[dict],
    *,
    model: str = "deepseek-v4.1-flash:1017",
    provider: str = "",
    base_url: str = "",
    api_key: str = "",
    temperature: float = 0.25,
    brief: Optional[dict] = None,
    session_id: Optional[str] = None,
    max_tool_rounds: int = 4,
) -> Generator[str, None, None]:
    """主 SSE 生成器：产出 `data: <json>\\n\\n` 事件流。"""
    def _sse(ev: dict) -> str:
        return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    brief = brief or {}
    prov, url, key = resolve_connection(model, provider, base_url, api_key)
    if not url:
        yield _sse({"type": "error", "message": "未配置模型服务地址，请在右侧「任务书与模型设置」抽屉中填写 API Base URL 与 Key。"})
        return
    if not key and "127.0.0.1" not in url and "localhost" not in url:
        yield _sse({"type": "error", "message": f"模型 `{model}` 尚未配置 API Key，请在右侧「任务书与模型设置」抽屉中填写后重试。"})
        return

    conv = [{"role": "system", "content": build_system_prompt(brief, session_id)}]
    for m in messages[-24:]:
        role = m.get("role")
        if role in ("user", "assistant"):
            conv.append({"role": role, "content": m.get("content") or ""})

    active_session_id = session_id

    try:
        for _ in range(max_tool_rounds + 1):
            turn_fn = _stream_ollama_turn if prov == "ollama" else _stream_openai_turn
            gen = turn_fn(url, key, model, conv, temperature=temperature)
            assistant_msg = None
            while True:
                try:
                    ev = next(gen)
                    yield _sse(ev)
                except StopIteration as stop:
                    assistant_msg = stop.value
                    break

            conv.append(assistant_msg)
            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                break

            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                yield _sse({"type": "tool_start", "name": tname, "args": parsed_args})
                try:
                    result = _execute_local_tool(tname, parsed_args, brief, active_session_id)
                except Exception as exc:                      # noqa: BLE001
                    result = {"error": f"工具执行失败: {type(exc).__name__}: {str(exc)[:180]}"}

                if isinstance(result, dict) and result.get("session_id"):
                    active_session_id = result["session_id"]

                yield _sse({"type": "tool_result", "name": tname, "data": result})
                conv.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", "call_0"),
                    "name": tname,
                    "content": _compact_for_llm(tname, result),
                })

        yield _sse({"type": "done", "session_id": active_session_id})
    except Exception as exc:                                  # noqa: BLE001
        yield _sse({"type": "error", "message": f"对话服务异常：{type(exc).__name__}: {str(exc)[:240]}"})
