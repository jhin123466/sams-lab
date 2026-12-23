"""chat_runtime.py — 独立前端专用的流式 Agent 对话与多步工具调用引擎。

特性：
  - 支持任意 OpenAI 兼容接口（DeepSeek / OpenRouter 等）与 Ollama Cloud（/api/chat）；
  - 原生透传思考过程（reasoning_content / thinking / <think> 标签），以 SSE 事件流实时送达前端；
  - 自动执行最多 4 轮工具调用循环，并把结构化工具结果（分子物理指标卡片、19 核基准表、逆合成审查结果）
    直接作为 `tool_result` 事件推送给前端内联渲染；
  - 严格遵守物理指标视图（ADR-0008）与 GFN2-xTB 几何上的 MACE-MDP 矢量偶极口径（ADR-0011）；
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
        "id": "intern-s1",
        "label": "Intern-S1（书生科学大模型 · 通专协同）",
        "provider": "openai",
        "base_url": "https://chat.intern-ai.org.cn/api/v1",
        "tag": "科学基座 · OpenAI 兼容",
    },
    {
        "id": "deepseek-chat",
        "label": "DeepSeek Chat（官方 OpenAI 兼容）",
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "tag": "推荐 · OpenAI 兼容",
    },
    {
        "id": "deepseek-reasoner",
        "label": "DeepSeek Reasoner（官方深度思考）",
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "tag": "思考 + 工具调用",
    },
    {
        "id": "deepseek-v4.1-flash:1017",
        "label": "DeepSeek V4.1 Flash (Ollama Cloud)",
        "provider": "ollama",
        "base_url": "https://ollama.com",
        "tag": "Ollama 云端",
    },
]


def _validate_outbound_url(url: str) -> Optional[str]:
    """SSRF 防护：仅允许 http/https，解析并解包 IPv4-mapped IPv6 与十进制 IP，恒拦云元数据/链路本地地址，支持白名单与私网开关。"""
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "仅允许合法的 http/https 模型服务地址"
    host = parsed.hostname.lower().strip("[]")
    if host in ("169.254.169.254", "169.254.170.2", "metadata.google.internal", "metadata"):
        return f"禁止访问元数据地址: {host}"

    def _unwrap_ip(ip_obj):
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            return ip_obj.ipv4_mapped
        return ip_obj

    def _check_ip(ip_obj, block_private: bool) -> Optional[str]:
        ip = _unwrap_ip(ip_obj)
        if str(ip) in ("169.254.169.254", "169.254.170.2") or ip.is_link_local:
            return f"禁止访问元数据/链路本地地址: {host}"
        if ip.is_unspecified:
            return f"禁止访问未指定地址: {host}"
        if block_private and (ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_multicast):
            return f"当前部署禁止访问内网地址: {host}"
        return None

    allow_env = os.environ.get("SAMS_ALLOWED_LLM_HOSTS", "").strip()
    if allow_env:
        allowed = {h.strip().lower() for h in allow_env.split(",") if h.strip()}
        if host not in allowed:
            return f"目标域名 {host} 不在 SAMS_ALLOWED_LLM_HOSTS 白名单内"

    block_priv = os.environ.get("SAMS_BLOCK_PRIVATE_NET", "").strip().lower() in ("1", "true", "yes")
    if block_priv and host in ("localhost", "::1"):
        return f"当前部署禁止访问本机回环地址: {host}"

    # 拦截十进制整数 IP 绕过（如 http://2852039166 -> 169.254.169.254）及标准 IPv4/IPv6 字面量
    parsed_ip = None
    if host.isdigit():
        try:
            parsed_ip = ipaddress.IPv4Address(int(host))
        except ValueError:
            return f"非法数字 IP 地址: {host}"
    else:
        try:
            parsed_ip = ipaddress.ip_address(host)
        except ValueError:
            parsed_ip = None

    if parsed_ip is not None:
        err = _check_ip(parsed_ip, block_priv)
        if err:
            return err
    else:
        # 对域名做 DNS 预解析，拦截解析到 169.254.x.x 或（在禁私网模式下）解析到内网的域名
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                err = _check_ip(ipaddress.ip_address(addr), block_priv)
                if err:
                    return err
        except OSError:
            pass
    return None


def _url_host(url: str) -> str:
    from urllib.parse import urlparse
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:                                 # noqa: BLE001
        return ""


def _is_local_url(url: str) -> bool:
    return _url_host(url) in ("127.0.0.1", "localhost", "::1")


def normalize_base_url(provider: str, base_url: str) -> str:
    """规范化用户填写的 Base URL：
    - OpenAI 兼容协议下，若只填了裸域名（如 https://api.deepseek.com 或 https://api.openai.com），自动补 /v1；
    - 若误粘了完整端点（.../chat/completions 或 .../models），自动剥离后缀回 Base URL；
    - 保留自定义子路径（如 /compatible-mode/v1、/api/paas/v4）不动。
    """
    from urllib.parse import urlparse

    prov = (provider or "openai").strip().lower()
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if prov == "ollama":
        for suf in ("/api/chat", "/api/tags", "/api/generate", "/v1/chat/completions", "/v1"):
            if url.endswith(suf):
                url = url[: -len(suf)].rstrip("/")
        return url
    for suf in ("/chat/completions", "/models"):
        if url.endswith(suf):
            url = url[: -len(suf)].rstrip("/")
    parsed = urlparse(url)
    if not parsed.path or parsed.path == "/":
        url = f"{url}/v1"
    return url


def _fallback_key_from_local_db(provider: str, target_host: str = "") -> tuple[str, str]:
    """无本地数据库回退；凭据仅从请求头或环境变量读取。"""
    return "", ""


def resolve_connection(model: str, provider: str = "", base_url: str = "", api_key: str = "") -> tuple[str, str, str]:
    """返回 (provider, normalized_base_url, api_key)。默认优先标准 OpenAI 兼容协议。"""
    preset = next((m for m in DEFAULT_MODELS if m["id"] == model), None)
    raw_url = (base_url or "").strip()
    if provider:
        prov = provider.strip().lower()
    elif raw_url and ("ollama.com" in raw_url.lower() or ":11434" in raw_url) and "/v1" not in raw_url.lower():
        prov = "ollama"
    elif preset and (not raw_url or _url_host(raw_url) == _url_host(preset["base_url"])):
        prov = preset["provider"]
    else:
        prov = "openai"

    url = normalize_base_url(prov, raw_url or (preset["base_url"] if preset else ""))
    key = (api_key or "").strip()
    host = _url_host(url)

    if not key:
        if prov == "ollama":
            key = os.environ.get("OLLAMA_API_KEY", "").strip()
        else:
            if "intern-ai" in host or model.lower().startswith("intern"):
                key = os.environ.get("INTERN_API_KEY", "").strip()
            elif "deepseek" in host or model.lower().startswith("deepseek"):
                key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            key = key or (os.environ.get("SAMS_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key or not url:
        fb_url, fb_key = _fallback_key_from_local_db(prov, target_host=host)
        if not url and fb_url:
            url = normalize_base_url(prov, fb_url)
        if not key and fb_key:
            key = fb_key
    return prov, url, key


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
    sess_line = f"当前步进协同会话 ID：`{session_id}`（调用 `stepwise_design` 时务必透传以保持跨轮去重与收藏夹）。\n" if session_id else ""

    return (
        "你是 **SAMs Lab** —— 钙钛矿太阳能电池自组装单分子层（SAM）空穴传输材料自主发现助手。\n\n"
        "## 当前设计任务书（DesignBrief，已由界面同步）\n"
        f"- **钙钛矿 VBM**：`{vbm} eV`（紧对齐窗 `[{vbm + 0.01:.2f}, {vbm + 0.10:.2f}] eV`；排序坚持 **HOMO 先中再谈偶极/logP/SA**，深于 VBM+0.01 存在空穴提取势垒）\n"
        f"- **分子偶极窗**：`{d_min}–{d_max} D`（GFN2-xTB 唯一几何上的 MACE-MDP 矢量偶极模长口径）\n"
        f"- **浸润性窗口（logP）**：`{lp_min}–{lp_max}`（兼顾前驱液铺展与醇类成膜稳定性）\n"
        f"- **锚定基团硬约束**：`{anchor}`（仅限膦酸或羧酸）；快速合成门槛 `SA <= {sa_max}`\n"
        f"{sess_line}\n"
        "## 三条显式设计路线\n"
        "1. **快速设计 (`quick_design`)**：按当前 DesignBrief 检索 269 只读文献库（统一自算缓存）与 821 DFT 库。\n"
        "2. **完整探索 (`explore_sams`)**：按当前 DesignBrief 在多类母核空间批量探索最优候选。\n"
        "3. **步进协同 (`list_core_benchmarks` → `stepwise_design`)**：核的选择必须由用户自己拍板，绝不代选。"
        "用户刚启动步进设计且尚未选核时，直接调用 `list_core_benchmarks`（前端会自动渲染主要骨架真 DFT 交互式选核表），请用户选骨架、链长与取代模式（`symmetric`/`mono`/`asymmetric`）；"
        "选定后再调用 `stepwise_design` 生成小批量候选。\n\n"
        "## 口径边界与科研纪律（极其重要）\n"
        "1. **真 DFT vs 代理预测分界**：主要骨架基准表、821 DFT 库及已算完的文献分子一律使用统一 `B3LYP/def2-SVP` 真 DFT 指标（`metric_source=dft_B3LYP_def2SVP`）；只有未命中真 DFT 库的新生成分子才使用代理模型预测（`metric_source=surrogate_pred`），回答时务必说明哪些是真 DFT、哪些是代理预测。\n"
        "2. **440 篇文献机理证据库（`search_mechanism_kb`）**：当用户询问「为什么某母核/取代基/锚定基有效、界面钝化/浸润性/抗聚集/失效机理、某分子或 DOI 文献结论」或在选核/方案对比需要文献机理支撑时，主动调用 `search_mechanism_kb` 毫秒级检索 2,766 条机理。引用时务必标注 `[paper_id | DOI]` 与依据类型（本工作实测 / 本工作计算 / 作者推导 / 作者声称），保留 `may/likely` 推测强度，且绝不把文献中的杂口径能级用于本系统排序。\n"
        "3. **前端会自动把你调用工具返回的分子、结构图、口径徽章、红绿达标状态、主要骨架表和机理证据卡片渲染为交互组件**——因此你无需手写冗长 Markdown 图片链接或把原始 JSON 抄一遍，只需聚焦：**化学结构-性质机理分析、各候选优缺点对比、明确的下一步建议**。\n"
        "4. **严禁输出黑盒 `fitness` 小数分、`weakest`、`pool_size` 或内部调度 ID**；只讨论透明的物理与合成硬指标（HOMO、偶极矩 D、logP、SA、文献相似度、OOD 警示）。\n"
        f"5. {ref_kb.CALIBRATION_DISCLAIMER}\n"
        "6. **本机快速真 DFT 验真（`run_fast_dft`）**：当用户要求「用 DFT/PySCF 算一下、验真这个分子的真实 HOMO/LUMO/偶极」或对高偏差 OOD / 收藏夹终选分子做单点校验时，一律优先使用 `mode=\"fast\"`（即 `RI-B3LYP/def2-SVP @ GFN2-xTB`，约 15–45 秒/个，与精确四中心积分仅差 `0.0003 eV`，且缺失 LUMO 时会自动补算并写入真值库）；**切勿为了补 LUMO 自动切 `mode=\"exact\"`**（四中心积分极慢且吃内存，仅在用户明确点名精确四中心积分时使用）；做合成可行性评估时结合 `check_synthesizability` 返回的 `SA`、`risk_flags`、`retrosynthesis_hints` 与结构化断键摘要（`disconnection_summary`）直接给出简洁的 2–4 步偶联路线推断，不要提及底层编码工具名。\n"
        "7. **分子 → 器件多尺度物理预测（`predict_device_pv`）**：当用户想把候选或实测 SAM 分子落到器件层面（预测/对比 `Voc / Jsc / FF / PCE`、评估空穴势垒 `Φ_b` 与串联接触电阻 `R_ct`、跑 1D PDD 偏微分方程器件仿真、或用同实验室 ≥3 个实测 SAM 做 3 参数留一法标定）时，调用 `predict_device_pv`。若用户刚用 `run_fast_dft`（尤其是 `tzvp`）算出了新值或在对话中明确给出了最新 HOMO/LUMO，务必通过 `homo_list` / `lumo_list` 一并传入 `predict_device_pv`，并在解读时核对返回的 `HOMO_g / LUMO_g` 确认最新分子输入已生效。务必区分衬底体系：`ITO`（裸导电玻璃）vs `ITO/NiOx`（连续 p 型 NiOx 缓冲层会大幅压缩浅 HOMO 的 `Voc` 损失）；解读结果时严格保持科研诚实——零拟合输出反映能级/势垒/隧穿驱动的物理相对趋势（历史 46 篇盲测曾报 `NO_BENCH ΔVoc AUC=0.731`，但 2026-12-21 43 篇复算仅 0.5444、ρ=−0.095，复算审计未冻结前勿引用 0.731 作为定论），绝不吹成黑盒绝对 PCE 预测，并结合三个独立诊断徽章（`Area_mol` 防团聚位阻、`ESP_min_top` 顶面路易斯碱钝化、`ΔG_H2O/HA` 润湿性）联合分析（尤其在 `ITO/NiOx` 上扭转大位阻 + 顶面钝化常带来额外 `+10–15 mV` 实测增益）。\n"
        "8. 用专业、简洁的中文回复，重点突出、避免空话。"
    )


OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_core_benchmarks",
            "description": "获取全部主要骨架（含平面并环、折角异构与非平面抗聚集骨架）的统一 B3LYP/def2-SVP 真 DFT 基准 HOMO/LUMO/偶极表与缩略图，供用户在步进设计中自主选骨架。",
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
                    "limit": {"type": "integer", "default": 30, "description": "经 VBM 预选核与 2D 预筛后送入 3D 精算的分子数（默认 30，每核约 5 个）"},
                    "rounds": {"type": "integer", "default": 1},
                    "cores": {"type": "array", "items": {"type": "string"}, "default": ["all"], "description": "['all'] 自动按 VBM 预选最匹配的 6 个母核；也可显式点名特定母核"},
                    "top_n": {"type": "integer", "default": 4},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stepwise_design",
            "description": "路线3·步进协同设计：按用户选定的母核、烷基链长与取代模式生成小批量候选并算完物理指标，自动跨轮去重并维护收藏夹。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "续接当前会话 ID，实现跨轮去重"},
                    "core": {"type": "string", "description": "母核名，如 carbazole、dibenzocarbazole、asym_dibenzocarbazole、spiro_acridine"},
                    "chain_carbons": {"type": "integer", "default": 4},
                    "anchor": {"type": "string", "enum": ["phosphonic", "carboxylic", "any"], "default": "phosphonic"},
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
    {
        "type": "function",
        "function": {
            "name": "search_mechanism_kb",
            "description": "纯本地毫秒级检索 440 篇钙钛矿/SAM 文献的 2,766 条结构化机理证据（含 DOI、原文 Quote、作用对象与实测/计算依据类型）。适用于回答界面钝化、锚定、抗聚集、浸润性、能级对齐与失效机理问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "机理问题、分子简称（如 4PADCB、MeO-2PACz、PTZ-CPA）或 DOI"},
                    "top_k": {"type": "integer", "default": 6},
                    "basis": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选依据过滤：this_work_measured / this_work_calculated / author_derived / author_claim",
                    },
                    "claim_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选机理类型过滤：rationale / effect / limitation / comparison / mechanism",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_fast_dft",
            "description": "对指定 SMILES（最多 3 个）执行本机 PySCF 快速真 DFT 单点计算（默认 RI-B3LYP/def2-SVP @ GFN2-xTB，约 15–45 秒/个；若已命中真值库则毫秒级返回），返回真 DFT 的 HOMO/LUMO/Gap/偶极并自动写入真值库。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {"type": "array", "items": {"type": "string"}, "description": "要计算真 DFT 的 SMILES 列表（最多 3 个）"},
                    "mode": {"type": "string", "enum": ["fast", "exact", "tzvp"], "default": "fast", "description": "fast=RI-B3LYP/def2-SVP（始终推荐，15–45s 且与 exact 差 0.0003 eV，自动补全 LUMO）| tzvp=RI-B3LYP/def2-TZVP | exact=四中心精确积分（极慢耗内存，除非用户明确指定否则不要选）"},
                    "force": {"type": "boolean", "default": False, "description": "是否跳过真值库缓存强制重算"},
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
            "name": "predict_device_pv",
            "description": "分子→器件多尺度物理引擎（1B 纯 Python 1D Scharfetter-Gummel PDD 偏微分方程）：输入最多 10 个 SAM SMILES 及钙钛矿 (Eg, VBM) 与衬底 (ITO / ITO/NiOx / FTO)，输出 Voc/Jsc/FF/PCE、空穴势垒 Φ_b/R_ct 与 3 项独立诊断徽章（Area 位阻、ESP_top 顶面钝化、ΔG_H2O 润湿性）；支持传入同实验室 ≥3 个实测分子做 3 参数留一法标定。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {"type": "array", "items": {"type": "string"}, "description": "要评估器件表现的 SAM SMILES 列表（最多 10 个）"},
                    "names": {"type": "array", "items": {"type": "string"}, "description": "可选分子简称列表，与 smiles_list 一一对应"},
                    "homo_list": {"type": "array", "items": {"type": ["number", "null"]}, "description": "可选与 smiles_list 一一对应的最新实算/指定分子 HOMO (eV)，传入时覆盖默认查表值"},
                    "lumo_list": {"type": "array", "items": {"type": ["number", "null"]}, "description": "可选与 smiles_list 一一对应的最新实算/指定分子 LUMO (eV)，传入时覆盖默认查表值"},
                    "dipole_list": {"type": "array", "items": {"type": ["number", "null"]}, "description": "可选与 smiles_list 一一对应的最新实算/指定分子偶极 (D)"},
                    "eg_eV": {"type": "number", "default": 1.55, "description": "钙钛矿带隙 Eg (eV)，如 1.53 / 1.55 / 1.68"},
                    "perovskite_vbm": {"type": "number", "description": "钙钛矿价带顶 VBM (eV)，如 -5.63 / -5.68"},
                    "substrate": {"type": "string", "enum": ["ITO", "ITO/NiOx", "FTO"], "default": "ITO", "description": "衬底体系：ITO（默认）| ITO/NiOx（带 NiOx 缓冲层）| FTO"},
                    "phi_cath_eV": {"type": "number", "default": 4.20, "description": "电子传输层/阴极功函 (eV)，如 C60 约 4.24"},
                    "control_jsc": {"type": "number", "description": "可选同实验室 Control 实测 Jsc (mA/cm²)，用于光学 f_eqe 对齐"},
                    "calibration_data": {
                        "type": "array",
                        "description": "可选同实验室 >=3 个已测 SAM 数据用于 3 参数标定+LOSO",
                        "items": {
                            "type": "object",
                            "properties": {
                                "smiles": {"type": "string"},
                                "name": {"type": "string"},
                                "Voc_V": {"type": "number"},
                                "FF_pct": {"type": "number"},
                                "Jsc_mA_cm2": {"type": "number"},
                                "PCE_pct": {"type": "number"},
                            },
                            "required": ["smiles", "Voc_V", "FF_pct"],
                        },
                    },
                },
                "required": ["smiles_list"],
            },
        },
    },
]


def _parse_tool_args(raw_args: Any) -> tuple[dict, Optional[str]]:
    """容错解析 LLM 产出的工具参数 JSON（兼容围栏、拼接重复 JSON 与前导空白）。"""
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    if not isinstance(raw_args, str):
        return {}, "工具参数必须为 JSON 对象"
    s = raw_args.strip()
    if not s:
        return {}, None
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, None
        return {}, "工具参数必须为 JSON 对象"
    except json.JSONDecodeError as je:
        # 部分推理/流式模型偶尔重复拼接同一段 JSON（如 {...}{...}），尝试 raw_decode 抢救首个完整对象
        start = s.find("{")
        if start >= 0:
            try:
                obj, _ = json.JSONDecoder().raw_decode(s[start:])
                if isinstance(obj, dict):
                    return obj, None
            except json.JSONDecodeError:
                pass
        return {}, f"工具参数 JSON 解析失败（{je.msg}），请修正参数 JSON 后重新调用"


def _coerce_tool_args(name: str, args: dict) -> dict:
    """轻量容错规范化 LLM 常见参数格式偏差（如把单元素 list 传成 str、VBM 忘写负号）。"""
    a = dict(args or {})
    list_keys = (
        "smiles_list", "names", "cores", "preferred_subs", "exclude_subs",
        "pin_smiles", "reject_smiles", "basis", "claim_types", "paper_ids",
    )
    for k in list_keys:
        if k in a and isinstance(a[k], str):
            val = a[k].strip()
            if val.startswith("[") and val.endswith("]"):
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, list):
                        a[k] = parsed
                        continue
                except json.JSONDecodeError:
                    pass
            a[k] = [x.strip() for x in val.split(",") if x.strip()] if ("," in val and k != "smiles_list") else ([val] if val else [])
    if "perovskite_vbm" in a and a["perovskite_vbm"] is not None:
        try:
            v = float(a["perovskite_vbm"])
            if 4.5 <= v <= 6.8:
                a["perovskite_vbm"] = -v
        except (TypeError, ValueError):
            pass
    if name == "predict_device_pv":
        # 容忍 LLM 传单值 homo_eV / lumo_eV / dipole_D 或把 list 写成标量
        for single_k, list_k in (("homo_eV", "homo_list"), ("lumo_eV", "lumo_list"), ("dipole_D", "dipole_list")):
            if single_k in a and list_k not in a and a[single_k] is not None:
                try:
                    a[list_k] = [float(a.pop(single_k))]
                except (TypeError, ValueError):
                    a.pop(single_k, None)
        for lk in ("homo_list", "lumo_list", "dipole_list"):
            if lk in a and not isinstance(a[lk], list):
                try:
                    a[lk] = [float(a[lk])] if a[lk] is not None else []
                except (TypeError, ValueError):
                    a[lk] = []
        if isinstance(a.get("calibration_data"), list):
            fixed_cal = []
            for rec in a["calibration_data"]:
                if not isinstance(rec, dict):
                    continue
                r = dict(rec)
                # 容忍 LLM 把 Voc 写成 mV（如 1180）
                if r.get("Voc_V") is not None:
                    try:
                        vv = float(r["Voc_V"])
                        if 400.0 <= vv <= 1500.0:
                            r["Voc_V"] = round(vv / 1000.0, 4)
                    except (TypeError, ValueError):
                        pass
                fixed_cal.append(r)
            a["calibration_data"] = fixed_cal
    return a


def _execute_local_tool(name: str, args: dict, brief: dict, session_id: Optional[str], on_progress=None) -> dict:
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
    a = {k: v for k, v in _coerce_tool_args(name, args).items() if v is not None}
    if name == "list_core_benchmarks":
        return srv.list_core_benchmarks()
    if name == "quick_design":
        req = srv.QuickDesignReq(**{**merged_brief, **a})
        return srv.quick_design(req)
    if name == "explore_sams":
        req = srv.ExploreReq(**{**merged_brief, **a})
        return srv._explore_sams_impl(req, on_progress=on_progress)
    if name == "stepwise_design":
        if session_id and not a.get("session_id"):
            a["session_id"] = session_id
        req = srv.StepwiseReq(**{**merged_brief, **a})
        return srv._stepwise_design_impl(req, on_progress=on_progress)
    if name == "score_smiles":
        req = srv.ScoreReq(**{**merged_brief, **a})
        return srv.score_smiles(req)
    if name == "check_synthesizability":
        req = srv.SynthReq(**a)
        return srv.check_synthesizability(req)
    if name == "search_ref_kb":
        req = srv.SearchKBReq(**a)
        return srv.search_ref_kb(req)
    if name == "search_mechanism_kb":
        req = srv.SearchMechReq(**a)
        return srv.search_mechanism_kb(req)
    if name == "run_fast_dft":
        req = srv.FastDFTReq(**{**merged_brief, **a})
        return srv._run_fast_dft_impl(req, on_progress=on_progress)
    if name == "predict_device_pv":
        req = srv.DevicePVReq(**{**merged_brief, **a})
        return srv._predict_device_pv_impl(req, on_progress=on_progress)
    return {"error": f"未知工具: {name}"}


def _compact_mol(m: dict) -> dict:
    """将单个分子对象裁剪为 LLM 推理所需的最小高信号字典（去掉 image_url 与冗长字段）。"""
    st = m.get("status") or {}
    out = {
        "rank": m.get("rank"),
        "name": m.get("name") or None,
        "core": m.get("core"),
        "site": m.get("site"),
        "subs": m.get("subs"),
        "HOMO_eV": m.get("HOMO_eV"),
        "dipole_D": m.get("dipole_D"),
        "logP": m.get("logP"),
        "SA": m.get("SA"),
        "metric_source": m.get("metric_source"),
        "ood": bool(m.get("homo_ood")),
        "all_pass": bool(st.get("all_pass")),
        "homo_st": st.get("homo"),
        "dip_st": st.get("dipole"),
        "logp_st": st.get("logP"),
        "smiles": m.get("smiles"),
    }
    for k in ("LUMO_eV", "gap_eV", "wall_s", "from_cache", "n_devices", "pce_best", "nearest_known"):
        if m.get(k) not in (None, "", 0):
            out[k] = m[k]
    return {k: v for k, v in out.items() if v is not None}


def _compact_for_llm(name: str, data: dict) -> str:
    """发回给 LLM 的严格瘦身工具回执（上限 3,200 字符，彻底杜绝多轮工具叠加导致上下文超限）。
    注：前端 SSE 依然接收完整未裁剪的 `result` 用于卡片与结构图渲染。
    """
    d = dict(data)
    d.pop("markdown_images", None)
    d.pop("markdown_table", None)
    d.pop("disclaimer", None)

    if name == "list_core_benchmarks":
        d["cores"] = [
            {"core": c["core"], "name_cn": c["name_cn"], "geom": c.get("geometry_class"),
             "HOMO": c.get("dft_homo_eV"), "LUMO": c.get("dft_lumo_eV"), "Dip": c.get("dft_dipole_D"), "SA": c.get("bare_sa")}
            for c in (d.get("cores") or [])
        ]
    elif name == "quick_design":
        d["literature_matches"] = [_compact_mol(x) for x in (d.get("literature_matches") or [])[:4]]
        d["dft_library_matches"] = [_compact_mol(x) for x in (d.get("dft_library_matches") or [])[:4]]
    elif name in ("explore_sams", "stepwise_design"):
        d["top_molecules"] = [_compact_mol(x) for x in (d.get("top_molecules") or [])[:5]]
        if "shortlist" in d and isinstance(d["shortlist"], list):
            d["shortlist_count"] = len(d["shortlist"])
            d.pop("shortlist", None)
    elif name == "score_smiles":
        d["scored"] = [_compact_mol(x) for x in (d.get("scored") or [])[:6]]
    elif name == "run_fast_dft":
        d["items"] = [_compact_mol(x) for x in (d.get("items") or [])[:3]]
    elif name == "predict_device_pv":
        raw_items = sorted(
            (d.get("items") or []),
            key=lambda x: (1 if x.get("error") else 0, int(x.get("rank") or 999)),
        )
        compact_items = []
        for it in raw_items[:10]:
            if it.get("error"):
                compact_items.append({"name": it.get("name"), "error": it.get("error")})
                continue
            dev = it.get("device") or {}
            ifc = it.get("interface") or {}
            dg = it.get("diagnostics") or {}
            row = {
                "rank": it.get("rank"),
                "name": it.get("name"),
                "src": it.get("metric_source"),
                "dft_src": it.get("dft_source"),
                "Voc": dev.get("Voc_V"),
                "Jsc": dev.get("Jsc_mA_cm2"),
                "FF": dev.get("FF_pct"),
                "PCE": dev.get("PCE_pct"),
                "HOMO_g": ifc.get("HOMO_gas_eV"),
                "LUMO_g": ifc.get("LUMO_gas_eV"),
                "HOMO_s": ifc.get("HOMO_solid_eV"),
                "Phi_b": ifc.get("Phi_b_eV"),
                "dE_C": ifc.get("dE_C_eV"),
                "R_ct": ifc.get("R_contact_ohm_cm2"),
                "mu_par": ifc.get("mu_head_par_D"),
                "Area": dg.get("area_mol_A2"),
                "ESP_top": dg.get("esp_min_top_kcal"),
                "dG_H2O": dg.get("dg_h2o_per_ha"),
                "warns": (it.get("warnings") or [])[:2],
            }
            compact_items.append(row)
        d["items"] = compact_items
        if isinstance(d.get("calibration"), dict) and "loso_predictions" in d["calibration"]:
            d["calibration"] = {k: v for k, v in d["calibration"].items() if k != "loso_predictions"}
    elif name == "search_ref_kb":
        d["matches"] = [
            {
                "name": m.get("name"),
                "backbone": m.get("backbone"),
                "anchor": m.get("anchor"),
                "n_devices": m.get("n_devices"),
                "pce_median": m.get("pce_median"),
                "pce_best": m.get("pce_best"),
                "above_sq": bool(m.get("above_sq_limit")),
                "HOMO_eV": m.get("HOMO_eV"),
                "LUMO_eV": m.get("LUMO_eV"),
                "gap_eV": m.get("gap_eV"),
                "dipole_D": m.get("dipole_D"),
                "SA": m.get("SA"),
                "logP": m.get("logP"),
                "src": m.get("metric_source"),
                "smiles": m.get("smiles"),
            }
            for m in (d.get("matches") or [])[:8]
        ]
    elif name == "check_synthesizability":
        d["items"] = [
            {
                "index": it.get("index"),
                "core": it.get("core"),
                "site": it.get("site"),
                "subs": it.get("subs"),
                "SA": it.get("SA"),
                "risk_flags": it.get("risk_flags"),
                "hints": it.get("retrosynthesis_hints"),
                "disconnection_summary": it.get("disconnection_summary") or {},
                "smiles": it.get("smiles"),
            }
            for it in (d.get("items") or [])[:4]
        ]
    elif name == "search_mechanism_kb":
        d.pop("policy_note", None)
        d["matches"] = [
            {
                "rank": m.get("rank"),
                "paper_id": m.get("paper_id"),
                "doi": m.get("doi"),
                "entities": (m.get("entities") or [])[:3],
                "basis": m.get("basis_cn"),
                "claim": (m.get("claim") or "")[:180],
                "quote": (m.get("quote") or "")[:160],
                "locator": m.get("locator"),
            }
            for m in (d.get("matches") or [])[:6]
        ]

    # 结构化预算瘦身：绝不对 JSON 字符串做字符硬切片，保证永远返回 100% 合法 JSON
    budget = 3200
    s = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if len(s) <= budget:
        return s

    for drop_k in ("instruction", "next_hint", "display_hint", "note", "brief", "base_spec"):
        d.pop(drop_k, None)
        s = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
        if len(s) <= budget:
            return s

    # 逐步收敛长列表与长文本字段
    for list_k in ("top_molecules", "items", "matches", "cores", "scored", "literature_matches", "dft_library_matches"):
        if isinstance(d.get(list_k), list):
            for el in d[list_k]:
                if isinstance(el, dict):
                    for tk in ("quote", "claim", "topology", "smiles"):
                        if isinstance(el.get(tk), str) and len(el[tk]) > 120:
                            el[tk] = el[tk][:117] + "..."
                    if isinstance(el.get("hints"), list) and len(el["hints"]) > 2:
                        el["hints"] = el["hints"][:2]
            while len(d[list_k]) > 1 and len(json.dumps(d, ensure_ascii=False, separators=(",", ":"))) > budget:
                d[list_k].pop()
                d["truncated"] = True
            s = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
            if len(s) <= budget:
                return s

    return json.dumps({"summary_truncated": True, "tool": name, "keys": list(d.keys())[:12]}, ensure_ascii=False)


class _ThinkTagSplitter:
    """跨 SSE 分片安全解析 `<think>...</think>`，杜绝标签被劈成两片时漏进正文。"""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self.in_think = False
        self._buf = ""

    def _safe_prefix_len(self, text: str, tag: str) -> int:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(tag[:k]):
                return len(text) - k
        return len(text)

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        self._buf += chunk
        out: list[tuple[str, str]] = []
        while self._buf:
            tag = self.CLOSE_TAG if self.in_think else self.OPEN_TAG
            idx = self._buf.find(tag)
            if idx >= 0:
                if idx > 0:
                    out.append(("reasoning" if self.in_think else "content", self._buf[:idx]))
                self._buf = self._buf[idx + len(tag):]
                self.in_think = not self.in_think
                continue
            cut = self._safe_prefix_len(self._buf, tag)
            if cut > 0:
                out.append(("reasoning" if self.in_think else "content", self._buf[:cut]))
                self._buf = self._buf[cut:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        rest = self._buf
        self._buf = ""
        return [("reasoning" if self.in_think else "content", rest)]


def discover_models(provider: str, base_url: str, api_key: str = "") -> dict:
    """探测 OpenAI 兼容端点 (/models) 或 Ollama (/api/tags) 的可用模型列表与连通性。"""
    import time

    prov = (provider or "openai").strip().lower()
    url = normalize_base_url(prov, base_url)
    key = (api_key or "").strip()
    if not url:
        return {"ok": False, "models": [], "error": "请先填写 Base URL"}
    url_err = _validate_outbound_url(url)
    if url_err:
        return {"ok": False, "models": [], "error": url_err}
    host = _url_host(url)
    if not key:
        if prov == "ollama":
            key = os.environ.get("OLLAMA_API_KEY", "").strip()
        else:
            if "intern-ai" in host:
                key = os.environ.get("INTERN_API_KEY", "").strip()
            elif "deepseek" in host:
                key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            key = key or (os.environ.get("SAMS_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        _, fb_key = _fallback_key_from_local_db(prov, target_host=host)
        key = fb_key

    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    endpoint = f"{url}/api/tags" if prov == "ollama" else f"{url}/models"
    t0 = time.time()
    try:
        with httpx.Client(timeout=httpx.Timeout(15.0, connect=8.0), trust_env=not _is_local_url(url)) as client:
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
        return {"ok": True, "models": sorted(set(ids))[:80], "latency_ms": ms, "normalized_base_url": url}
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "models": [], "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _stream_openai_turn(base_url: str, api_key: str, model: str,
                        messages: list[dict], temperature: float = 0.25,
                        enable_tools: bool = True) -> Generator[dict, None, dict]:
    """执行单轮标准 OpenAI Chat Completions 流式调用（兼容 Intern-S1、DeepSeek 官方 chat/reasoner、OpenAI、OpenRouter、Qwen、vLLM、Ollama /v1 等）。

    关键兼容处理：
      - 自动规范化裸域名 Base URL 为 `<base>/v1/chat/completions`；
      - 跨分片状态机安全解析 `reasoning_content` / `reasoning` / `<think>` 思考流；
      - 对多轮工具调用中的思考模型（如 DeepSeek 官方 `deepseek-reasoner`），严格将本轮 `reasoning_content`
        回填至 assistant 消息，避免第二轮工具回调触发 HTTP 400；
      - 对不接受自定义 temperature 的推理模型（`o1`/`o3`/`o4`/`deepseek-reasoner`）自动省略 temperature；
      - 兼容部分网关忽略 `stream=true` 直接返回整包 JSON 的响应。
    """
    norm_base = normalize_base_url("openai", base_url)
    url_err = _validate_outbound_url(norm_base)
    if url_err:
        raise RuntimeError(url_err)
    endpoint = f"{norm_base}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if enable_tools:
        payload["tools"] = OPENAI_TOOLS
        payload["tool_choice"] = "auto"
    m_low = (model or "").strip().lower()
    if not (m_low.startswith(("o1", "o3", "o4")) or "deepseek-reasoner" in m_low):
        payload["temperature"] = float(temperature)

    full_content: list[str] = []
    full_reason: list[str] = []
    tool_calls_map: dict[int, dict] = {}
    splitter = _ThinkTagSplitter()

    def _emit_text(txt: str) -> Generator[dict, None, None]:
        for kind, seg in splitter.feed(txt):
            if kind == "reasoning":
                full_reason.append(seg)
                yield {"type": "reasoning", "delta": seg}
            else:
                full_content.append(seg)
                yield {"type": "content", "delta": seg}

    with httpx.Client(timeout=httpx.Timeout(180.0, connect=20.0), trust_env=not _is_local_url(norm_base)) as client:
        with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"上游模型返回 HTTP {resp.status_code}: {body}")

            ctype = (resp.headers.get("content-type") or "").lower()
            if "application/json" in ctype and "event-stream" not in ctype:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                choices = data.get("choices") or []
                if choices:
                    mobj = choices[0].get("message") or {}
                    rc = mobj.get("reasoning_content") or mobj.get("reasoning") or ""
                    if rc:
                        full_reason.append(rc)
                        yield {"type": "reasoning", "delta": rc}
                    for ev in _emit_text(mobj.get("content") or ""):
                        yield ev
                    for i, tc in enumerate(mobj.get("tool_calls") or []):
                        fn = tc.get("function") or {}
                        args_v = fn.get("arguments")
                        args_s = args_v if isinstance(args_v, str) else json.dumps(args_v or {}, ensure_ascii=False)
                        tool_calls_map[i] = {
                            "id": tc.get("id") or f"call_{i}",
                            "type": "function",
                            "function": {"name": fn.get("name") or "", "arguments": args_s or "{}"},
                        }
            else:
                for line in resp.iter_lines():
                    if not line:
                        continue
                    s_line = line.strip()
                    if not s_line.startswith("data:"):
                        continue
                    raw = s_line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk, dict) and chunk.get("error"):
                        err = chunk["error"]
                        emsg = err.get("message") if isinstance(err, dict) else str(err)
                        raise RuntimeError(f"上游流式错误: {emsg}")
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if rc:
                        full_reason.append(rc)
                        yield {"type": "reasoning", "delta": rc}

                    for ev in _emit_text(delta.get("content") or ""):
                        yield ev

                    for pos, tc in enumerate(delta.get("tool_calls") or []):
                        idx = int(tc.get("index", pos))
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

    for kind, seg in splitter.flush():
        if kind == "reasoning":
            full_reason.append(seg)
            yield {"type": "reasoning", "delta": seg}
        else:
            full_content.append(seg)
            yield {"type": "content", "delta": seg}

    tcs = []
    for i in sorted(tool_calls_map):
        tc = tool_calls_map[i]
        if not (tc["function"]["arguments"] or "").strip():
            tc["function"]["arguments"] = "{}"
        tcs.append(tc)

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(full_content)}
    if full_reason:
        # DeepSeek 官方 deepseek-reasoner 在多轮 tool_calls 中强制要求回传 reasoning_content
        msg["reasoning_content"] = "".join(full_reason)
    if tcs:
        msg["tool_calls"] = tcs
    return msg


def _stream_ollama_turn(base_url: str, api_key: str, model: str,
                        messages: list[dict], temperature: float = 0.25,
                        enable_tools: bool = True) -> Generator[dict, None, dict]:
    """执行单轮 Ollama /api/chat 原生流式调用（原生支持 thinking 与 tools）。"""
    norm_base = normalize_base_url("ollama", base_url)
    url_err = _validate_outbound_url(norm_base)
    if url_err:
        raise RuntimeError(url_err)
    endpoint = f"{norm_base}/api/chat"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # 把 OpenAI 格式消息轻量适配为 Ollama 格式（含 tool_name）
    ol_msgs = []
    for m in messages:
        om: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        if m["role"] == "tool" and m.get("name"):
            om["tool_name"] = m["name"]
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

    payload: dict[str, Any] = {
        "model": model,
        "messages": ol_msgs,
        "stream": True,
        "options": {"temperature": float(temperature)},
    }
    if enable_tools:
        payload["tools"] = OPENAI_TOOLS
    full_content: list[str] = []
    tcs_out: list[dict] = []
    splitter = _ThinkTagSplitter()

    with httpx.Client(timeout=httpx.Timeout(180.0, connect=20.0), trust_env=not _is_local_url(norm_base)) as client:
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
                    for kind, seg in splitter.feed(txt):
                        if kind == "reasoning":
                            yield {"type": "reasoning", "delta": seg}
                        else:
                            full_content.append(seg)
                            yield {"type": "content", "delta": seg}
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments")
                    args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                    tcs_out.append({
                        "id": f"ol_call_{len(tcs_out)}",
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args_str},
                    })

    for kind, seg in splitter.flush():
        if kind == "reasoning":
            yield {"type": "reasoning", "delta": seg}
        else:
            full_content.append(seg)
            yield {"type": "content", "delta": seg}

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(full_content)}
    if tcs_out:
        msg["tool_calls"] = tcs_out
    return msg


_AUDIT_LOCK = __import__("threading").Lock()
_AUDIT_LOG = HERE / "cache" / "chat_audit.jsonl"


def _append_chat_audit(entry: dict) -> None:
    """将每轮对话与工具调用摘要（不含 API Key）追加写入本地只读排障日志。"""
    import time
    try:
        _AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with _AUDIT_LOCK:
            with _AUDIT_LOG.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception:                                 # noqa: BLE001
        pass


def _canon_smi_safe(smi: str) -> str:
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles((smi or "").strip())
        return Chem.MolToSmiles(m, canonical=True) if m is not None else (smi or "").strip()
    except Exception:                                 # noqa: BLE001
        return (smi or "").strip()


def stream_agent_chat(
    messages: list[dict],
    *,
    model: str = "deepseek-chat",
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
    url_err = _validate_outbound_url(url)
    if url_err:
        yield _sse({"type": "error", "message": url_err})
        return
    if not key and not _is_local_url(url):
        yield _sse({"type": "error", "message": f"模型 `{model}`（{_url_host(url) or url}）尚未配置 API Key，请在右侧「设置」抽屉中填写对应的 API Key 后重试。"})
        return

    conv = [{"role": "system", "content": build_system_prompt(brief, session_id)}]
    for m in messages[-24:]:
        role = m.get("role")
        if role in ("user", "assistant"):
            conv.append({"role": role, "content": m.get("content") or ""})

    active_session_id = session_id
    recent_dft_by_can: dict[str, dict] = {}
    audit_tools: list[dict] = []
    last_user_msg = next((str(m.get("content") or "")[:300] for m in reversed(messages) if m.get("role") == "user"), "")

    try:
        turn_fn = _stream_ollama_turn if prov == "ollama" else _stream_openai_turn
        for round_idx in range(max_tool_rounds + 1):
            allow_tools = round_idx < max_tool_rounds
            gen = turn_fn(url, key, model, conv, temperature=temperature, enable_tools=allow_tools)
            assistant_msg = None
            while True:
                try:
                    ev = next(gen)
                    yield _sse(ev)
                except StopIteration as stop:
                    assistant_msg = stop.value
                    break

            conv.append(assistant_msg)
            tool_calls = (assistant_msg.get("tool_calls") or []) if allow_tools else []
            if not tool_calls:
                break

            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                parsed_args, args_error = _parse_tool_args(raw_args)

                # 同轮内若刚用 run_fast_dft（含 tzvp）算完分子，自动向后续 predict_device_pv 透传最新分子能级，防保留旧输入
                if not args_error and tname == "predict_device_pv" and recent_dft_by_can:
                    smis_arg = parsed_args.get("smiles_list")
                    if isinstance(smis_arg, str):
                        smis_arg = [smis_arg]
                    if isinstance(smis_arg, list) and smis_arg:
                        h_ov = list(parsed_args.get("homo_list") or [])
                        l_ov = list(parsed_args.get("lumo_list") or [])
                        d_ov = list(parsed_args.get("dipole_list") or [])
                        changed = False
                        for i_s, s_raw in enumerate(smis_arg):
                            hit_dft = recent_dft_by_can.get(_canon_smi_safe(str(s_raw)))
                            if not hit_dft:
                                continue
                            while len(h_ov) <= i_s:
                                h_ov.append(None)
                            while len(l_ov) <= i_s:
                                l_ov.append(None)
                            while len(d_ov) <= i_s:
                                d_ov.append(None)
                            if h_ov[i_s] is None and hit_dft.get("HOMO_eV") is not None:
                                h_ov[i_s] = hit_dft["HOMO_eV"]
                                changed = True
                            if l_ov[i_s] is None and hit_dft.get("LUMO_eV") is not None:
                                l_ov[i_s] = hit_dft["LUMO_eV"]
                                changed = True
                            if d_ov[i_s] is None and hit_dft.get("dipole_D") is not None:
                                d_ov[i_s] = hit_dft["dipole_D"]
                                changed = True
                        if changed:
                            parsed_args = {**parsed_args, "homo_list": h_ov, "lumo_list": l_ov, "dipole_list": d_ov}

                yield _sse({"type": "tool_start", "name": tname, "args": parsed_args})
                if args_error:
                    print(f"[chat_runtime] tool={tname} ARGS_ERROR: {args_error} raw={str(raw_args)[:160]}", file=sys.stderr, flush=True)
                    result = {"error": args_error}
                    audit_tools.append({"name": tname, "args": parsed_args, "error": args_error})
                    yield _sse({"type": "tool_result", "name": tname, "data": result})
                    conv.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_0"),
                        "name": tname,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
                    continue
                import queue as _q
                import threading as _th

                ev_q: _q.Queue = _q.Queue()
                res_box: dict[str, Any] = {}

                def _worker() -> None:
                    try:
                        res_box["result"] = _execute_local_tool(
                            tname,
                            parsed_args,
                            brief,
                            active_session_id,
                            on_progress=lambda m: ev_q.put(("progress", str(m))),
                        )
                    except Exception as exc:                  # noqa: BLE001
                        import traceback
                        print(f"[chat_runtime] tool={tname} EXCEPTION: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                        traceback.print_exc(file=sys.stderr)
                        res_box["result"] = {"error": f"工具执行失败: {type(exc).__name__}: {str(exc)[:180]}"}
                    finally:
                        ev_q.put(("done", None))

                worker = _th.Thread(target=_worker, daemon=True)
                worker.start()
                while True:
                    try:
                        kind, payload = ev_q.get(timeout=10.0)
                    except _q.Empty:
                        yield ": keepalive\n\n"
                        continue
                    if kind == "progress":
                        yield _sse({"type": "tool_progress", "name": tname, "message": payload})
                    elif kind == "done":
                        break
                worker.join(timeout=1.0)
                result = res_box.get("result") or {"error": "工具未返回结果"}

                if isinstance(result, dict):
                    if result.get("session_id"):
                        active_session_id = result["session_id"]
                    if tname == "run_fast_dft":
                        for it in result.get("items") or []:
                            if isinstance(it, dict) and not it.get("error") and it.get("smiles"):
                                recent_dft_by_can[_canon_smi_safe(it["smiles"])] = {
                                    "HOMO_eV": it.get("HOMO_eV"),
                                    "LUMO_eV": it.get("LUMO_eV"),
                                    "dipole_D": it.get("dipole_D"),
                                }
                comp_txt = _compact_for_llm(tname, result)
                audit_tools.append({
                    "name": tname,
                    "args": parsed_args,
                    "error": result.get("error") if isinstance(result, dict) else None,
                    "compact": comp_txt[:600],
                })

                yield _sse({"type": "tool_result", "name": tname, "data": result})
                conv.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", "call_0"),
                    "name": tname,
                    "content": comp_txt,
                })

        _append_chat_audit({"model": model, "user": last_user_msg, "brief": brief, "tools": audit_tools})
        yield _sse({"type": "done", "session_id": active_session_id})
    except Exception as exc:                                  # noqa: BLE001
        _append_chat_audit({"model": model, "user": last_user_msg, "brief": brief, "tools": audit_tools, "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
        yield _sse({"type": "error", "message": f"对话服务异常：{type(exc).__name__}: {str(exc)[:240]}"})
