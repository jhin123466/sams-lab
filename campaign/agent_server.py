"""agent_server.py — SAMs Discovery OpenAPI 工具服务器（v3.5，落地 ADR-0001～0010）。

核心契约：
  - 三条设计路线（quick_design / explore_sams / stepwise_design）统一接收 DesignBrief；
  - 单一计算口径：perovskite_vbm 非对称紧对齐 [VBM+0.01, VBM+0.10] eV + GFN2-xTB 几何上的 MACE-MDP 矢量偶极（整分子筛选取模长，ADR-0011）+ logP 双边窗口；
  - 严格真 DFT 优先边界（972 唯一分子：269 文献库全覆写 + 821 DFT 库 + 19 裸核 + 20 历史回收 G16 + 本机 PySCF 验真回流，全量含 LUMO）；
  - 物理指标视图：隐藏黑盒 fitness 小数、weakest、pool_size、cid 及杂口径原文献 HOMO/LUMO；单结 SQ 极限（33.7%）显式标注；
  - 步进协同设计维护持久化 DesignSession（跨轮去重 + 钦点 Shortlist + 独立 unpin/reject）与三档取代模式；
  - 合成审查采用轻量图拓扑 + 结构化断键摘要 + 大模型逆合成推断（ADR-0010）；新增 GFN2-xTB 3D 构象接口。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor

HERE = Path(__file__).resolve().parent
BOARDS_DIR = HERE / "boards"
STATIC_MOLS = HERE / "cache" / "ui_mols"
STATIC_MOLS.mkdir(parents=True, exist_ok=True)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import agent_core as AC          # noqa: E402
import board as B                # noqa: E402
import chat_runtime as CHAT      # noqa: E402
import core_registry as CR       # noqa: E402
import design_session as DS      # noqa: E402
import dft_truth as DT           # noqa: E402
import mechanism_kb as MKB       # noqa: E402
import ref_kb                    # noqa: E402
import score as S                # noqa: E402
from design_brief import DesignBrief, format_physical_item  # noqa: E402

FRONTEND_DIST = HERE.parent / "frontend" / "dist"

HOST = os.environ.get("SAMS_AGENT_HOST", "127.0.0.1")  # set 0.0.0.0 explicitly to expose on LAN
PORT = int(os.environ.get("SAMS_AGENT_PORT", "8000"))
PUBLIC_BASE = os.environ.get("SAMS_AGENT_PUBLIC_BASE", f"http://127.0.0.1:{PORT}")

app = FastAPI(
    title="SAMs Discovery Tools",
    version="3.0.0",
    description=(
        "钙钛矿 SAM 空穴传输分子自主发现工具集（19 类平面/非平面/异构母核、固定膦酸/羧酸锚定、"
        "已有库与母核统一采用 B3LYP/def2-SVP 真 DFT 指标，新生成分子采用代理模型预测并显式标注口径）。"
    ),
    servers=[{"url": PUBLIC_BASE}],
)
_CORS_ENV = os.environ.get("SAMS_CORS_ORIGINS", "*").strip()
_CORS_ORIGINS = [x.strip() for x in _CORS_ENV.split(",") if x.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=(_CORS_ORIGINS != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static/mols", StaticFiles(directory=str(STATIC_MOLS)), name="mols")


def _mol_png_url(smiles: str, size: tuple[int, int] = (420, 280), prefix: str = "") -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    h = hashlib.sha1(smiles.encode("utf-8")).hexdigest()[:14]
    out = STATIC_MOLS / f"{prefix}{h}.png"
    if not out.is_file():
        rdDepictor.Compute2DCoords(mol)
        img = Draw.MolToImage(mol, size=size)
        tmp = out.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.png.tmp")
        try:
            img.save(str(tmp), format="PNG")
            os.replace(tmp, out)
        except Exception:                             # noqa: BLE001
            tmp.unlink(missing_ok=True)
            if not out.is_file():
                img.save(str(out))
    return f"/static/mols/{prefix}{h}.png"


def _latest_cid() -> Optional[str]:
    if not BOARDS_DIR.is_dir():
        return None
    cands = []
    for d in BOARDS_DIR.iterdir():
        bp = d / "board.json"
        if bp.is_file():
            cands.append((d.name, bp.stat().st_mtime))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[1])
    return cands[0][0]


def _pack_top_molecules(cid: str, top_n: int = 3, goal: Optional[dict] = None) -> dict:
    """将最近探索结果打包为物理指标视图（ADR-0008：隐藏 fitness / weakest / pool_size / cid）。"""
    bp = BOARDS_DIR / cid / "board.json"
    if not bp.is_file():
        return {"error": "未找到对应的探索记录"}
    b = B.load(bp)
    g = goal or b.get("goal") or S.load_goal(HERE / "goal_start.json")
    pool = [r for r in B.read_pool(bp) if not r.get("error")]
    # 先对全池统一应用真 DFT 优先层并按最新口径重算 fitness，再排序切 Top-N（避免代理误差把真 DFT 优解挤出前排）
    for r in pool:
        if DT.apply_to_row(r):
            S.compose([r], g, source="xtb")
    pool.sort(key=lambda r: -float(r.get("fitness") or -1))
    top_n = max(1, min(top_n, 6))

    picks = []
    img_blocks = []
    for idx, r in enumerate(pool[:top_n], 1):
        smi = r.get("smiles", "")
        core = B.core_of(smi)
        if not r.get("nearest_known") and smi:
            r["nearest_known"] = ref_kb.nearest(smi).get("nearest_known", "")
        url = _mol_png_url(smi)
        picks.append(format_physical_item(r, g, rank=idx, core=core, image_url=url))
        if url:
            img_blocks.append(f"![#{idx} {core}]({url})")

    conc = (b.get("core_concentration") or {}).get("counts") or {}
    return {
        "cores_covered": list(conc.keys()),
        "top_molecules": picks,
        "markdown_images": "\n".join(img_blocks),
        "display_hint": (
            "请以物理指标视图向用户呈现最优候选分子（HOMO、偶极矩 D、logP、SA、达标状态与 2D 结构图），"
            "不要展示内部综合小数分或调度编号。"
        ),
    }


_PA_SMARTS = Chem.MolFromSmarts("[PX4](=O)([OX2H])[OX2H]")
_CA_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2H]")
_CA_ANION_SMARTS = Chem.MolFromSmarts("[CX3](=O)[O-]")
_DFT_821_CACHE: Optional[list[dict]] = None
_DFT_821_LOCK = threading.Lock()

# 启动时预先注册扩展母核，防止先调 draw_molecules/mol_3d 时 board.core_of 将扩展核误缓存为 "?"
try:
    CR.register_cores()
except Exception:                                     # noqa: BLE001
    pass


def _match_anchor(smi: str, anc_pref: str, anc_col: str = "") -> bool:
    p = (anc_pref or "any").strip().lower()
    if p in ("any", ""):
        return True
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is not None:
        has_pa = mol.HasSubstructMatch(_PA_SMARTS)
        has_ca = mol.HasSubstructMatch(_CA_SMARTS) or mol.HasSubstructMatch(_CA_ANION_SMARTS)
        if p in ("phosphonic", "pa"):
            return has_pa and not has_ca
        if p in ("carboxylic", "ca"):
            return has_ca and not has_pa
    if p in ("phosphonic", "pa"):
        return "phosphonic" in anc_col.lower()
    if p in ("carboxylic", "ca"):
        return "carboxyl" in anc_col.lower()
    return True


def _aliphatic_chain_carbons(ch_smi: str) -> Optional[int]:
    """用 RDKit 精确统计 N-支链中连接锚定基团前的脂肪碳数，不受 Cl/其他元素字符干扰。"""
    clean = (ch_smi or "").replace("[13CH3]", "C").replace("[13C]", "C").replace("*", "C")
    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        return None
    # 去掉 [13CH3] 占位映射产生的 1 个锚接标记碳以及羧酸羰基碳
    has_ca = mol.HasSubstructMatch(_CA_SMARTS)
    aliph_c = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and not a.GetIsAromatic())
    # 占位标记 [13CH3]/[*] 引入 1 个碳；若带 -COOH，羰基碳不算烷基链碳
    return max(0, aliph_c - 1 - (1 if has_ca else 0))


def _disconnection_summary(mol, core: str, site: Optional[str], subs: list[str]) -> dict:
    """为 LLM 逆合成推断提供零截断、结构化的环系与关键可断键摘要。"""
    ri = mol.GetRingInfo()
    n_rings = ri.NumRings()
    n_arom_rings = sum(1 for r in ri.AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r))
    het = {}
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym not in ("C", "H"):
            het[sym] = het.get(sym, 0) + 1
    key_bonds = []
    for b in mol.GetBonds():
        if b.IsInRing():
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        s1, s2 = a1.GetSymbol(), a2.GetSymbol()
        if (s1 == "N" and a1.IsInRing() and s2 == "C" and not a2.IsInRing()) or (
            s2 == "N" and a2.IsInRing() and s1 == "C" and not a1.IsInRing()
        ):
            key_bonds.append("N(core)-C(alkyl) [N-alkylation]")
        elif a1.GetIsAromatic() and a2.GetIsAromatic():
            key_bonds.append("C(Ar)-C(Ar) [Suzuki/cross-coupling]")
        elif (a1.GetIsAromatic() and s2 in ("F", "Cl", "Br", "I")) or (
            a2.GetIsAromatic() and s1 in ("F", "Cl", "Br", "I")
        ):
            hal = s2 if s2 in ("F", "Cl", "Br", "I") else s1
            key_bonds.append(f"C(Ar)-{hal} [halogenated precursor / halogenation]")
        elif (a1.GetIsAromatic() and s2 in ("O", "S")) or (a2.GetIsAromatic() and s1 in ("O", "S")):
            h_el = s2 if s2 in ("O", "S") else s1
            key_bonds.append(f"C(Ar)-{h_el}R [ether/thioether]")
    anchor_type = "phosphonic" if mol.HasSubstructMatch(_PA_SMARTS) else (
        "carboxylic" if mol.HasSubstructMatch(_CA_SMARTS) else "other"
    )
    return {
        "core": core,
        "site": site or "-",
        "subs": subs,
        "anchor": anchor_type,
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "rings_total": n_rings,
        "rings_aromatic": n_arom_rings,
        "heteroatoms": het,
        "key_disconnections": sorted(set(key_bonds))[:8],
    }


# ------------------------------------------------------------------ Pydantic 请求模型（统一 DesignBrief）

class QuickDesignReq(DesignBrief):
    core_pref: str = Field("", description="可选母核关键词偏好，如 carbazole、phenothiazine、benzofurocarbazole、spiro_acridine")
    top_n: int = Field(4, ge=1, le=8, description="返回最优分子数量，默认 4")


class ExploreReq(DesignBrief):
    limit: int = Field(30, ge=6, le=60, description="送入 3D xTB+GPU 精算的候选分子数，默认 30（经 VBM 预选 5–6 核与 2D 预筛后，每核稳定分得 5 个高潜力候选）")
    rounds: int = Field(1, ge=1, le=3, description="探索轮数，默认 1")
    cores: list[str] = Field(
        default_factory=lambda: ["all"],
        description="启用母核列表；默认 ['all'] 启动三段物理漏斗（按 19 核真 DFT 基准自动预选 VBM 可达 Top 6 母核）；也可显式指定母核名覆盖预选",
    )
    max_auto_cores: int = Field(6, ge=2, le=19, description="当 cores=['all'] 时第 1 段漏斗自动预选的母核上限，默认 6")
    top_n: int = Field(4, ge=1, le=6, description="返回前几个最优分子，默认 4")


class StepwiseReq(DesignBrief):
    session_id: Optional[str] = Field(None, description="可选会话 ID；续接同一会话自动跨轮去重并继承 Shortlist 与否决记录")
    core: str = Field("carbazole", description="选定的基准母核（见 list_core_benchmarks）")
    chain_carbons: int = Field(4, ge=1, le=8, description="烷基链碳数（如 2、3、4、6），默认 4")
    substitution_mode: Literal["symmetric", "mono", "asymmetric"] = Field(
        "symmetric",
        description="取代模式：symmetric（对称双取代，默认）| mono（单取代）| asymmetric（非对称双取代）",
    )
    preferred_subs: list[str] = Field(default_factory=list, description="指定保留的取代基列表，如 ['F']、['Cl']、['Ph']、['OMe']；指定后只生成该取代基的不同位点异构体，绝不混入其他取代基")
    strict_subs: bool = Field(True, description="是否严格锁定 preferred_subs（默认 True，做位点扫描时绝不用其他取代基凑数）")
    exclude_subs: list[str] = Field(default_factory=list, description="需要排除的取代基关键词，如 ['Br', 'I', 'SMe', 'SO2Me']")
    pin_smiles: list[str] = Field(default_factory=list, description="本轮用户钦点加入 Shortlist 的 SMILES")
    reject_smiles: list[str] = Field(default_factory=list, description="本轮用户明确否决的 SMILES")
    batch_size: int = Field(10, ge=4, le=20, description="本步生成并计算指标的分子数，默认 10")
    top_n: int = Field(4, ge=1, le=10, description="重点展示的最优分子数，默认 4")


class ShortlistUpdateReq(BaseModel):
    session_id: str = Field(..., description="目标 DesignSession ID")
    pin_smiles: list[str] = Field(default_factory=list, description="加入 Shortlist 的 SMILES")
    unpin_smiles: list[str] = Field(default_factory=list, description="仅移出 Shortlist（不永久拉黑）的 SMILES")
    reject_smiles: list[str] = Field(default_factory=list, description="从 Shortlist 移除并记入否决的 SMILES")
    reject_motifs: list[str] = Field(default_factory=list, description="记入会话否决列表的取代基关键词")


class BestMolsReq(BaseModel):
    top_n: int = Field(3, ge=1, le=6, description="返回最优分子数量，默认 3")


class DrawReq(BaseModel):
    smiles_list: list[str] = Field(..., description="要绘制 2D 结构图的 SMILES 列表（最多 6 个）")


class Mol3DReq(BaseModel):
    smiles: str = Field(..., description="要获取 3D 平衡构象的 SMILES")
    title: Optional[str] = Field(None, description="可选分子显示名")


class ScoreReq(DesignBrief):
    smiles_list: list[str] = Field(..., description="要计算 HOMO/偶极/logP/SA/新颖度的 SMILES 列表（最多 6 个）")


class FastDFTReq(DesignBrief):
    smiles_list: list[str] = Field(..., description="要执行本机 PySCF 快速真 DFT 单点计算的 SMILES 列表（每次最多 3 个）")
    mode: Literal["fast", "exact", "tzvp"] = Field(
        "fast",
        description="计算档位：fast（RI-B3LYP/def2-SVP，默认 15-45s）| exact（精确 B3LYP/def2-SVP）| tzvp（RI-B3LYP/def2-TZVP）",
    )
    force: bool = Field(False, description="若已命中本地真 DFT 库是否强制重算（默认 False，直接秒回已有真值）")


class DeviceCalibRecord(BaseModel):
    smiles: str = Field(..., description="同实验室已测 SAM 的 SMILES")
    name: Optional[str] = Field(None, description="可选分子名称")
    Voc_V: float = Field(..., ge=0.4, le=1.5, description="实测开路电压 Voc (V)")
    FF_pct: float = Field(..., ge=30.0, le=92.0, description="实测填充因子 FF (%)")
    Jsc_mA_cm2: Optional[float] = Field(None, ge=5.0, le=45.0, description="可选实测短路电流密度 Jsc (mA/cm²)")
    PCE_pct: Optional[float] = Field(None, ge=1.0, le=35.0, description="可选实测 PCE (%)")


class DevicePVReq(DesignBrief):
    smiles_list: list[str] = Field(..., description="要进行分子→器件多尺度物理评估的 SAM SMILES 列表（最多 10 个）")
    names: list[str] = Field(default_factory=list, description="可选与 smiles_list 一一对应的分子名称")
    homo_list: list[Optional[float]] = Field(default_factory=list, description="可选与 smiles_list 一一对应的实算/指定分子 HOMO (eV)，传入时优先覆盖默认查表值")
    lumo_list: list[Optional[float]] = Field(default_factory=list, description="可选与 smiles_list 一一对应的实算/指定分子 LUMO (eV)，传入时优先覆盖默认查表值")
    dipole_list: list[Optional[float]] = Field(default_factory=list, description="可选与 smiles_list 一一对应的实算/指定分子偶极 (D)")
    eg_eV: float = Field(1.55, ge=1.15, le=2.10, description="目标钙钛矿带隙 Eg (eV)，默认 1.55")
    substrate: Literal["ITO", "ITO/NiOx", "FTO"] = Field(
        "ITO",
        description="空穴侧衬底体系：ITO（裸导电玻璃，默认）| ITO/NiOx（连续 p 型 NiOx 缓冲层）| FTO",
    )
    solver: Literal["pdd"] = Field(
        "pdd",
        description="器件求解器：统一采用 1B 纯 Python 1D Scharfetter-Gummel PDD 偏微分方程（~0.5 s/分子）",
    )
    phi_cath_eV: float = Field(4.20, ge=3.60, le=4.80, description="电子传输层/阴极功函 (eV)，如 C60 约 4.20–4.24 eV")
    control_jsc: Optional[float] = Field(None, ge=5.0, le=45.0, description="可选同实验室 Control 器件 Jsc (mA/cm²)，用于光学 f_eqe 对齐（不拟合 SAM）")
    calibration_data: list[DeviceCalibRecord] = Field(
        default_factory=list,
        description="可选同实验室 >=3 个实测 SAM 数据；传入后仅拟合 3 个全局工艺常数（voc_shift/s_pin/R_s_ext）并输出严格留一法 LOSO 误差",
    )


class SearchKBReq(BaseModel):
    query: str = Field("", description="按分子名或母核检索，如 phenothiazine、carbazole、benzofurocarbazole")
    smiles: Optional[str] = Field(None, description="可选，计算该 SMILES 与 269 文献库的最大相似度")
    top_k: int = Field(5, ge=1, le=10, description="返回条数，默认 5")


class SearchMechReq(BaseModel):
    query: str = Field(..., description="机理/文献证据检索问题或关键词（支持中英混合、分子名如 4PADCB/MeO-2PACz/PTZ-CPA 或 DOI）")
    top_k: int = Field(6, ge=1, le=15, description="返回机理证据条数，默认 6")
    basis: Optional[list[str]] = Field(None, description="可选依据类型过滤：this_work_measured / this_work_calculated / author_derived / author_claim / cited_from_other_work / figure_read")
    paper_ids: Optional[list[str]] = Field(None, description="可选论文编号过滤，如 ['P01', 'P02']")
    claim_types: Optional[list[str]] = Field(None, description="可选机理类型过滤：rationale / effect / limitation / comparison / mechanism")


class CalReq(BaseModel):
    family: str = Field("", description="可选过滤取代基族，如 CF3、SO2Me、CN")


class SynthReq(BaseModel):
    smiles_list: list[str] = Field(..., description="要评估合成可行性与关键偶联步骤的 SMILES 列表（最多 4 个）")


class ChatStreamReq(BaseModel):
    messages: list[dict] = Field(..., description="对话历史 [{role, content}]")
    model: str = Field("deepseek-chat", description="模型 ID（默认标准 OpenAI 兼容 deepseek-chat）")
    provider: str = Field("openai", description="openai（标准兼容协议，默认）| ollama")
    base_url: str = Field("", description="自定义 API Base URL（可选，支持裸域名自动补 /v1）")
    temperature: float = Field(0.25, ge=0.0, le=1.5, description="采样温度")
    brief: Optional[DesignBrief] = Field(None, description="当前设计任务书")
    session_id: Optional[str] = Field(None, description="当前步进协同会话 ID")


class DiscoverModelsReq(BaseModel):
    provider: Literal["openai", "ollama"] = Field("openai", description="接口协议：openai | ollama")
    base_url: str = Field(..., description="API Base URL")


# ------------------------------------------------------------------ 独立前端 API 与 OpenAPI 工具端点

@app.get("/", include_in_schema=False)
def root():
    idx = FRONTEND_DIST / "index.html"
    if idx.is_file():
        return FileResponse(str(idx))
    return {"service": "SAMs Discovery Tools", "version": "3.0.0", "status": "ok", "openapi": "/openapi.json"}


@app.get("/api/models", include_in_schema=False)
def api_models():
    return {"models": CHAT.available_models()}


@app.post("/api/models/discover", include_in_schema=False)
def api_models_discover(req: DiscoverModelsReq, x_api_key: Optional[str] = Header(default=None)):
    return CHAT.discover_models(req.provider, req.base_url, x_api_key or "")


@app.post("/api/chat/stream", include_in_schema=False)
def api_chat_stream(req: ChatStreamReq, x_api_key: Optional[str] = Header(default=None)):
    brief_dict = req.brief.model_dump() if req.brief is not None else DesignBrief().model_dump()
    gen = CHAT.stream_agent_chat(
        req.messages,
        model=req.model,
        provider=req.provider,
        base_url=req.base_url,
        api_key=x_api_key or "",
        temperature=req.temperature,
        brief=brief_dict,
        session_id=req.session_id,
    )
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health", include_in_schema=False)
def health():
    pyscf_dir = str(HERE.parent / "skills" / "pyscf-dft")
    if pyscf_dir not in sys.path:
        sys.path.insert(0, pyscf_dir)
    try:
        import pyscf_dft as PYT
        pyscf_ok = PYT.is_available()
    except Exception:                                 # noqa: BLE001
        pyscf_ok = False
    return {
        "status": "ok",
        "cores_count": len(CR.EXTRA_CORES) + 2,
        "extra_cores": list(CR.EXTRA_CORES.keys()),
        "dft_truth": DT.stats(),
        "mechanism_kb": MKB.stats(),
        "pyscf_available": pyscf_ok,
    }


@app.get("/tools/list_core_benchmarks", summary="获取主要骨架的真 DFT 基准性质表与小画幅结构图")
def list_core_benchmarks():
    """返回全部可用母核（含平面并环与非平面/非对称抗聚集核）的基准 HOMO/LUMO/Gap/偶极矩与小画幅缩略图，供步进设计由人自主选核。"""
    p = HERE / "data" / "core_dft_benchmarks.json"
    if not p.is_file():
        return {"error": "尚未生成 core_dft_benchmarks.json，请先运行 calc_core_benchmarks.py"}
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = [
        "| 结构缩略图 | 母核 (`core`) | 中文名 | 构型 | HOMO (eV) | LUMO (eV) | Gap (eV) | 偶极 (D) | 口径 |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for it in data.get("cores") or []:
        turl = _mol_png_url(it.get("smiles", ""), size=(180, 120), prefix="thumb_")
        it["thumb_url"] = turl
        img_cell = f"![{it['core']}]({turl})" if turl else "-"
        homo_v = it.get("dft_homo_eV") if it.get("dft_homo_eV") is not None else it.get("est_homo_eV")
        dip_v = it.get("dft_dipole_D") if it.get("dft_dipole_D") is not None else it.get("est_dipole_D")
        lumo_s = f"{it['dft_lumo_eV']}" if it.get("dft_lumo_eV") is not None else "-"
        gap_s = f"{it['dft_gap_eV']}" if it.get("dft_gap_eV") is not None else "-"
        src = it.get("source") or "B3LYP/def2-SVP"
        gcls = it.get("geometry_class") or "平面并环"
        rows.append(
            f"| {img_cell} | `{it['core']}` | {it['name_cn']} | {gcls} | "
            f"{homo_v if homo_v is not None else '-'} | {lumo_s} | {gap_s} | "
            f"{dip_v if dip_v is not None else '-'} | {src} |"
        )
    data["markdown_table"] = "\n".join(rows)
    data["instruction"] = (
        "请直接原样输出 markdown_table（含小画幅缩略图与统一基准数值），"
        "由用户自主选定母核、烷基链长与取代模式（symmetric / mono / asymmetric），不要替用户选核。"
    )
    return data


@app.post("/tools/quick_design", summary="路线1·快速设计：按 DesignBrief 统一检索 269 文献库与 821 DFT 库")
def quick_design(req: QuickDesignReq):
    """快速设计路线：按同一份 DesignBrief 与 score.py 物理评分统一检索 269 只读文献库（自算缓存，彻底隐藏杂口径原文献 HOMO/LUMO）与 821 DFT 库。"""
    sa_dir = str(HERE.parent / "skills" / "sa-score")
    lp_dir = str(HERE.parent / "skills" / "mol-logp")
    for d in (sa_dir, lp_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    from mol_logp import logp as calc_logp
    from sa_score import sa

    CR.register_cores()
    goal = req.to_goal(S.load_goal(HERE / "goal_start.json"))
    core_kw = req.core_pref.strip().lower()

    # 1) 检索 269 文献库（使用统一 B3LYP/def2-SVP 真 DFT 优先库，绝不输出杂口径原文献 HOMO/LUMO）
    import structural as ST
    lit_db = ref_kb.merged_db()
    lit_rows = []
    for x in lit_db:
        if core_kw and core_kw not in (x.get("backbone") or "").lower():
            continue
        if not _match_anchor(x["smiles"], req.anchor, x["anchor"]):
            continue
        ann = ST.annotate(x["smiles"])
        r = {
            "smiles": x["smiles"],
            "HOMO_eV": x.get("HOMO_eV"),
            "LUMO_eV": x.get("LUMO_eV"),
            "gap_eV": x.get("gap_eV"),
            "dipole_xtb_D": x.get("dipole_xtb_D"),
            "axial_cos": x.get("axial_cos"),
            "SA": x.get("SA"),
            "logP": x.get("logP"),
            "sim_max": 0.0,
            "site": ann.get("site") or "-",
            "subs_named": ",".join(ann.get("subs") or []) or "-",
            "metric_source": x.get("metric_source") or "surrogate_pred",
            "dft_source": x.get("dft_source") or "",
            "_meta": x,
        }
        if r["SA"] in (None, ""):
            sv, _ = sa(x["smiles"])
            r["SA"] = round(float(sv), 3) if sv is not None else ""
        if r["logP"] in (None, ""):
            lp, _ = calc_logp(x["smiles"])
            r["logP"] = round(float(lp), 3) if lp is not None else ""
        lit_rows.append(r)

    # 269 文献库已全量覆写 B3LYP/def2-SVP 真值，按真值直接打分（绕开代理线性校准偏移）
    lit_goal = {**goal, "dipole_cal": {"xtb": [1.0, 0.0]}}
    if lit_rows and not any(r.get("dipole_xtb_D") not in (None, "") for r in lit_rows):
        lit_goal["dipole_mode"] = "off"
    S.compose(lit_rows, lit_goal, source="xtb")
    lit_rows.sort(
        key=lambda r: (
            -float(r.get("fitness") or 0),
            -(r["_meta"].get("n_devices") or 0),
            -(r["_meta"].get("pce_median") or 0),
        )
    )

    top_lit_slice = lit_rows[:req.top_n]
    need_dip_smis = [r["smiles"] for r in top_lit_slice if r.get("dipole_xtb_D") in (None, "")]
    if need_dip_smis:
        try:
            import scorer
            filled = scorer.score_smiles(need_dip_smis, backend="local")
            by_s = {x["smiles"]: x for x in filled if not x.get("error")}
            for r in top_lit_slice:
                hit = by_s.get(r["smiles"])
                if hit and hit.get("dipole_xtb_D") not in (None, ""):
                    r["dipole_xtb_D"] = hit["dipole_xtb_D"]
            lit_goal_filled = {**lit_goal, "dipole_mode": goal.get("dipole_mode", "gate")}
            S.compose(top_lit_slice, lit_goal_filled, source="xtb")
            lit_goal = lit_goal_filled
        except Exception:                             # noqa: BLE001
            pass

    lit_top = []
    for idx, r in enumerate(top_lit_slice, 1):
        meta = r["_meta"]
        url = _mol_png_url(meta["smiles"])
        lit_top.append(
            format_physical_item(
                r, lit_goal, rank=idx,
                core=meta["backbone"] or B.core_of(meta["smiles"]),
                image_url=url,
                extra={
                    "name": meta["name"],
                    "anchor": meta["anchor"] or "-",
                    "n_devices": meta["n_devices"],
                    "pce_median": meta["pce_median"],
                    "pce_best": meta["pce_best"],
                    "architecture": meta.get("architecture", "single_junction"),
                    "above_sq_limit": bool(meta.get("above_sq_limit", False)),
                    "source": "269_ref_self_scored",
                },
            )
        )

    # 2) 检索 821 统一 B3LYP/def2-SVP DFT 库（首次加锁内存预建真实 SA/logP/core/sim_max，绝不硬编码）
    global _DFT_821_CACHE
    from janusfc import filter as _jf
    if _DFT_821_CACHE is None:
        with _DFT_821_LOCK:
            if _DFT_821_CACHE is None:
                dft_csv = HERE / "data" / "tm_pass_821.csv"
                cache_rows = []
                if dft_csv.is_file():
                    with dft_csv.open(newline="", encoding="utf-8-sig") as fh:
                        for r in csv.DictReader(fh):
                            smi = (r.get("smiles") or "").strip()
                            if not smi:
                                continue
                            try:
                                homo = float(r.get("dft_homo_eV") or "")
                                dip = float(r.get("dft_dipole_D") or "")
                            except ValueError:
                                continue
                            if not (math.isfinite(homo) and math.isfinite(dip)):
                                continue
                            lumo_v = None
                            gap_v = None
                            try:
                                raw_lumo = r.get("dft_lumo_eV")
                                if raw_lumo not in (None, ""):
                                    lv = float(raw_lumo)
                                    if math.isfinite(lv):
                                        lumo_v = lv
                                        gap_v = round(lv - homo, 4)
                            except ValueError:
                                pass
                            mol = Chem.MolFromSmiles(smi)
                            cname, _ = _jf.identify_core(mol) if mol else (None, None)
                            sv, _ = sa(smi)
                            lp, _ = calc_logp(smi)
                            near = ref_kb.nearest(smi)
                            cache_rows.append({
                                "smiles": smi,
                                "HOMO_eV": homo,
                                "LUMO_eV": lumo_v,
                                "gap_eV": gap_v,
                                "dipole_xtb_D": dip,
                                "metric_source": "dft_B3LYP_def2SVP",
                                "dft_source": "821_dft_B3LYP_def2SVP",
                                "site": r.get("site") or "-",
                                "subs_named": r.get("subs") or r.get("fam") or "-",
                                "SA": round(float(sv), 2) if sv is not None else "",
                                "logP": round(float(lp), 2) if lp is not None else "",
                                "sim_max": near.get("sim_max"),
                                "nearest_known": near.get("nearest_known") or "",
                                "_cname": cname or "other",
                            })
                _DFT_821_CACHE = cache_rows

    dft_rows = [
        dict(r) for r in (_DFT_821_CACHE or [])
        if _match_anchor(r["smiles"], req.anchor)
        and (not core_kw or core_kw in (r.get("_cname") or "").lower())
    ]

    dft_goal = {**goal, "dipole_cal": {"xtb": [1.0, 0.0]}}
    S.compose(dft_rows, dft_goal, source="xtb")
    dft_rows.sort(key=lambda r: -float(r.get("fitness") or -1))
    shortlist_dft = dft_rows[:req.top_n]

    dft_top = []
    for idx, r in enumerate(shortlist_dft[:req.top_n], 1):
        url = _mol_png_url(r["smiles"])
        dft_top.append(
            format_physical_item(
                r, dft_goal, rank=idx,
                core=r.get("_cname") or "other",
                image_url=url,
                extra={"source": "821_dft_B3LYP_def2SVP"},
            )
        )

    imgs = []
    for x in lit_top[:2]:
        if x.get("image_url"):
            imgs.append(f"![文献 {x['name']}]({x['image_url']})")
    for i, x in enumerate(dft_top[:2], 1):
        if x.get("image_url"):
            imgs.append(f"![DFT库 #{i} {x['core']}]({x['image_url']})")

    return {
        "route": "quick_design",
        "brief": req.summary_dict(),
        "disclaimer": ref_kb.CALIBRATION_DISCLAIMER,
        "literature_matches": lit_top,
        "dft_library_matches": dft_top,
        "markdown_images": "\n".join(imgs),
        "next_hint": "可直接采用上述候选分子，或增删取代基微调后调用 score_smiles / check_synthesizability 验算。",
    }


def _explore_sams_impl(req: ExploreReq, on_progress=None):
    """路线 2 内部实现（接受可选 on_progress 回调，不向 OpenAPI 暴露）。"""
    def _emit(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    cid = f"session_{uuid.uuid4().hex[:6]}"
    goal = req.to_goal(S.load_goal(HERE / "goal_start.json"))
    goal["anchor"] = req.anchor

    funnel_meta: dict = {"mode": "explicit_cores", "total_pool": len(CR.EXTRA_CORES) + 2}
    if not req.cores or req.cores == ["all"]:
        sel = CR.select_cores_for_vbm(req.perovskite_vbm, max_cores=req.max_auto_cores)
        selected_cores = sel["selected_cores"]
        funnel_meta = {"mode": "auto_vbm_funnel", **sel}
    else:
        selected_cores = [c.strip() for c in req.cores if c and c.strip()]
        funnel_meta["selected_cores"] = selected_cores

    _emit(f"漏斗 1/3：VBM {req.perovskite_vbm:.2f} eV 预选 {len(selected_cores)} 核（{', '.join(selected_cores[:3])}…）")
    goal["allowed_cores"] = selected_cores
    extra_needed = [c for c in selected_cores if c in CR.EXTRA_CORES]

    _emit(f"漏斗 2/3 & 3/3：2D 物理预筛 + 6 线程 xTB/GPU 精算 {req.limit} 个候选（约 25–50s）…")
    out_run, _ = AC._tool_run_campaign_round(
        cid=cid,
        rounds=req.rounds,
        limit=req.limit,
        extra_cores=extra_needed,
        resume=False,
        use_llm_screen=False,
        validate=0,
        goal_overrides=goal,
    )
    _emit("精算完成，正在按 HOMO 先中排序并渲染结构卡片…")
    res = _pack_top_molecules(cid, top_n=req.top_n, goal=goal)
    res["route"] = "explore_sams"
    res["brief"] = req.summary_dict()
    # 附带三段漏斗透明摘要
    ledger_last = (out_run.get("ledger") or [{}])[-1]
    res["funnel_summary"] = {
        **funnel_meta,
        "scored_3d_limit": req.limit,
        "round_seconds": ledger_last.get("s"),
    }
    return res


@app.post("/tools/explore_sams", summary="路线2·完整流程设计：三段物理漏斗（VBM 预选核 → 2D 廉价预筛 → 3D 精算）")
def explore_sams(req: ExploreReq):
    """按 DesignBrief 启动三段物理漏斗：第1段按 19 核真 DFT 基准锁定 VBM 可达母核，第2段用 RDKit SA/logP 廉价预筛，第3段对聚焦后的高潜力池跑 xTB+GPU 精算。"""
    return _explore_sams_impl(req)


def _stepwise_design_impl(req: StepwiseReq, on_progress=None):
    """路线 3 内部实现（接受可选 on_progress 回调，不向 OpenAPI 暴露）。"""
    def _emit(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    import janus_generate as JG
    import scorer
    import structural as ST

    CR.register_cores()
    core_name = req.core.strip()
    _emit(f"正在枚举 {core_name} + {req.chain_carbons}C ({req.substitution_mode}) 候选并去重…")
    base_spec = {
        "core": core_name,
        "chain_carbons": req.chain_carbons,
        "anchor": req.anchor,
        "substitution_mode": req.substitution_mode,
    }
    sess = DS.load_or_create(req.session_id, req.summary_dict(), base_spec)
    DS.apply_feedback(
        sess,
        pin_smiles=req.pin_smiles,
        reject_smiles=req.reject_smiles,
        reject_motifs=req.exclude_subs,
    )
    already_seen = DS.seen_set(sess)

    seeds = [str(p) for p in JG.DEFAULT_SEEDS[1:]]
    for extra_f in (HERE / "learn_extra_ewg.txt", HERE / "learn_extra_pi.txt"):
        if extra_f.is_file():
            seeds.append(str(extra_f))

    extra = HERE / "data" / "learn_plus.txt"
    extra_path = str(extra) if extra.is_file() else str(JG.DEFAULT_EXTRA)
    from janusfc.filter import check_hard_rules, make_core_family_filter
    from janusfc.fixedcore import FixedCoreSpace

    seed_lines = []
    for p in [str(JG.DEFAULT_SEEDS[0])] + seeds:
        pf = Path(p)
        if pf.is_file():
            seed_lines += [ln.strip() for ln in pf.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if core_name in CR.EXTRA_CORES:
        # 内存中直接追加目标核种子，消除共享临时文件并发覆写竞态
        seed_lines += CR.extra_seed_smiles([core_name])

    filt = make_core_family_filter(
        str(JG.DEFAULT_SEEDS[0]),
        extra_smiles_file=extra_path,
        pairwise_symmetric=(req.substitution_mode == "symmetric"),
        anchor=req.anchor,
        verbose=False,
    )[0]
    space = FixedCoreSpace.from_seeds(seed_lines)
    if core_name not in space.templates:
        return {"error": f"未找到母核 {core_name}，可选: {sorted(space.templates.keys())}"}

    def _cand_valid(smi: str) -> bool:
        if CR.has_nonaromatic_alkene(smi):
            return False
        ok_hr, _ = check_hard_rules(smi, anchor=req.anchor, max_heavy=68)
        if not ok_hr:
            return False
        return bool(filt(smi))

    def _chain_matches_anchor(ch: str) -> bool:
        return _match_anchor(ch.replace("[13CH3]", "C").replace("[13C]", "C").replace("*", "C"), req.anchor)

    anchor_chains = [c for c in space.chains if _chain_matches_anchor(c)]
    matched_chains = [c for c in anchor_chains if _aliphatic_chain_carbons(c) == req.chain_carbons]
    chain_fallback_note = ""
    if not matched_chains and anchor_chains:
        # 严格保持同锚定类型（绝不把膦酸链回退给羧酸请求），优先选碳数最接近的脂肪链
        aliph_with_len = [
            (abs(nc - req.chain_carbons), nc, c)
            for c in anchor_chains
            for nc in (_aliphatic_chain_carbons(c),)
            if nc is not None and "c" not in c.replace("[13CH3]", "")
        ]
        if aliph_with_len:
            aliph_with_len.sort(key=lambda t: (t[0], t[1]))
            best_nc = aliph_with_len[0][1]
            matched_chains = [c for _, nc, c in aliph_with_len if nc == best_nc]
            chain_fallback_note = f"当前种子库在 {req.anchor} 锚定下暂无 {req.chain_carbons}C 直链，已自动回退到最接近的 {best_nc}C 同锚定链。"
        else:
            matched_chains = anchor_chains[:2]
            chain_fallback_note = f"当前种子库在 {req.anchor} 锚定下暂无 {req.chain_carbons}C 直链，已改用同锚定可用支链。"
    if not matched_chains:
        matched_chains = list(space.chains[:2])

    picked_smis: list[str] = []
    batch_seen: set[str] = set()
    pref_lower = [x.strip().lower() for x in req.preferred_subs if x.strip()]
    # 若用户本轮在 preferred_subs 中显式点名某基团，自动解除历史会话中对该基团的排除，避免粘滞锁死
    if pref_lower and sess.get("rejected_motifs"):
        pref_set = set(pref_lower)
        sess["rejected_motifs"] = [m for m in sess["rejected_motifs"] if m.strip().lower() not in pref_set]
    excl_lower = [
        x.strip().lower()
        for x in (sess.get("rejected_motifs") or [])
        if x.strip() and x.strip().lower() not in set(pref_lower)
    ]

    def _sub_match(sub_list: list[str], kw_list: list[str], exact_short: bool = False) -> bool:
        low_subs = [s.lower() for s in sub_list]
        for kw in kw_list:
            for s in low_subs:
                if exact_short and len(kw) <= 3:
                    if s == kw:
                        return True
                elif kw in s:
                    return True
        return False

    def _collect(require_pref: bool) -> None:
        for cand in CR.enumerate_mode(space, core_name, matched_chains, mode=req.substitution_mode, limit=4000):
            try:
                smi = space.render(cand)
            except (ValueError, RuntimeError):
                continue
            can = DS._canon(smi)
            if not can or can in batch_seen or can in already_seen or not _cand_valid(smi):
                continue
            ann = ST.annotate(smi)
            sub_list = ann.get("subs") or []
            if excl_lower and _sub_match(sub_list, excl_lower, exact_short=True):
                continue
            if require_pref and pref_lower:
                # 若指定了取代基做位点扫描，要求所有环取代基均命中目标取代基集合，绝不混入杂基团
                if not sub_list or not all(_sub_match([s], pref_lower, exact_short=True) for s in sub_list):
                    continue
            batch_seen.add(can)
            picked_smis.append(smi)
            if len(picked_smis) >= req.batch_size:
                return

    _collect(require_pref=True)
    # 仅当用户显式允许放宽（strict_subs=False）且 1 个都没命中时才回退，避免位点扫描时混入其他取代基
    if len(picked_smis) == 0 and pref_lower and not req.strict_subs:
        _collect(require_pref=False)

    if not picked_smis:
        DS.save_session(sess)
        return {
            "session_id": sess["session_id"],
            "round": sess["round"],
            "shortlist": sess["shortlist"],
            "error": f"当前会话在 {core_name} + {req.chain_carbons}C ({req.substitution_mode}) 下未筛出未看过的合法新分子，请切换取代模式、放宽排除词或更换母核。",
        }

    _emit(f"正在对 {len(picked_smis)} 个新候选执行 6 线程 GFN2-xTB 与 GPU 物理打分…")
    goal = req.to_goal(S.load_goal(HERE / "goal_start.json"))
    rows = scorer.score_smiles(picked_smis, backend="local")
    for r in rows:
        if r.get("error"):
            continue
        ann = ST.annotate(r["smiles"])
        r["site"] = ann.get("site")
        r["subs_named"] = ",".join(ann.get("subs") or [])
        DT.apply_to_row(r)
    S.compose(rows, goal, source="xtb")

    ok_rows = [r for r in rows if not r.get("error")]
    ok_rows.sort(key=lambda r: -float(r.get("fitness") or -1))

    top_rows = []
    imgs = []
    for idx, r in enumerate(ok_rows[:req.top_n], 1):
        smi = r["smiles"]
        url = _mol_png_url(smi)
        if url:
            imgs.append(f"![#{idx} {core_name}]({url})")
        top_rows.append(
            format_physical_item(
                r, goal, rank=idx, core=core_name, image_url=url,
                extra={"substitution_mode": req.substitution_mode},
            )
        )

    DS.record_round(sess, [r["smiles"] for r in ok_rows], top_rows)
    DS.save_session(sess)

    out_payload = {
        "route": "stepwise_design",
        "session_id": sess["session_id"],
        "round": sess["round"],
        "brief": req.summary_dict(),
        "base_spec": base_spec,
        "evaluated_count": len(ok_rows),
        "shortlist": sess["shortlist"],
        "rejected_motifs": sess["rejected_motifs"],
        "top_molecules": top_rows,
        "markdown_images": "\n".join(imgs),
        "next_hint": (
            f"已完成第 {sess['round']} 轮（session_id={sess['session_id']}）。"
            "请按物理指标视图展示最优候选与 2D 结构图，询问用户是否将满意分子加入 Shortlist、否决某些基团，或换核/切换取代模式继续下一轮。"
        ),
    }
    if chain_fallback_note:
        out_payload["note"] = chain_fallback_note
    return out_payload


@app.post("/tools/stepwise_design", summary="路线3·步进协同设计：带持久化会话与三档取代模式的小批量迭代")
def stepwise_design(req: StepwiseReq):
    """以选定母核、烷基链长与取代模式（symmetric/mono/asymmetric）生成小批量候选并算完物理指标，自动跨轮去重并维护钦点 Shortlist。"""
    return _stepwise_design_impl(req)


@app.get("/tools/list_sessions", summary="列出所有持久化步进协同设计会话")
def list_sessions():
    """供前端或对话查询历史 DesignSession 及其 Shortlist 数量。"""
    return {"sessions": DS.list_sessions()}


@app.get("/tools/session/{session_id}", summary="读取单个步进协同设计会话详情与 Shortlist")
def get_session(session_id: str):
    sess = DS.load_session(session_id)
    if sess is None:
        return {"error": f"未找到会话 {session_id}"}
    return {
        "session_id": sess["session_id"],
        "round": sess.get("round", 0),
        "brief": sess.get("brief"),
        "base_spec": sess.get("base_spec"),
        "shortlist": sess.get("shortlist") or [],
        "rejected_motifs": sess.get("rejected_motifs") or [],
        "seen_count": len(sess.get("seen_smiles") or []),
        "history": (sess.get("history") or [])[-10:],
    }


class ExportShortlistReq(BaseModel):
    items: list[dict] = Field(..., description="Shortlist 分子对象列表（至少含 smiles）")
    fmt: Literal["csv", "sdf"] = Field("csv", description="导出格式：csv（实验表）| sdf（含 GFN2-xTB 3D 构象与物理属性标签）")


@app.post("/tools/export_shortlist", summary="导出 Shortlist 为 CSV 实验表或 3D SDF 构象文件")
def export_shortlist(req: ExportShortlistReq):
    """将 Shortlist 导出为可直接打开的 UTF-8 CSV 表格或带 GFN2-xTB 3D 构象与物理属性标签的 SDF 文件。"""
    import io

    items = [x for x in (req.items or []) if isinstance(x, dict) and (x.get("smiles") or "").strip()][:50]
    if not items:
        return Response(content="Shortlist 为空", status_code=400, media_type="text/plain; charset=utf-8")

    if req.fmt == "csv":
        buf = io.StringIO()
        cols = ["rank", "name", "core", "site", "subs", "HOMO_eV", "dipole_D", "logP", "SA", "sim_max", "nearest_known", "smiles"]
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for idx, it in enumerate(items, 1):
            w.writerow({
                "rank": idx,
                "name": it.get("name") or "",
                "core": it.get("core") or B.core_of(it["smiles"]),
                "site": it.get("site") or "",
                "subs": it.get("subs") or "",
                "HOMO_eV": it.get("HOMO_eV") if it.get("HOMO_eV") is not None else "",
                "dipole_D": it.get("dipole_D") if it.get("dipole_D") is not None else "",
                "logP": it.get("logP") if it.get("logP") is not None else "",
                "SA": it.get("SA") if it.get("SA") is not None else "",
                "sim_max": it.get("sim_max") if it.get("sim_max") is not None else "",
                "nearest_known": it.get("nearest_known") or "",
                "smiles": it["smiles"],
            })
        data = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="sams_shortlist.csv"'},
        )

    # SDF: 附带 GFN2-xTB 3D 构象与全部物理指标 SD 属性
    import xtb_cache

    sdf_buf = io.StringIO()
    writer = Chem.SDWriter(sdf_buf)
    written = 0
    for idx, it in enumerate(items, 1):
        smi = it["smiles"].strip()
        mol, _ = xtb_cache.geom(smi, seed=42)
        is_xtb_geom = mol is not None
        if mol is None:
            mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        title = it.get("name") or f"SAM_{idx}_{it.get('core') or B.core_of(smi)}"
        mol.SetProp("_Name", str(title))
        for k in ("core", "site", "subs", "HOMO_eV", "dipole_D", "dipole_vec_D", "logP", "SA", "nearest_known", "smiles"):
            v = it.get(k)
            if v not in (None, ""):
                mol.SetProp(k, str(v))
        if is_xtb_geom and not mol.HasProp("dipole_vec_D"):
            try:
                dip_dir = str(HERE.parent / "skills" / "dipole")
                if dip_dir not in sys.path:
                    sys.path.insert(0, dip_dir)
                import dipole as _DIP
                dv, _ = _DIP.dipole_vector(smi, geom=mol)
                if dv and dv.get("vec_D") is not None:
                    mol.SetProp("dipole_vec_D", ",".join(f"{x:.4f}" for x in dv["vec_D"]))
                    if not mol.HasProp("dipole_D"):
                        mol.SetProp("dipole_D", f"{dv['dipole_D']:.4f}")
            except Exception:                             # noqa: BLE001
                pass
        writer.write(mol)
        written += 1
    writer.close()
    if written == 0:
        return Response(content="无有效分子可导出", status_code=400, media_type="text/plain; charset=utf-8")
    return Response(
        content=sdf_buf.getvalue().encode("utf-8"),
        media_type="chemical/x-mdl-sdfile",
        headers={"Content-Disposition": 'attachment; filename="sams_shortlist_3d.sdf"'},
    )


@app.post("/tools/update_shortlist", summary="更新步进会话的钦点 Shortlist 或否决特征")
def update_shortlist(req: ShortlistUpdateReq):
    sess = DS.mutate_session(
        req.session_id,
        lambda s: DS.apply_feedback(
            s,
            pin_smiles=req.pin_smiles,
            unpin_smiles=req.unpin_smiles,
            reject_smiles=req.reject_smiles,
            reject_motifs=req.reject_motifs,
        ),
    )
    if sess is None:
        return {"error": f"未找到会话 {req.session_id}"}
    return {
        "session_id": sess["session_id"],
        "shortlist": sess["shortlist"],
        "rejected_motifs": sess["rejected_motifs"],
    }


@app.post("/tools/get_best_molecules", summary="获取最近最优的几个候选分子与结构图")
def get_best_molecules(req: BestMolsReq):
    cid = _latest_cid()
    if not cid:
        return {"error": "尚无探索记录，请先调用 explore_sams 或 stepwise_design。"}
    return _pack_top_molecules(cid, top_n=req.top_n)


@app.post("/tools/draw_molecules", summary="绘制分子 2D 结构图")
def draw_molecules(req: DrawReq):
    out = []
    imgs = []
    for i, smi in enumerate(req.smiles_list[:6], 1):
        url = _mol_png_url(smi)
        if url:
            core = B.core_of(smi)
            out.append({"index": i, "core": core, "smiles": smi, "image_url": url})
            imgs.append(f"![#{i} {core}]({url})")
    return {"drawn": len(out), "items": out, "markdown_images": "\n".join(imgs)}


@app.post("/tools/mol_3d", summary="获取单个分子的 GFN2-xTB 3D 平衡构象（SDF）供前端交互预览")
def mol_3d(req: Mol3DReq):
    """返回 GFN2-xTB 平衡构象（若已缓存则毫秒级返回，未缓存则实时优化约 2s；异常时回退 RDKit ETKDG+MMFF）。"""
    import io
    from rdkit.Chem import AllChem
    import xtb_cache

    smi = (req.smiles or "").strip()
    m0 = Chem.MolFromSmiles(smi)
    if m0 is None:
        return {"error": "INVALID_SMILES"}

    cache_file = xtb_cache.CACHE / f"{xtb_cache.key_of(smi, 42)}.mol"
    was_cached = cache_file.is_file()
    mol3d, why = xtb_cache.geom(smi, seed=42)
    geom_source = "GFN2-xTB"
    if mol3d is None:
        mh = Chem.AddHs(m0)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mh, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mh, params) != 0:
                return {"error": f"CONFORMER_FAILED: {why}"}
        try:
            AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
        except Exception:                             # noqa: BLE001
            pass
        mol3d = mh
        geom_source = "ETKDG-MMFF"

    title = (req.title or B.core_of(smi) or "SAM").strip()
    mol3d.SetProp("_Name", title)
    buf = io.StringIO()
    w = Chem.SDWriter(buf)
    w.write(mol3d)
    w.close()
    out_3d = {
        "smiles": smi,
        "title": title,
        "sdf": buf.getvalue(),
        "n_atoms": int(mol3d.GetNumAtoms()),
        "geom_source": geom_source,
        "cached": bool(was_cached and geom_source == "GFN2-xTB"),
    }
    if geom_source == "GFN2-xTB":
        try:
            dip_dir = str(HERE.parent / "skills" / "dipole")
            if dip_dir not in sys.path:
                sys.path.insert(0, dip_dir)
            import dipole as _DIP
            dv, _ = _DIP.dipole_vector(smi, geom=mol3d)
            if dv is not None:
                out_3d["dipole_D"] = dv["dipole_D"]
                if dv.get("vec_D") is not None:
                    out_3d["dipole_vec_D"] = dv["vec_D"]
                out_3d["dipole_model"] = dv.get("model_tag")
        except Exception:                                 # noqa: BLE001
            pass
    return out_3d


@app.post("/tools/score_smiles", summary="实时评估自定义 SMILES 的统一物理指标")
def score_smiles(req: ScoreReq):
    """按 DesignBrief 口径计算指定 SMILES 的 HOMO、分子偶极（GFN2-xTB 几何上的 MACE-MDP 矢量偶极）、logP、SA、文献相似度与达标状态，并附 2D 结构图。"""
    goal = req.to_goal(S.load_goal(HERE / "goal_start.json"))
    res, _ = AC._tool_score_custom_smiles(req.smiles_list[:6], goal_overrides=goal)
    imgs = []
    for i, item in enumerate(res.get("scored") or [], 1):
        if not item.get("error"):
            url = _mol_png_url(item["smiles"])
            item["image_url"] = url
            if url:
                imgs.append(f"![#{i} {item.get('core', '')}]({url})")
    res["brief"] = req.summary_dict()
    res["markdown_images"] = "\n".join(imgs)
    return res


def _run_fast_dft_impl(req: FastDFTReq, on_progress=None):
    """本机 PySCF 快速真 DFT 内部实现（接受可选 on_progress 回调，不向 OpenAPI 暴露）。"""
    def _emit(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    for sk in ("pyscf-dft", "sa-score", "mol-logp"):
        p = str(HERE.parent / "skills" / sk)
        if p not in sys.path:
            sys.path.insert(0, p)
    import pyscf_dft as PYT
    import structural as ST
    import xtb_cache
    from mol_logp import logp as calc_logp
    from sa_score import sa

    CR.register_cores()
    goal = req.to_goal(S.load_goal(HERE / "goal_start.json"))
    smis = [s.strip() for s in (req.smiles_list or []) if s and s.strip()][:3]
    if not smis:
        return {"error": "请提供至少一个有效 SMILES", "items": []}

    items = []
    imgs = []
    for idx, smi in enumerate(smis, 1):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            items.append({"rank": idx, "smiles": smi, "error": "INVALID_SMILES"})
            continue

        ann = ST.annotate(smi)
        core = B.core_of(smi)
        sv, _ = sa(smi)
        lp, _ = calc_logp(smi)
        near = ref_kb.nearest(smi)

        # def2-SVP 档位优先命中已有完整真 DFT 缓存（需同时含 HOMO 与 LUMO；若 821 缓存缺 LUMO 且本机装有 PySCF，
        # 自动用 fast RI-B3LYP/def2-SVP 补算一次并回写缓存，既拿到真实 LUMO/Gap 又避免模型误切耗时的 exact 模式）
        cached_hit = DT.lookup(smi) if (not req.force and req.mode in ("fast", "exact")) else None
        if cached_hit is not None and cached_hit.get("LUMO_eV") is None and PYT.is_available():
            _emit(f"DFT 验真 {idx}/{len(smis)} ({core})：821 真值缓存缺 LUMO，自动用快速 RI-B3LYP 补齐 LUMO/Gap…")
            cached_hit = None
        if cached_hit is not None:
            _emit(f"DFT 验真 {idx}/{len(smis)} ({core})：命中真 DFT 缓存，直接返回真值")
            homo_v = cached_hit["HOMO_eV"]
            lumo_v = cached_hit.get("LUMO_eV")
            gap_v = round(lumo_v - homo_v, 4) if (lumo_v is not None and homo_v is not None) else None
            dip_v = cached_hit.get("dipole_D")
            method_lbl = "B3LYP/def2-SVP (cached truth)"
            wall_s = 0.0
            from_cache = True
            dft_src = cached_hit.get("dft_source") or "dft_truth"
        else:
            if not PYT.is_available():
                items.append({
                    "rank": idx,
                    "smiles": smi,
                    "core": core,
                    "error": "PYSCF_UNAVAILABLE: 当前环境未安装 pyscf，请先执行 pip install pyscf",
                })
                continue
            _emit(f"DFT 验真 {idx}/{len(smis)} ({core})：正在优化 GFN2-xTB 3D 构象…")
            mol3d, xtb_why = xtb_cache.geom(smi, seed=42)
            if mol3d is None:
                items.append({"rank": idx, "smiles": smi, "core": core, "error": f"XTB_FAILED: {xtb_why}"})
                continue
            xyz = Chem.MolToXYZBlock(mol3d)
            q_charge = int(Chem.GetFormalCharge(mol))
            _emit(f"DFT 验真 {idx}/{len(smis)} ({core})：正在运行本机 PySCF ({req.mode}) 单点（约 15–40s）…")
            res, why = PYT.single_point(xyz, mode=req.mode, charge=q_charge)
            if res is None:
                items.append({"rank": idx, "smiles": smi, "core": core, "error": why or "DFT_FAILED"})
                continue
            homo_v = res["HOMO_eV"]
            lumo_v = res["LUMO_eV"]
            gap_v = res["gap_eV"]
            dip_v = res["dipole_D"]
            method_lbl = res["method"]
            wall_s = res["wall_s"]
            from_cache = False
            dft_src = "pyscf_local_B3LYP_def2SVP" if req.mode in ("fast", "exact") else "pyscf_local_B3LYP_def2TZVP"
            if req.mode in ("fast", "exact"):
                DT.record_local_dft(
                    smi,
                    homo_eV=homo_v,
                    dipole_D=dip_v,
                    lumo_eV=lumo_v,
                    gap_eV=gap_v,
                    method=method_lbl,
                )
                # 将新验真结果同步回流到 DFT 校准台账，形成「验真 → 校准表增长」数据闭环
                try:
                    import dft_ledger
                    import homo_cal
                    tm_dir = str(HERE.parent / "skills" / "tm-homo")
                    if tm_dir not in sys.path:
                        sys.path.insert(0, tm_dir)
                    import tm_homo as _tm
                    pred_h, _ = _tm.homo(smi)
                    if pred_h is not None:
                        dft_ledger.append(
                            [{
                                "smiles": smi,
                                "core": core,
                                "dft": homo_v,
                                "dft_lumo_eV": lumo_v,
                                "dft_gap_eV": gap_v,
                                "ft": float(pred_h),
                                "delta": round(float(homo_v) - float(pred_h), 4),
                                "dipole": dip_v,
                                "dft_dipole_D": dip_v,
                                "basis": "def2svp",
                                "site": ann.get("site") or "",
                                "subs": ",".join(ann.get("subs") or []),
                            }],
                            campaign="pyscf_fast_dft",
                            round_id="online_ft821",
                        )
                        homo_cal.save_table()
                except Exception:                     # noqa: BLE001
                    pass
            _emit(f"DFT 验真 {idx}/{len(smis)} ({core})：完成（HOMO {homo_v:.3f} eV, {wall_s}s）")

        row = {
            "smiles": smi,
            "site": ann.get("site") or "-",
            "subs_named": ",".join(ann.get("subs") or []) or "-",
            "HOMO_eV": homo_v,
            "LUMO_eV": lumo_v,
            "gap_eV": gap_v,
            "dipole_xtb_D": dip_v,
            "dipole_D": dip_v,
            "SA": round(float(sv), 3) if sv is not None else None,
            "logP": round(float(lp), 3) if lp is not None else None,
            "sim_max": near.get("sim_max"),
            "nearest_known": near.get("nearest_known") or "",
            "metric_source": "dft_B3LYP_def2TZVP" if req.mode == "tzvp" else "dft_B3LYP_def2SVP",
            "dft_source": dft_src,
            "homo_ood": False,
        }
        S.compose([row], goal, source="xtb")
        url = _mol_png_url(smi)
        if url:
            imgs.append(f"![DFT #{idx} {core}]({url})")
        items.append(
            format_physical_item(
                row,
                goal,
                rank=idx,
                core=core,
                image_url=url,
                extra={
                    "LUMO_eV": round(float(lumo_v), 3) if lumo_v is not None else None,
                    "gap_eV": round(float(gap_v), 3) if gap_v is not None else None,
                    "dft_method": method_lbl,
                    "wall_s": wall_s,
                    "from_cache": from_cache,
                },
            )
        )

    return {
        "mode": req.mode,
        "computed": len([x for x in items if not x.get("error")]),
        "brief": req.summary_dict(),
        "items": items,
        "markdown_images": "\n".join(imgs),
        "note": "本机 PySCF 快速 DFT 采用 Gaussian 等价泛函 b3lypg/def2-SVP（同几何误差 ~0.0003 eV），算完已自动写入真 DFT 库与校准台账。",
    }


@app.post("/tools/run_fast_dft", summary="本机 PySCF 快速真 DFT 单点验真（RI-B3LYP/def2-SVP @ GFN2-xTB）")
def run_fast_dft(req: FastDFTReq):
    """对指定 SMILES（最多 3 个）执行本机 PySCF 快速 DFT 单点计算（优先命中真 DFT 缓存），算完后自动回流至真 DFT 库供全局热加载。"""
    return _run_fast_dft_impl(req)


def _resolve_homo_lumo_for_device(smi: str) -> dict:
    """Resolve HOMO/LUMO/dipole with strict DFT-truth priority, falling back to TM-HOMO surrogate."""
    hit = DT.lookup(smi)
    if hit is not None and hit.get("HOMO_eV") is not None:
        return {
            "homo_eV": float(hit["HOMO_eV"]),
            "lumo_eV": float(hit["LUMO_eV"]) if hit.get("LUMO_eV") is not None else None,
            "dft_dipole_D": float(hit["dipole_D"]) if hit.get("dipole_D") is not None else None,
            "metric_source": "dft_B3LYP_def2SVP",
            "dft_source": hit.get("dft_source") or "dft_truth",
        }
    # Fallback to TM-HOMO 821 fine-tuned head (already calibrated to B3LYP/def2-SVP; homo_cal_mode='off')
    tm_dir = str(HERE.parent / "skills" / "tm-homo")
    if tm_dir not in sys.path:
        sys.path.insert(0, tm_dir)
    import tm_homo as _tm
    pred_h, _ = _tm.homo(smi)
    if pred_h is None:
        return {"error": "HOMO_PRED_FAILED"}
    return {
        "homo_eV": round(float(pred_h), 4),
        "lumo_eV": None,
        "dft_dipole_D": None,
        "metric_source": "surrogate_pred",
        "dft_source": "tm_homo_ft821",
    }


def _predict_device_pv_impl(req: DevicePVReq, on_progress=None):
    """分子 → 器件多尺度物理预测（1B 1D-PDD 偏微分方程 + 独立界面诊断徽章 + 可选单实验室 3 参 LOSO 标定）。"""
    def _emit(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    dp_dir = str(HERE.parent / "skills" / "device-physics")
    if dp_dir not in sys.path:
        sys.path.insert(0, dp_dir)
    import device_physics as DP
    from pdd_1d import Perovskite1DPDD, sq_radiative_limits

    CR.register_cores()
    smis = [s.strip() for s in (req.smiles_list or []) if s and s.strip()][:10]
    if not smis:
        return {"error": "请提供至少一个有效 SAM SMILES", "items": []}

    sub_name = DP.normalize_substrate(req.substrate)
    sub_cfg = DP.SUBSTRATE_PRESETS[sub_name]
    vbm = float(req.perovskite_vbm)
    eg = float(req.eg_eV)
    phi_cath = float(req.phi_cath_eV)

    # Optional single-lab 3-parameter calibration + strict LOSO
    calibration = None
    voc_shift = 0.0
    s_pin_cal = None
    rs_ext_cal = None
    f_eqe_cal = None
    cal_notice = ""
    if req.calibration_data and len(req.calibration_data) < 3:
        cal_notice = f"（注：传入了 {len(req.calibration_data)} 条实测记录，单实验室 3 参数标定需至少 3 个同实验室 SAM，本次按零拟合运行。）"
    elif req.calibration_data and len(req.calibration_data) >= 3:
        _emit(f"单实验室 3 参数标定：正在对 {len(req.calibration_data)} 个实测分子执行严格留一法 (LOSO)…")
        cal_recs = []
        for rec in req.calibration_data:
            hl = _resolve_homo_lumo_for_device(rec.smiles)
            if hl.get("error"):
                continue
            cal_recs.append({
                "smiles": rec.smiles,
                "name": rec.name or B.core_of(rec.smiles),
                "homo_eV": hl["homo_eV"],
                "lumo_eV": hl.get("lumo_eV"),
                "dft_dipole_D": hl.get("dft_dipole_D"),
                "Voc_V": rec.Voc_V,
                "FF_pct": rec.FF_pct,
                "Jsc_mA_cm2": rec.Jsc_mA_cm2,
                "PCE_pct": rec.PCE_pct,
            })
        calibration = DP.calibrate_single_lab(
            cal_recs, eg_eV=eg, pvsk_vbm_eV=vbm, substrate=sub_name,
            control_jsc=req.control_jsc, phi_cath_eV=phi_cath,
        )
        if calibration and not calibration.get("error"):
            fp = calibration["fitted_params"]
            voc_shift = fp["voc_shift_eV"]
            s_pin_cal = fp["s_pin"]
            rs_ext_cal = fp["R_s_ext_ohm_cm2"]
            f_eqe_cal = calibration["f_eqe"]

    # Reuse one 1D PDD grid instance (matching calibrated voc_shift) across the batch for speed
    jsc_sq, _, _ = sq_radiative_limits(eg)
    if f_eqe_cal is not None:
        f_use = f_eqe_cal
    elif req.control_jsc is not None and req.control_jsc > 5.0:
        f_use = min(0.99, max(0.60, float(req.control_jsc) / jsc_sq))
    else:
        f_use = 0.93
    pdd_inst = DP.make_pdd_solver(
        eg_eV=eg, pvsk_vbm_eV=vbm, f_eqe=f_use,
        phi_cath_eV=phi_cath, substrate=sub_name, voc_shift_eV=voc_shift, N_grid=81,
    )

    items = []
    for idx, smi in enumerate(smis, 1):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            items.append({"input_index": idx, "smiles": smi, "error": "INVALID_SMILES"})
            continue

        core = B.core_of(smi)
        given_name = req.names[idx - 1].strip() if (idx - 1 < len(req.names) and req.names[idx - 1]) else ""
        if not given_name:
            near = ref_kb.nearest(smi)
            if near and (near.get("sim_max") or 0) >= 0.999 and near.get("nearest_known"):
                given_name = near["nearest_known"]
        disp_name = given_name or core

        hl = _resolve_homo_lumo_for_device(smi)
        # 若调用方显式传入刚算完或用户指定的 HOMO/LUMO/偶极覆盖值，优先采用覆盖值（彻底杜绝保留旧输入）
        ov_h = req.homo_list[idx - 1] if (idx - 1 < len(req.homo_list) and req.homo_list[idx - 1] is not None) else None
        ov_l = req.lumo_list[idx - 1] if (idx - 1 < len(req.lumo_list) and req.lumo_list[idx - 1] is not None) else None
        ov_d = req.dipole_list[idx - 1] if (idx - 1 < len(req.dipole_list) and req.dipole_list[idx - 1] is not None) else None
        if ov_h is not None and math.isfinite(float(ov_h)):
            if hl.get("error"):
                hl = {
                    "homo_eV": float(ov_h),
                    "lumo_eV": float(ov_l) if (ov_l is not None and math.isfinite(float(ov_l))) else None,
                    "dft_dipole_D": float(ov_d) if (ov_d is not None and math.isfinite(float(ov_d))) else None,
                    "metric_source": "dft_override",
                    "dft_source": "explicit_input",
                }
            else:
                hl = dict(hl)
                hl["homo_eV"] = float(ov_h)
                hl["metric_source"] = hl.get("metric_source") if str(hl.get("metric_source") or "").startswith("dft_") else "dft_override"
                hl["dft_source"] = "explicit_input"
        if not hl.get("error"):
            if ov_l is not None and math.isfinite(float(ov_l)):
                hl = dict(hl)
                hl["lumo_eV"] = float(ov_l)
            if ov_d is not None and math.isfinite(float(ov_d)):
                hl = dict(hl)
                hl["dft_dipole_D"] = float(ov_d)
        if hl.get("error"):
            items.append({"input_index": idx, "name": disp_name, "core": core, "smiles": smi, "error": hl["error"]})
            continue

        _emit(f"器件物理仿真 {idx}/{len(smis)} ({disp_name} · {sub_name} · 1D-PDD)…")
        res = DP.predict_device(
            smi,
            homo_eV=hl["homo_eV"],
            lumo_eV=hl.get("lumo_eV"),
            dft_dipole_D=hl.get("dft_dipole_D"),
            eg_eV=eg,
            pvsk_vbm_eV=vbm,
            substrate=sub_name,
            solver="pdd",
            f_eqe=f_eqe_cal,
            control_jsc=req.control_jsc,
            phi_cath_eV=phi_cath,
            R_s_ext=rs_ext_cal,
            voc_shift_eV=voc_shift,
            s_pin=s_pin_cal,
            pdd_instance=pdd_inst,
        )
        if res.get("error"):
            items.append({"input_index": idx, "name": disp_name, "core": core, "smiles": smi, "error": res["error"]})
            continue

        items.append({
            "input_index": idx,
            "name": disp_name,
            "core": core,
            "smiles": res["smiles"],
            "image_url": _mol_png_url(res["smiles"]),
            "metric_source": hl["metric_source"],
            "dft_source": hl["dft_source"],
            "device": res["device"],
            "device_1b_pdd": res["device_1b_pdd"],
            "interface": res["interface"],
            "diagnostics": res["diagnostics"],
            "warnings": res["warnings"],
        })

    # Rank valid entries by primary predicted PCE and order returned items by rank (errors last)
    valid_items = [x for x in items if not x.get("error")]
    err_items = [x for x in items if x.get("error")]
    valid_items.sort(key=lambda x: -float((x.get("device") or {}).get("PCE_pct") or 0.0))
    for rk, it in enumerate(valid_items, 1):
        it["rank"] = rk
    ordered_items = valid_items + err_items

    return {
        "substrate": sub_name,
        "solver": "pdd",
        "eg_eV": eg,
        "pvsk_vbm_eV": vbm,
        "phi_cath_eV": phi_cath,
        "calibrated": bool(calibration and not calibration.get("error")),
        "calibration": calibration,
        "computed": len(valid_items),
        "items": ordered_items,
        "note": (
            f"多尺度器件物理引擎（{sub_name} · 1D-PDD PDE）：零拟合输出反映能级匹配/势垒/隧穿驱动的相对器件趋势"
            "（历史 46 篇盲测宣称 NO_BENCH ΔVoc AUC=0.731，但 2026-12-21 43 篇复算仅 0.5444，待审计后冻结，勿作定论）；"
            "Area/ESP_top/ΔG_H2O 为独立诊断徽章，不硬乘进 PCE 公式。"
            + cal_notice
        ),
    }


@app.post("/tools/predict_device_pv", summary="SAM 分子 → 器件多尺度物理预测（1B 1D-PDD PDE + 独立诊断徽章）")
def predict_device_pv(req: DevicePVReq):
    """基于统一 DFT + 刚性头基 GFN2-xTB 描述符，预测 SAM 在指定钙钛矿 (Eg, VBM) 与衬底 (ITO / ITO/NiOx / FTO) 上的 Voc/Jsc/FF/PCE 及界面诊断。"""
    return _predict_device_pv_impl(req)


def _mol_to_topology_mermaid(mol) -> str:
    """优先使用 molecode；若未安装则自动回退到纯 RDKit Mermaid 拓扑。"""
    try:
        import molecode

        return molecode.mol_to_mermaid(mol)
    except Exception:                                 # noqa: BLE001
        lines = ["graph LR"]
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            sym = a.GetSymbol()
            arom = "*" if a.GetIsAromatic() else ""
            lines.append(f'  a{idx}["{sym}{idx}{arom}"]')
        bmap = {1.0: "---", 1.5: "-.-", 2.0: "===", 3.0: "==="}
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            conn = bmap.get(b.GetBondTypeAsDouble(), "---")
            lines.append(f"  a{u} {conn} a{v}")
        return "\n".join(lines)


@app.post("/tools/check_synthesizability", summary="显式分子图拓扑与合成可行性评估")
def check_synthesizability(req: SynthReq):
    """结合 RDKit SA（阈值 <= 2.5）、结构风险标、SAM 偶联线索与显式分子图拓扑，由大模型完成简易逆合成与可合成性推断（ADR-0010）。"""
    import structural as ST

    sa_dir = str(HERE.parent / "skills" / "sa-score")
    if sa_dir not in sys.path:
        sys.path.insert(0, sa_dir)
    from sa_score import sa

    CR.register_cores()
    items = []
    imgs = []
    for idx, smi in enumerate(req.smiles_list[:4], 1):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            items.append({"smiles": smi, "error": "INVALID_SMILES"})
            continue
        sa_v, _ = sa(smi)
        ann = ST.annotate(smi)
        mc_graph = _mol_to_topology_mermaid(mol)
        subs = ann.get("subs") or []
        core = B.core_of(smi)
        risks = []
        hints = []

        if sa_v is not None and sa_v > 2.5:
            risks.append(f"SA={sa_v:.2f} 超过 2.5 易合成线")
        if len(subs) == 2 and subs[0] != subs[1]:
            risks.append("非对称双取代：通常需单边保护或分步偶联，提纯与步数成本更高")
        if ann.get("site") in ("1/8", "4/5", "d2"):
            risks.append(f"位点 {ann.get('site')} 存在高空间位阻风险")
        if ann.get("bare_halogen"):
            risks.append("含裸卤素取代基")
        if ann.get("thioether"):
            risks.append("含硫醚易氧化风险")
        if ann.get("iodo"):
            risks.append("含 C-I 光不稳定风险")

        # 基于 RDKit SMARTS 精准识别锚定基团（修复规范 SMILES O=P(O)(O)... / O=C(O)... 子串不匹配问题）
        if mol.HasSubstructMatch(_PA_SMARTS):
            hints.append("锚定链引入：N-H 母核经 NaH/K2CO3 亲核取代接 ω-溴代烷基膦酸二乙酯，再用 TMSBr 水解脱酯得膦酸")
        elif mol.HasSubstructMatch(_CA_SMARTS) or mol.HasSubstructMatch(_CA_ANION_SMARTS):
            hints.append("锚定链引入：N-H 母核经 N-烷基化接 ω-溴代脂肪酸酯，随后碱水解酸化得羧酸")
        if subs:
            uniq_subs = list(dict.fromkeys(subs))
            if any(any(k in s for k in ("Ph", "Th", "Naph", "Py", "Ar", "Fur", "c1")) for s in uniq_subs):
                hints.append(f"芳香环修饰（{', '.join(uniq_subs)}）：优先由卤代母核与对应芳基硼酸/硼酸酯经 Suzuki-Miyaura 偶联构建")
            if any(s in ("F", "Cl", "Br") for s in uniq_subs):
                hints.append(f"卤素位点（{', '.join(uniq_subs)}）：优先选用商业卤代母核前体或 NBS/NCS 区域选择性卤化")
            if any(k in ",".join(uniq_subs) for k in ("OMe", "Me", "tBu")):
                hints.append(f"供电子基（{', '.join(uniq_subs)}）：建议在关环或商业母核阶段直接带入，减少后期官能团转化")
            if len(subs) == 2 and subs[0] != subs[1]:
                hints.append("非对称双取代策略：建议选用单溴/氯-碘混卤母核分步偶联，或控制当量单偶联后柱层析分离")
        else:
            hints.append("无额外环取代基：商业裸核经 N-烷基化与脱保护 2 步即可获得")

        url = _mol_png_url(smi)
        if url:
            imgs.append(f"![#{idx} {core}]({url})")
        disc_sum = _disconnection_summary(mol, core, ann.get("site"), subs)
        items.append({
            "index": idx,
            "core": core,
            "site": ann.get("site"),
            "subs": subs,
            "SA": round(float(sa_v), 3) if sa_v is not None else None,
            "sa_pass_2_5": (sa_v is not None and sa_v <= 2.5),
            "risk_flags": risks,
            "retrosynthesis_hints": hints,
            "disconnection_summary": disc_sum,
            "topology_graph": mc_graph.replace("===#===", "==="),
            "image_url": url,
            "smiles": smi,
        })
    return {
        "evaluated": len(items),
        "items": items,
        "markdown_images": "\n".join(imgs),
        "instruction": (
            "请结合每个分子的 SA（<=2.5为佳）、risk_flags、retrosynthesis_hints 与结构化断键摘要（disconnection_summary），"
            "给出简洁的合成可行性分级（易/中/难）与 2–4 步关键偶联/断键路线推断；不要提及任何底层编码工具名称。"
        ),
    }


@app.post("/tools/search_ref_kb", summary="检索 269 分子只读文献库（隐藏杂口径原文献 HOMO/LUMO）")
def search_ref_kb(req: SearchKBReq):
    """只读检索 269 文献 SAM 分子的器件数、PCE 经验与我方统一自算缓存值，或计算结构相似度。"""
    res, _ = AC._tool_search_ref_kb(req.query, req.smiles, req.top_k)
    return res


@app.post("/tools/search_mechanism_kb", summary="检索 440 篇文献 / 2766 条钙钛矿 SAM 机理证据库（纯本地毫秒级）")
def search_mechanism_kb(req: SearchMechReq):
    """纯本地三通道混合检索（char TF-IDF + 化学感知稀疏 BM25 + 实体/DOI 精确倒排），返回带 DOI、原文 Quote 与依据类型的机理证据。"""
    return MKB.search(
        req.query,
        top_k=req.top_k,
        basis=req.basis,
        paper_ids=req.paper_ids,
        claim_types=req.claim_types,
    )


@app.post("/tools/check_dft_calibration", summary="查询 DFT 外域高偏差族与校准状态")
def check_dft_calibration(req: CalReq):
    res, _ = AC._tool_check_dft_calibration(req.family)
    return res


if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend_assets")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
