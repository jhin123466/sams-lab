"""design_brief.py — 三条设计路线共享的唯一需求契约（ADR-0001/0002/0003/0004/0008）。

统一把用户第 0 步对齐的物理需求转为：
  1. `score.py` 可直接消费的 `goal` 字典；
  2. 面向前端「物理指标视图」的简洁展示结构（隐藏黑盒 fitness 小数与内部调度字段）。
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

import score as S


class DesignBrief(BaseModel):
    """钙钛矿 SAM 设计任务书（快速/完整/步进三条路线唯一共享契约）。"""

    perovskite_vbm: float = Field(
        -5.65,
        ge=-6.8,
        le=-4.5,
        description="钙钛矿价带顶 VBM (eV)，唯一能级入口；系统自动按 [VBM+0.01, VBM+0.10] eV 紧窗优先对齐（HOMO 先中再谈其他）",
    )
    dipole_min: float = Field(2.0, ge=0.0, le=8.0, description="目标分子偶极矩下限 (D)，GFN2-xTB 几何上的 MACE-MDP 矢量偶极模长口径（ADR-0011）")
    dipole_max: float = Field(4.0, ge=0.0, le=10.0, description="目标分子偶极矩上限 (D)")
    logp_min: float = Field(2.0, ge=-2.0, le=8.0, description="目标浸润性 logP 下限（默认 2.0，防过亲水洗脱）")
    logp_max: float = Field(4.5, ge=-1.0, le=10.0, description="目标浸润性 logP 上限（默认 4.5，防过疏水不铺展）")
    anchor: Literal["phosphonic", "carboxylic", "any"] = Field(
        "phosphonic",
        description="锚定基团硬约束：phosphonic（膦酸）| carboxylic（羧酸）| any（不限二者）",
    )
    sa_max: float = Field(2.5, ge=1.5, le=5.0, description="快速合成难度门槛 SA 上限，默认 2.5")

    def to_goal(self, base_goal: Optional[dict] = None) -> dict:
        goal = dict(base_goal or S.DEFAULTS)
        lo_d, hi_d = sorted((float(self.dipole_min), float(self.dipole_max)))
        lo_lp, hi_lp = sorted((float(self.logp_min), float(self.logp_max)))
        goal["perovskite_vbm"] = round(float(self.perovskite_vbm), 4)
        goal.pop("target_homo", None)
        goal["dipole_source"] = "xtb"
        goal["dipole_window"] = [round(lo_d, 3), round(hi_d, 3)]
        goal["logp_window"] = [round(lo_lp, 3), round(hi_lp, 3)]
        goal["sa_easy"] = round(float(self.sa_max), 3)
        return goal

    def summary_dict(self) -> dict:
        lo_d, hi_d = sorted((float(self.dipole_min), float(self.dipole_max)))
        lo_lp, hi_lp = sorted((float(self.logp_min), float(self.logp_max)))
        return {
            "perovskite_vbm_eV": round(float(self.perovskite_vbm), 3),
            "ideal_homo_window_eV": [round(self.perovskite_vbm + 0.01, 3), round(self.perovskite_vbm + 0.10, 3)],
            "dipole_window_D": [round(lo_d, 2), round(hi_d, 2)],
            "logp_window": [round(lo_lp, 2), round(hi_lp, 2)],
            "anchor": self.anchor,
            "sa_max": round(float(self.sa_max), 2),
        }


def _safe_round(val, ndigits: int) -> Optional[float]:
    import math

    if val in (None, ""):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return round(fv, ndigits) if math.isfinite(fv) else None


def format_physical_item(row: dict, goal: dict, *, rank: int, core: str,
                         image_url: Optional[str] = None,
                         extra: Optional[dict] = None) -> dict:
    """将内部打分行转为面向前端的「物理指标视图」（ADR-0008：隐藏 fitness / weakest / cid）。"""
    status = row.get("metric_status") or S.evaluate_status(row, goal)
    dip = row.get("dipole_D")
    if dip in (None, ""):
        dip = row.get("dipole_xtb_D")
    dip_val = _safe_round(dip, 2)
    homo_val = _safe_round(row.get("HOMO_eV"), 3)
    lumo_raw = row.get("LUMO_eV") if row.get("LUMO_eV") not in (None, "") else row.get("dft_lumo_eV")
    lumo_val = _safe_round(lumo_raw, 3)
    gap_raw = row.get("gap_eV") if row.get("gap_eV") not in (None, "") else row.get("dft_gap_eV")
    gap_val = _safe_round(gap_raw, 3)
    if gap_val is None and lumo_val is not None and homo_val is not None:
        gap_val = round(lumo_val - homo_val, 3)
    sa_val = _safe_round(row.get("SA"), 2)
    lp_val = _safe_round(row.get("logP"), 2)
    sim_val = _safe_round(row.get("sim_max"), 3)

    item = {
        "rank": rank,
        "core": core,
        "site": row.get("site") or "-",
        "subs": row.get("subs_named") or row.get("subs") or "-",
        "HOMO_eV": homo_val,
        "dipole_D": dip_val,
        "logP": lp_val,
        "SA": sa_val,
        "sim_max": sim_val,
        "nearest_known": row.get("nearest_known") or "",
        "homo_ood": bool(row.get("homo_ood")),
        "metric_source": row.get("metric_source") or "surrogate_pred",
        "dft_source": row.get("dft_source") or "",
        "status": status,
        "smiles": row.get("smiles") or "",
        "image_url": image_url,
    }
    if lumo_val is not None:
        item["LUMO_eV"] = lumo_val
        if gap_val is not None:
            item["gap_eV"] = gap_val
    if extra:
        item.update(extra)
    return item
