# device-physics

跨平台、纯 Python（NumPy + SciPy + RDKit + 可选本地 xTB）的 **SAM 分子 → 钙钛矿器件多尺度物理引擎**，打通分子 DFT / 头基偶极与器件 `Voc / Jsc / FF / PCE` 及界面诊断指标。

## 核心架构（零外部商业 PDE 依赖）

1. **刚性头基多锚定切割 + v3.9 多构象 3D 头基与 `MACE-MDP s2` 矢量偶极（`headgroup_xtb.py`）**：
   - 切掉全部膦酸/羧酸锚定尾链，去除旧版 `<=50` 原子单构象截断（动态 `min(6, 2*n_rot+2)` 构象），主母核质心轴 `n_hat`（不受外围扭转环偏斜），记录 `area_core_A2`、`d_bridge_3d_A` 与顶半部分偶极 `mu_top_par_xtb_D`。
   - 默认采用 **`MACE-MDP s2` 矢量头偶极**（生产默认于 ADR-0011 锁定；对 PySCF 真值 MAE = 0.054 D；保留 `SAMS_HEADGROUP_DIPOLE=xtb` 一键回退至 v3.7 体制）；缓存 `campaign/data/device_headgroup_cache.json`（当前 250 分子，含 `mu_head_par_mdp_v39_D`；旧 v3.7 备份为 `.xtb_bak.json`）。
   - **当前代码实际生效的标定/修正参数**（`device_physics.py`）：`use_dehard = (SAMS_HEADGROUP_DIPOLE != "xtb")`（默认 True）、`gamma_top = 0.35`（顶半偶极 `dPhi_top`）、Born 极化 `born_f` 修正、`dPhi_mol = -37.67303 * mu_perp_D / (A_eff * eps_eff)`；衬底 `s_pin`：ITO `0.25`、ITO/NiOx `0.04`、FTO `0.25`。代码中**不存在 `gamma_dip=0.42`** 参数（旧日志记录已废弃，以代码为准）。
2. **器件物理核心（`device_physics.py` + `pdd_1d.py`，v3.9 去硬编码 1B 1D-PDD）**：
   - **1B 1D-PDD（`~0.5 s/分子`）**：纯 Python 1D 稳态 Scharfetter–Gummel 泊松-漂移-扩散求解器；含**自洽 Sandberg 1 nm 介电分压 Robin 边界**（暗态 `n(0)·p(0)/nᵢ² = 1.000000`）、**VBM 协变功函数钳位**（`[|VBM|-0.80, |VBM|-0.12]`，消除 `-5.45 eV` 100% 撞顶死区）、嵌插占位 `A_eff`、拓扑倾角、Born 极化与顶半偶极 `dPhi_top`（彻底取消旧 `0.50 eV` 魔法偏置）。
   - （内部 `_solve_1a` 仅保留作为 3 参数优化器加速初值搜索，最终前向预测与留一法 LOSO 输出统一走 1B 1D-PDD。）
3. **衬底物理预设（`substrate`）**：
   - `ITO`（默认裸导电玻璃）：`Φ_sub = 4.30 eV`、`s_pin = 0.25`、`R_s,ext = 2.0 Ω·cm²`。
   - `ITO/NiOx`（连续 p 型 NiOx 缓冲层）：`Φ_sub = 4.85 eV`、`s_pin = 0.04`（NiOx 电子阻挡层将浅 HOMO 的 `Voc` 损失压缩 ~6×）、`pinhole_scale = 0.30`、`R_s,ext = 1.0 Ω·cm²`。
   - `FTO`：`Φ_sub = 4.40 eV`、`s_pin = 0.25`、`R_s,ext = 2.5 Ω·cm²`。
4. **独立界面诊断徽章（不硬乘进 PCE 公式）**：
   - `Area_mol`（扭转大位阻 / 抗团聚，在 `ITO/NiOx` 上对隔离 `Ni≥3+` 缺陷极其关键）
   - `ESP_min_top`（顶面路易斯碱配位 `Pb²⁺` 钝化强度）
   - `ΔG_H2O/HA` & `ΔG_DMSO/HA`（前驱液铺展与润湿性）
5. **单实验室 3 参数标定 + 严格留一法（`calibrate_single_lab`）**：
   - 仅拟合 3 个全局工艺常数（`voc_shift_eV`、`s_pin`、`R_s_ext`），拒绝过拟合，直接输出留一法（LOSO）外推误差 `Voc RMSE (mV) / FF RMSE (%) / PCE RMSE (%)`。

## 验证边界（科研诚实口径）

- **46 篇盲测集（纯钙钛矿、去商业对照 `NO_BENCH`）**：历史文档报零拟合 `ΔVoc AUC = 0.731 (ρ = +0.42)`、`ΔFF AUC = 0.571`（对照黑盒 `NO_BENCH AUC = 0.477`）。**审计核查中**：2026-12-21 43 篇复算仅得 `ΔVoc AUC = 0.5444 (ρ = −0.095)`（见内部复算审计报告 `PDD_INPUT_AUDIT_AND_PIPELINE_REVIEW.md`、`recal_summary.json`）；在审计冻结前不得将 `0.731` 作为已核实结论引用。
- **同实验室 `ITO/NiOx` 7-SAM 实测验证**：零拟合 `1B-PDD NiOx` 达到 `Voc RMSE = 13.8 mV`、`FF RMSE = 1.08%`、`PCE RMSE = 0.76%`；5 个平面母核 SAM 排序 `Voc ρ = +0.80`、`FF ρ = +0.70`、`PCE ρ = +0.60`，精准识别 `Br-4PACz` 势垒致 `FF` 跌落。
- **已知盲区**：纯能级/PDD 链条不直接对 `3,6-二芳基` 扭转大位阻防团聚与顶面 `-OMe` 化学钝化打附加分（实测在 `NiOx` 上可额外高出 `+10–15 mV`），因此必须结合三个独立诊断徽章联合判读。

## 快速自检

```bash
python skills/device-physics/device_physics.py
```
