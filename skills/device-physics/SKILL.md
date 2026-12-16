# device-physics

跨平台、纯 Python（NumPy + SciPy + RDKit + 可选本地 xTB）的 **SAM 分子 → 钙钛矿器件多尺度物理引擎**，打通分子 DFT / 头基偶极与器件 `Voc / Jsc / FF / PCE` 及界面诊断指标。

## 核心架构（零外部商业 PDE 依赖）

1. **刚性头基多锚定切割 + GFN2-xTB（`headgroup_xtb.py`）**：
   - 切掉全部膦酸/羧酸锚定尾链（修复气相烷基链折叠 ADR-0009 与双锚定二聚体挂链 bug），计算沿分子法向投影偶极 `μ_head,∥`、空间投影面积 `Area_mol`、真实物理桥长 `d_bridge`（自动区分苯环共轭桥 `PhpPACz ~5.8 Å` 与直连 `C0 ~1.85 Å`）、ALPB 润湿能 `ΔG_H2O/HA` / `ΔG_DMSO/HA` 以及无碰撞顶面静电势极小值 `ESP_min_top`。
   - 内置 236 个已算 SAM 磁盘缓存（`campaign/data/device_headgroup_cache.json`，命中 `~1 ms`）；新分子自动调用本机 `xtb`（`~0.7 s`）并回写缓存；无 `xtb` 环境自动降级 RDKit MMFF/Gasteiger 并显式打标。
2. **器件物理核心（`device_physics.py` + `pdd_1d.py`，统一采用 1B 1D-PDD 求解器）**：
   - **1B 1D-PDD（`~0.5 s/分子`）**：纯 Python 1D 稳态 Scharfetter–Gummel 泊松-漂移-扩散（PDD）偏微分方程求解器，含 Sandberg 2025 1 nm 介电分压、WKB 电子反隧穿/针孔分流、单层双通道空穴提取及非简并玻尔兹曼接触钳位（`Φ_pvk,eff ≤ |VBM| - 0.12 eV`），空间电荷堆积与 S-kink 自然涌现。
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

- **46 篇盲测集（纯钙钛矿、去商业对照 `NO_BENCH`）**：零拟合 `ΔVoc AUC = 0.731 (ρ = +0.42)`、`ΔFF AUC = 0.571`，显著优于黑盒 `SMILES→PCE` 机器学习（`NO_BENCH AUC = 0.477`）。
- **同实验室 `ITO/NiOx` 7-SAM 实测验证**：零拟合 `1B-PDD NiOx` 达到 `Voc RMSE = 13.8 mV`、`FF RMSE = 1.08%`、`PCE RMSE = 0.76%`；5 个平面母核 SAM 排序 `Voc ρ = +0.80`、`FF ρ = +0.70`、`PCE ρ = +0.60`，精准识别 `Br-4PACz` 势垒致 `FF` 跌落。
- **已知盲区**：纯能级/PDD 链条不直接对 `3,6-二芳基` 扭转大位阻防团聚与顶面 `-OMe` 化学钝化打附加分（实测在 `NiOx` 上可额外高出 `+10–15 mV`），因此必须结合三个独立诊断徽章联合判读。

## 快速自检

```bash
python skills/device-physics/device_physics.py
```
