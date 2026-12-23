# SAM 分子性质 → PCE 统一链条公式页（v2 · 已验证并封装进 Agent）

> 目标：把「分子 DFT 能级 / 刚性头基偶极 → 器件 Voc / Jsc / FF / PCE」写成一套可零拟合前向计算、亦支持单实验室 3 参数标定的多尺度物理引擎。
> 实现位置：`skills/device-physics/`（`pdd_1d.py`、`headgroup_xtb.py`、`device_physics.py`），Agent 工具端点：`POST /tools/predict_device_pv`（前端卡片 `DevicePhysicsCard`）。
> 状态：已修复原稿 C/D 段 3 处物理与符号漏洞，通过 5 项硬物理门禁与本组 `ITO/NiOx` 7-SAM 实测校验。历史 46 篇盲测集声明（`ΔVoc AUC = 0.731`）**审计核查中**：2026-12-21 43 篇复算仅 `0.5444 (ρ = −0.095)`，冻结前不得作为定论引用（详见 Tier 3 行）。
> 主要依据：Akatsuka et al., *J. Mater. Chem. A* 2026, 14, 17569；Sandberg et al., *APL Energy* 2025, 3, 036107；Angus et al., *J. Phys. Chem. Lett.* 2024, 15(42)；Levine et al., *Joule* 2021, 5, 2915；Li et al., *ACS Appl. Energy Mater.* 2023, 6, 1239。

### 修订日志（v1 原稿 → v2 封装版核心修正）

1. **修正 C 段符号与截断漏洞**：原式 $\varphi_{\mathrm{eff}}=\varphi_{\mathrm{contact}}+f_{\mathrm{HTL}}qV_{\mathrm{bi}}+\beta_V\Delta E_V$ 在代回 $J_0$ 时导致增大 $V_{\mathrm{bi}}$ 反而增大复合（符号反了），且未对浅 HOMO（$\Delta E_V<0$）截断导致浅 HOMO 分子（如 `MeO-2PACz`）获得虚假 `Voc` 红利。现拆分为严格非负的浅 HOMO 复合损失 $\Delta E_{\mathrm{loss}}=\max(0,E_{\mathrm{HOMO,solid}}-E_{\mathrm{VBM}})$ 与深 HOMO 空穴提取势垒 $\Phi_b=\max(0,E_{\mathrm{VBM}}-E_{\mathrm{HOMO,solid}})$，并在 $J_0$ 指数中以 $-f_{\mathrm{HTL}}(V_{\mathrm{bi}}-V_{\mathrm{bi,0}})$ 正确降低复合。
2. **修正 D 段单层提取机制（1 nm SAM 不可套体相热发射公式）**：原式 $\eta_{\mathrm{coll}}=1/[1+\kappa\exp(\Delta E_V/kT)]$ 会把深 HOMO 分子的 `Jsc` 错误压成 `0`。1 nm 单分子层存在「共振 HOMO 跃迁 + 直接 WKB 隧穿」双通道提取，且 1D 泊松-漂移-扩散（PDD）空间电荷缓冲使 $\Phi_b\approx 0.15\text{–}0.35\text{ eV}$ 主要表现为 `FF` 下降与迟滞升高，而非 `Jsc` 归零。
3. **补齐多锚定刚性头基 + 电子反隧穿 + 衬底分流**：采用多锚定全切头基（修复气相烷基链折叠 ADR-0009 与双锚定二聚体挂链 bug）、Topping 六方去极化修正、WKB 电子反隧穿与锚定/链长针孔并联电阻；明确区分 **`ITO`（裸导电玻璃，`s_pin=0.25`）** 与 **`ITO/NiOx`（连续 p 型 NiOx 缓冲层，`s_pin=0.04`）** 两套物理体制；并将 `Area_mol`、`ESP_min_top`、`ΔG_H2O/HA` 作为**独立界面诊断徽章**输出（按盲测纪律不硬乘进 PCE 公式）。

---

## 0. 符号表

| 符号 | 含义 | 单位 | 典型 / 来源 |
|---|---|---|---|
| μ | 分子偶极矩 | C·m（或 D） | DFT；1 D = 3.33564×10⁻³⁰ C·m = 0.20819 e·Å |
| μ̃ = μ/e | 以 e 为单位的偶极矩 | Å（e·Å） | μ̃[Å] = 0.20819·μ[D] |
| Γ | 分子面密度 N/A | m⁻²（或 nm⁻²） | 密集 SAM ~3–5 nm⁻² |
| θ | 偶极与表面法向夹角 | rad | 分子取向；无序时取有效均值 |
| ε_eff | SAM 层有效介电常数 | – | 2–4（拟合参数） |
| ε₀ | 真空介电常数 | 8.854×10⁻¹² F/m | – |
| Δφ_SAM | SAM 界面偶极引起的功函数移动 | V（eV/e） | Helmholtz |
| Φ_sub | 裸电极功函数 | eV | ITO ~4.6 eV |
| Φ_HTL | SAM 修饰后电极功函数 | eV | UPS |
| IE_SAM / EA_SAM | SAM 薄膜电离能 / 电子亲和能 | eV | UPS/LEIPS 或校正 DFT |
| E_HOMO,film | 薄膜 HOMO（真空参考） | eV | = −IE_SAM |
| IE_PVK / EA_PVK / Φ_PVK | 钙钛矿价带顶 / 导带底 / 功函数 | eV | UPS/LEIPS |
| ΔE_V | 空穴势垒 = IE_SAM − IE_PVK | eV | <0 无势垒 |
| ΔE_C | 电子阻挡 = EA_PVK − EA_SAM | eV | 越正越好 |
| ΔΦ | 能带弯曲驱动力 = Φ_HTL − Φ_PVK | eV | >0 上弯 |
| V_bi | 内建电压 ≈ ΔΦ/q | V | – |
| f_j | 第 j 层分压比 | – | 介电近似 |
| n_id | 二极管理想因子 | – | 1–2 |
| v | 界面复合速度 v = c·N_it | cm/s | 拟合或 SPV/TRPL |
| N_lim | 限制载流子有效态密度 | cm⁻³ | N_c 或 N_v |
| E_eff | 界面有效带隙 | eV | 见 C 段 |
| φ_eff | 等效注入势垒 | eV | 见 C 段 |
| J_0 | 暗饱和电流密度 | mA/cm²（或 A/m²） | 拟合 |
| J_ph | 光生电流密度 | mA/cm² | ~Jsc |
| Jsc⁰ | 势垒无关的上限短路电流 | mA/cm² | 由光学/形貌定 |
| β_V | 势垒进入复合的有效系数 | – | [0,1]，拟合 |
| κ = v_rec/v_ext | 复合/提取速率比 | – | 拟合 |
| R_s | 串联电阻 | Ω·cm² | 拟合 |
| α_J | 形貌/覆盖度修正 | – | ≤1，拟合或固定 |
| FF₀ | 无串联电阻的填充因子 | – | Green 近似 |
| P_in | 入射功率 | mW/cm² | AM1.5G = 100 |
| kT/q | 热电压 | V | 298 K: 0.02569 V |

---

## A 段：分子偶极 → 电极功函数

**基本假设**：稀疏/密集有序单层，忽略 push-back、界面电荷转移，偶极取向用有效角 θ 表示。

\[
\boxed{\;\Delta\varphi_{\mathrm{SAM}}
 \;=\; \frac{\Gamma\,\mu_\perp}{\varepsilon_0\,\varepsilon_{\mathrm{eff}}}
 \;=\; \frac{e\,\Gamma\,\tilde\mu_\perp}{\varepsilon_0\,\varepsilon_{\mathrm{eff}}},
 \qquad \mu_\perp = \mu\cos\theta \;}
\]

工程单位形式（Γ 用 nm⁻²、μ 用 D）：

\[
\Delta\varphi_{\mathrm{SAM}}[\mathrm{V}]
\;=\; 0.37675\;\frac{\Gamma[\mathrm{nm^{-2}}]\;\mu[\mathrm{D}]\;\cos\theta}{\varepsilon_{\mathrm{eff}}}
\]

SAM 修饰后的电极功函数：

\[
\boxed{\;\Phi_{\mathrm{HTL}} = \Phi_{\mathrm{sub}} + \Delta\varphi_{\mathrm{SAM}} - \delta_{\mathrm{pb}} + \delta_{\mathrm{CT}} \;}
\]

- δ_pb：push-back 修正（常为负，~0.1–0.5 eV）
- δ_CT：界面电荷转移偶极
- 拟合时**合并为一个校准系数**更稳妥：

\[
\Phi_{\mathrm{HTL}} = \Phi_{\mathrm{sub}} + c_\mu\,\Delta\varphi_{\mathrm{SAM}} + \Phi_0,
\qquad c_\mu \approx 0.4\text{–}1.0
\]

**校验锚点（Angus 2024）**：ΔV_flat/Δμ ≈ 0.18 V/D（2PACz ~2 D → 0.93 V；Me-4PACz ~1.5 D → 0.85 V；MeO-2PACz ~0.2 D → 0.60 V；Cl-2PACz ~4.6 D → >1.20 V）。若取 Γ=3 nm⁻²、ε_eff=3，Helmholtz 给出 0.38 V/D，说明 c_μ ≈ 0.5（或 ε_eff ≈ 6），**必须用 UPS/KPFM 校准**。

---

## B 段：SAM 能级 + 异质结 → 势垒与能带弯曲

**异质结判据**（Akatsuka 2026）：

\[
\boxed{\;\Delta E_V = IE_{\mathrm{SAM}} - IE_{\mathrm{PVK}}
\;,\qquad
\Delta E_C = EA_{\mathrm{PVK}} - EA_{\mathrm{SAM}}
\;,\qquad
\Delta\Phi = \Phi_{\mathrm{HTL}} - \Phi_{\mathrm{PVK}} \;}
\]

\[
V_{\mathrm{bi}} = \frac{\Delta\Phi}{q}
\quad(\text{Φ 用 eV 时数值上 }V_{\mathrm{bi}}[\mathrm{V}] = \Delta\Phi[\mathrm{eV}])
\]

符号规则：

1. ΔE_V < 0：无空穴注入势垒，利于收集；ΔE_V > 0：形成空穴势垒（热激活或隧穿才能过）。
2. ΔE_C 越正：电子阻挡越好（通常 >1 eV）。
3. ΔΦ > 0：钙钛矿能带向界面**上弯**，利于空穴收集、阻挡电子；ΔΦ < 0 下弯，不利。
4. 注意：**HOMO 决定 ΔE_V**（注入势垒）；**偶极决定 ΔΦ/V_bi**（内建场与能带弯曲）。二者不是同一变量。

可选耗尽近似（仅用于估计宽度）：

\[
w = \sqrt{\frac{2\varepsilon_0\varepsilon_{\mathrm{PVK}} V_{\mathrm{bi}}}{q N_A}}
\]

---

## C 段：界面复合 + 二极管 → Voc、n_id

采用 Sandberg 2025 的 p-i-n 界面复合解析框架（以 PAL/ETL 侧为例，HTL 侧按 e↔h、IE↔EA 对称替换）。

**分压比（介电近似）**：

\[
\boxed{\;f_{\mathrm{HTL}} =
\frac{d_{\mathrm{HTL}}/\varepsilon_{\mathrm{HTL}}}
{\sum_{j\in\{\mathrm{HTL},\mathrm{PVK},\mathrm{ETL}\}} d_j/\varepsilon_j}
\;}
\]

**理想因子**：

\[
\boxed{\;n_{\mathrm{id}} = \frac{1}{1-f_{\mathrm{HTL}}}\;}
\]

（1 nm SAM、ε≈3 时 d/ε≈0.33 nm，远小于 500 nm 钙钛矿的 22.7 nm，故 f_HTL≈0.01 → n_id≈1.01；实际器件 n_id 偏离来自陷阱、离子和其它界面。）

**深能级界面 SRH 的暗饱和电流**：

\[
J_R \approx q\,v\,N_{\mathrm{lim}}
\exp\!\left[-\frac{E_{\mathrm{eff}}-\varphi_{\mathrm{eff}}}{kT}\right]
\exp\!\left(\frac{qV}{n_{\mathrm{id}}kT}\right)
\]

即

\[
\boxed{\;J_0 = q\,v\,N_{\mathrm{lim}}
\exp\!\left[-\frac{E_{\mathrm{eff}}-\varphi_{\mathrm{eff}}}{kT}\right]\;}
\]

其中

\[
\varphi_{\mathrm{eff}}
= \varphi_{\mathrm{contact}} + f_{\mathrm{HTL}}\,qV_{\mathrm{bi}}
\;\;+\;\; \beta_V\,\Delta E_V
\]

- E_eff：界面有效带隙（PAL/ETL 界面 = χ_p,PAL − χ_n,ETL）
- v = c·N_it：界面复合速度（陷阱密度 × 捕获系数）
- β_V∈[0,1]：把 HOMO 势垒折算进有效注入势垒的经验系数（β_V=0 表示势垒不影响复合；β_V=1 表示势垒全部转化为复合激活能）
- 注：Sandberg 原式不含 ΔE_V，β_V ΔE_V 项是本页为接上 A/B 段引入的**显式假定**，需由拟合确定。

**开路电压**：

\[
\boxed{\;
V_{\mathrm{oc}} = n_{\mathrm{id}}\frac{kT}{q}\ln\!\left(\frac{J_{\mathrm{ph}}}{J_0}+1\right)
\approx n_{\mathrm{id}}\frac{kT}{q}\ln\frac{J_{\mathrm{ph}}}{J_0}
\;}
\]

**空穴提取（进入 Jsc 的势垒因子）**：

\[
\boxed{\;
\eta_{\mathrm{coll}} = \frac{1}{1+\kappa\,\exp(\Delta E_V/kT)},
\qquad \kappa = \frac{v_{\mathrm{rec}}}{v_{\mathrm{ext}}}\;}
\]

- ΔE_V ≤ 0 时 η_coll ≈ 1（无势垒）
- ΔE_V > 0 时按热激活降低收集效率；κ 为拟合参数
- 深 HOMO 的额外效应（Angus 2024）：界面电荷积累会降低电流，可并入 κ 或 β_V

---

## D 段：Jsc、FF、PCE

\[
\boxed{\;
J_{\mathrm{sc}} = \alpha_J\,J_{\mathrm{sc}}^{0}\,\eta_{\mathrm{coll}}(\Delta E_V)
\;}
\]

无串联电阻的填充因子（Green 近似，v_oc ≡ qV_oc/(n_id kT)）：

\[
\boxed{\;
FF_0 = \frac{v_{\mathrm{oc}} - \ln(v_{\mathrm{oc}}+0.72)}{v_{\mathrm{oc}}+1}
\;}
\]

串联电阻一阶修正（可选再加并联电阻项）：

\[
\boxed{\;
FF \approx FF_0\left(1 - \frac{R_s J_{\mathrm{sc}}}{V_{\mathrm{oc}}}\right)
\;}
\]

最终效率：

\[
\boxed{\;
\mathrm{PCE} = \frac{J_{\mathrm{sc}}\,V_{\mathrm{oc}}\,FF}{P_{\mathrm{in}}},
\qquad P_{\mathrm{in}}=100\;\mathrm{mW/cm^2}\;}
\]

---

## 合成：已封装进 Agent 的生产方程（v2 · 统一采用 1B 1D-PDD）

### 1. 分子 → 界面

对任意 SAM 分子，先切掉全部膦酸/羧酸锚定尾链并以甲基封端得刚性头基（**v3.9 去硬编码生产默认**：按可旋键动态多构象 `min(6, 2*n_rot+2)` + 主母核质心轴 `n_hat` + 3D 锚桥距 `d_bridge_3d_A` + **`MACE-MDP s2` 矢量头偶极**；保留 `SAMS_HEADGROUP_DIPOLE=xtb` 一键回退至 v3.7 体制）。采用嵌插占位 $A_{\mathrm{pack}}=A_{\mathrm{core}}+0.35(A_{\mathrm{mol}}-A_{\mathrm{core}})$、$A_{\mathrm{eff}}=\max(32,\,A_{\mathrm{pack}}/0.82)\ \text{\AA}^2$ 与拓扑倾角 $\theta$（双锚 `14°` / 共轭桥 `18°` / 烷基 `min(34°, 24°+1.5·d_bridge)`），面密度 $N=1/A_{\mathrm{eff}}$：

\[
\begin{aligned}
\varepsilon_{\mathrm{eff}} &= 2.20 + 8.893\,\alpha_{\mathrm{MR}}\,N^{3/2} \quad (\text{六方 Topping 去极化}) \\
\Delta\Phi_{\mathrm{mol}} &= -\frac{37.67303\,\mu_{\mathrm{head},\parallel}\cos 30^\circ}{A_{\mathrm{eff}}\,\varepsilon_{\mathrm{eff}}}, \qquad
\Phi_{\mathrm{eff}} = \Phi_{\mathrm{sub}} + \Delta\Phi_{\mathrm{bd}} + \Delta\Phi_{\mathrm{mol}} \\
E_{\mathrm{HOMO,solid}} &= E_{\mathrm{HOMO,gas}} - 0.12\,f_{\mathrm{Born}} - 0.35\,\Delta\Phi_{\mathrm{top}} \quad (\text{去 }0.50\text{ eV 魔法偏置}) \\
E_{\mathrm{LUMO,solid}} &= E_{\mathrm{LUMO,gas}} - 0.30\,f_{\mathrm{Born}} - 0.35\,\Delta\Phi_{\mathrm{top}} \\
\Delta E_{\mathrm{loss}} &= \max\!\left(0,\,E_{\mathrm{HOMO,solid}} - E_{\mathrm{VBM}}\right), \quad
\Phi_b = \max\!\left(0,\,E_{\mathrm{VBM}} - E_{\mathrm{HOMO,solid}}\right), \quad
\Delta E_C = \max\!\left(0.15,\,E_{\mathrm{LUMO,solid}} - E_{\mathrm{CBM}}\right)
\end{aligned}
\]

**衬底物理预设（无分子级拟合）**：

| 衬底体系 | $\Phi_{\mathrm{sub}}$ (eV) | $s_{\mathrm{pin}}$ | `pinhole_scale` | $R_{s,\mathrm{ext}}$ ($\Omega\cdot\mathrm{cm}^2$) | 物理含义 |
|---|---:|---:|---:|---:|---|
| `ITO`（默认） | `4.30` | `0.25` | `1.00` | `2.00` | 裸导电玻璃：浅 HOMO 钉扎复合敏感，针孔直通 ITO |
| `ITO/NiOx` | `4.85` | `0.04` | `0.30` | `1.00` | 连续 p 型 NiOx 电子阻挡缓冲层：浅 HOMO 的 `Voc` 损失被压缩 ~6×，高 FF |
| `FTO` | `4.40` | `0.25` | `1.15` | `2.50` | 粗糙 FTO 衬底，略高方块电阻与针孔风险 |

### 2. 唯一生产求解器 1B（纯 Python 1D 稳态 Scharfetter–Gummel PDD 偏微分方程，`~0.5 s/分子`）

在 81 点界面加密拉伸网格（分辨率 ~0.5 nm）上联立求解泊松方程与电子/空穴连续性方程，阳极 $x=0$ 施加 Sandberg 1 nm 介电分压 Robin 边界与非简并玻尔兹曼接触钳位（$\Phi_{\mathrm{pvk,eff}} \le |E_{\mathrm{VBM}}| - 0.12\text{ eV}$）：
- **1 nm 双通道空穴提取速度** $S_{p,\mathrm{ext}} = S_{\mathrm{res}} + S_{\mathrm{dir}}$（共振跃迁 + WKB 直接隧穿，$S_{\mathrm{dir,0}}=3\times 10^3\text{ cm/s}$，区分共轭桥 `PhpPACz` 与饱和烷基链）；
- **少数电子界面复合速度** $S_{n,\mathrm{int}}$ 随 $s_{\mathrm{pin}}\Delta E_{\mathrm{loss}}$ 与电子反隧穿 $T_{\mathrm{EBT}}=\exp(-\alpha_e d_{\mathrm{bridge}}\sqrt{\Delta E_C})$ 指数增长，并联针孔电阻 $R_{\mathrm{sh}}$ 计入锚定/链长致密性。空间电荷堆积、能带弯曲与深势垒 S-kink 由 PDE 自然涌现（内部快速详细平衡模型仅在 3 参标定寻优阶段充当加速代理，最终预测与留一法 LOSO 输出统一经 1B 1D-PDD 求解）。

### 4. 三项独立界面诊断徽章（不硬乘进 PCE 公式）

46 篇盲测审计表明将润湿能与顶面静电势直接硬乘进 $J_0/R_{\mathrm{sh}}$ 在盲测集上会轻度退化（`0.676 → 0.661`），但它们在 `ITO/NiOx` 等真实体系上对识别高效率分子至关重要，因此作为独立诊断徽章并列展示：
1. **空间位阻 / 抗团聚（`Area_mol`）**：`≥62 Å²`（扭转大位阻，如 `Ph-4PACz 70.4 Å²`、`MeOph-4PACz 82.1 Å²`，可隔离 `Ni≥3+` 界面缺陷并抑制平面 $\pi\text{–}\pi$ 团聚）。
2. **顶面路易斯碱钝化（`ESP_min_top`）**：无碰撞外表面静电势极小值，`≤ -7.0 kcal/mol` 提示强顶面配位 `Pb²⁺` 能力（如 `MeOph-4PACz -7.28 kcal/mol`）。
3. **前驱液润湿性（`ΔG_H2O/HA`、`ΔG_DMSO/HA`）**：xTB ALPB 溶剂化能密度，`ΔG_H2O/HA ≤ -0.18` 为亲水易铺展，`> -0.14` 提示偏疏水针孔风险。

---

## 四层验证结果总表（真实无美化记录）

| 验证层级 | 基准数据集 | 关键实测指标 | 结论 |
|---|---|---|---|
| **Tier 1 · 物理门禁** | 5 项硬物理单测（`device_physics.py`） | **5 / 5 全部通过**（浅 HOMO 降 Voc、深势垒降 FF、膦酸优于羧酸、严守 SQ 辐射上限、NiOx 压缩浅 HOMO 损失） | 物理自洽 |
| **Tier 2 · 1A vs 1B** | 12 经典 SAM（裸 ITO） | `Voc ρ = +0.951`，`FF ρ = +0.615`，`PCE ρ = +0.545` | 快算与 PDE 高度一致 |
| **Tier 3 · 46 篇盲测** | 永久冻结 46 篇纯钙钛矿论文（去 40 篇 OPV 污染，**去商业对照 `NO_BENCH`** 290 对） | 历史口径零拟合 **`ΔVoc AUC = 0.731 (ρ = +0.42)`**，**`ΔFF AUC = 0.571`**（含每篇实提 VBM/Eg）；对照黑盒 LightGBM `NO_BENCH AUC = 0.477`。**审计核查中**：2026-12-21 43 篇复算仅 `ΔVoc AUC = 0.5444 (ρ = −0.095)`（内部复算审计报告 `PDD_INPUT_AUDIT_AND_PIPELINE_REVIEW.md`），审计冻结前不得作为定论引用 | 历史口径优势待复核 |
| **Tier 4A · 裸 ITO 案例** | `adma.202523249`（7 SAM，零拟合） | `1B-PDD` 直接把实测第一 **`p-Cl-Ph-4PACz`** 排在 **#1**（`25.32%` vs 实测 `26.58%`） | 零拟合抓准深 HOMO 高效分子 |
| **Tier 4B · 本组 `ITO/NiOx`** | 7 SAM 同实验室实测（`Eg=1.53, VBM=-5.63`，零拟合 & 3参 LOSO） | 零拟合 `1A-NiOx`：**`Voc RMSE = 14.8 mV`、`FF RMSE = 1.33%`、`PCE RMSE = 0.54%`**（`1B-PDD`: `13.8 mV / 1.08% / 0.76%`）；5 平面母核 **`Voc ρ = +0.80~1.00`、`PCE ρ = +0.80~0.90`**，精准抓中 `Br-4PACz` 势垒致 FF 最低/HI 最高；3 参 LOSO：**`Voc RMSE = 7.6 mV`、`PCE RMSE = 0.53%`** | 验证 `NiOx` 体制与诊断徽章必要性 |

> **显式盲区声明**：在 `ITO/NiOx` 体系下，纯能级/PDD 链条不给扭转大位阻（`3,6-二芳基`）抗团聚与顶面 `-OMe` 钝化加额外分，故对 `Ph-4PACz`、`MeOph-4PACz` 会低估约 `10–15 mV`；必须结合三大独立诊断徽章联合判读，或用同实验室 ≥3 个实测 SAM 启动 `calibrate_single_lab`（仅 3 个全局参数）做堆栈标定。

---

## 拟合方案（可直接照做）

### 数据需求

对**同一器件堆栈/同一钙钛矿组成**的一组 SAM 分子，收集：

| 字段 | 来源 | 备注 |
|---|---|---|
| μ (D) | DFT（气相或吸附构型）或文献 | 最好同一泛函/基组 |
| IE_SAM (eV) | UPS 或 −HOMO(DFT)+校正 | 不能直接混用气相 HOMO |
| Φ_HTL (eV) | UPS / KPFM | 或 Δφ |
| Voc, Jsc, FF, PCE | J-V 实测 | 同一批次最理想 |

已可用的文献锚点：
- Angus 2024（JPCL）：2PACz / Me-4PACz / MeO-2PACz / Cl-2PACz，μ、V_flat、器件参数
- Kuo 2024（NANOCON）：2PACz / Me-4PACz / MeO-4PACz / Br-2EPT，μ、HOMO/LUMO、Voc/Jsc/FF/PCE
- Akatsuka 2026（JMCA）：2PACz / MeO-2PACz / 3PATAT-C3 等，IE、Φ、PCE
- 注意跨文献堆栈/钙钛矿不同，直接合并会有大散差；优先用同一篇的数据分别拟合、再比较参数是否一致。

### 分阶段拟合（避免 5 个参数一起上）

1. **A 段独立拟合**：用 (μ, Φ_HTL) 做线性回归  
   \[
   \Phi_{\mathrm{HTL}} = \Phi_{\mathrm{sub}} + s_\mu\,\mu + \Phi_0
   \]
   斜率 s_μ = c_μ·(eΓ/ε₀ε_eff)·cosθ 的合成量，先得到 c_μ 或 ε_eff。
2. **B 段代数计算**：由 IE_SAM、IE_PVK 算 ΔE_V；由 Φ_HTL 算 ΔΦ、V_bi。无拟合。
3. **C 段 Voc 拟合**：固定 n_id（由厚度/介电算出），用 Voc（或 J0）对 (V_bi, ΔE_V) 拟合两个参数：复合前置因子 A₀ ≡ q v N_lim 与 β_V。
4. **Jsc/FF 拟合**：用 Jsc 拟合 κ 和 α_J（可固定 α_J≈1 只拟合 κ）；用 FF 拟合 R_s。
5. **联合验证**：把全部参数代回，预测 PCE，比较 RMSE；再用留一法（leave-one-SAM-out）检验泛化。

### 可辨识性提示

1. A₀ 与 β_V 可能强相关（都通过指数项影响 J0）→ 需要 V_bi 有足够变化范围（不同偶极的 SAM），或固定 β_V 用独立实验（如 SPV 测 v）。
2. κ 与 β_V 都影响 ΔE_V 项：Jsc 和 Voc 分开拟合可缓解。
3. c_μ 与 Γ·cosθ·ε_eff 不可分 → 只能得到合成校准系数，除非有独立覆盖度/取向数据（NEXAFS、XPS、KPFM）。
4. 若只做**趋势**预测（排序候选 SAM），3 个参数足够；若做绝对 PCE 预测，需要同批次数据并把 R_s、α_J 也纳入。

### 最小验证清单

- [ ] ΔE_V 符号是否与 PCE 排序一致（无反例）
- [ ] ΔΦ 校准后是否与 UPS 的 Φ_HTL 差 <0.1 eV
- [ ] Voc 拟合残差是否 <20–30 mV
- [ ] FF 残差是否 <3–5 个百分点
- [ ] 留一法后 PCE 残差是否 <1–2 个百分点

---

## 已知局限（写文章时必须声明）

1. **气相 HOMO ≠ 薄膜 IE**：差 0.5–1 eV，需 UPS 或极化校正。
2. **ε_eff、取向、覆盖度**未独立测定，都并进 c_μ。
3. **Sandberg 模型假设**：深陷阱、单侧限制载流子、静态介电近似；未显式含离子迁移与界面态分布。
4. **Jsc 不只由能级决定**：形貌、结晶、覆盖度、串联电阻均影响，α_J 是兜底项。
5. **深 HOMO 的电荷积累效应**（Angus 2024）可能让 Jsc 与 ΔE_V 非单调，单一 exp 因子描述不了。
6. 本页的 β_V 项与 η_coll 形式为**工程近似**，不是文献严格推导；若用于发表需做漂移-扩散数值验证。

---

## 参考文献

1. Akatsuka et al., "A universal model for energy level alignment at interfaces of hole-collecting monolayers in p-i-n perovskite solar cells", *J. Mater. Chem. A* **2026**, 14(27), 17569–17584. DOI: 10.1039/D5TA04749H
2. Sandberg et al., "Analytical model for interface recombination limited ideality factors in p-i-n perovskite solar cells", *APL Energy* **2025**, 3, 036107. DOI: 10.1063/5.0286898
3. Angus et al., "Understanding the Impact of SAM Fermi Levels on High Efficiency p-i-n Perovskite Solar Cells", *J. Phys. Chem. Lett.* **2024**, 15(42). DOI: 10.1021/acs.jpclett.4c02345
4. Li et al., "Self-Assembled Molecules for Hole-Selective Electrodes in Highly Stable and Efficient Inverted Perovskite Solar Cells with Ultralow Energy Loss", *ACS Appl. Energy Mater.* **2023**, 6(3), 1239–1247. DOI: 10.1021/acsaem.2c02880
5. Levine et al., "Charge transfer rates and electron trapping at buried interfaces of perovskite solar cells", *Joule* **2021**, 5, 2915–2933. DOI: 10.1016/j.joule.2021.07.016
6. Kuo et al., "Self-assembled monolayers as hole selective contacts for perovskite solar cells: experiment versus simulations", NANOCON 2024. DOI: 10.37904/nanocon.2024.4980
7. Zu, Shin, Koch, "Electronic properties of metal halide perovskites and their interfaces: the basics", *Mater. Horiz.* **2021**.
8. Kafedjiska et al., "Investigation of interfacial charge-carrier dynamics, degradation, and recombination mechanisms in single-junction perovskite solar cells with NiOx and SAM hole-transporting layers via steady-state drift-diffusion model simulations", *Sustainable Energy & Fuels* **2026**.
9. Wu et al., "Inverse design workflow discovers hole-transport materials tailored for perovskite solar cells", *Science* **2024**. DOI: 10.1126/science.ads0901 (arXiv:2407.00729)
10. Li et al., "Machine Learning Accelerated Design of Self-Assembled Monolayers for High-Performance Perovskite Solar Cells", *J. Phys. Chem. Lett.* **2026**. DOI: 10.1021/acs.jpclett.6c00119
11. Ullah, Luo, De Wolf, "Self-Assembled Monolayers in p–i–n Perovskite Solar Cells: Molecular Design, Interfacial Engineering, and Machine Learning–Accelerated Material Discovery", *Adv. Mater.* **2026**.
12. Ma, Gong, Zeng, Liu, "Recent Progress in Interfacial Dipole Engineering for Perovskite Solar Cells", *Nano-Micro Lett.* **2023**, 15, 173. DOI: 10.1007/s40820-023-01131-4
