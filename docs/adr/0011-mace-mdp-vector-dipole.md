---
status: accepted
---

# 偶极代理升级为 MACE-MDP 矢量头（取代 ADR-0009 的标量 ft821 默认）

## 背景

ADR-0009 曾把偶极评估回退为 `GFN2-xTB` 平衡几何上的标量 `MACE ft821` 偶极模长（VAL151 MAE 0.7710 D）。2026-12-21 用 `MACE-MDP`（`AtomicDielectricMACE`，原生电荷/偶极/极化率头）做三分量矢量头二次微调，最佳 `mdp_s2_prod1` 在相同 `641/151` 切分上把 VAL151 MAE 降到 **0.0534 D**，显著改善 `5–7 D`、`CN`、`SO2Me`、`CF3` 等重难族；SAMs Lab v3.8 起默认切换至该矢量权重，旧标量 `ft821` 保留为可一键回退的兼容路径。

## 决策

默认权重：`models/samdomain_dipole_mdp_s2_821.model`（`AtomicDielectricMACE`，51,718,739 B / 49.32 MiB，SHA256 `9a17dbad0241c835547eae963871ec673788beb0886020dfc97b3e726fdb490d`）。`skills/dipole/dipole.py` 暴露 `dipole()` / `dipole_vector()` / `dipole_batch()`，返回 `dipole_D`（Debye）与 `vec_D`（三分量 Debye，内部 `e·Å × 4.803204712570263`，`SIGN=+1`）。权重查找顺序：`PEROV_MACE_MODEL` → `PEROV_MACE_MODEL_DIR` → 当前仓库 `models/` → `.git`/common-dir 解析出的主仓库 `models/`，不硬编码固定父目录层级（linked worktree 可用）。

### 指标口径与适用边界

- **VAL151（n=151）：MAE 0.0534 D / RMSE 0.0732 D / bias +0.0012 D / r 0.9993 / mean cos +0.9996。**
  该 `641/151` 切分按家族/（位点×族）分层，验证集与训练集共享家族与化学格子，属于**同分布内插指标，不是跨骨架/跨化学空间泛化**。
- **严格 OOD17（n=17）：MAE 0.0387 D / r 0.9995 / Spearman 1.0000 / mean cos +0.99969。**
  原 OOD18（n=18，B/D/E 新核）复算发现 1 条训练重叠 `C0_Me_Me-4PACz`（同时出现在 `train` 与 `vec_ood18`），已剔除；原 OOD18 n=18 报出的 0.0369 D 仅作审计脚注，不作为正式泛化口径。
- **外部零泄漏中性集（n=109）：MAE 0.1407 D / RMSE 0.2596 D / r 0.9952 / ρ 0.9969**（按 `TRAIN_641` 严格剔重）；对比旧标量 `ft821` MAE 1.2321 D、`GFN2-xTB` MAE 0.6626 D。
- **刚性头基对 PySCF 真值（n=16，`μ_par`）：MAE 0.0537 D / r 0.9997 / cos 1.0000**；`GFN2-xTB` 为 0.9210 D。

### 两套物理口径（不可混用）

1. **整分子筛选**：用偶极模长 `||vec_D||` 落 `[2.0, 4.0] D` 窗（`score.py` 的 `dipole_cal.xtb = [1.0, 0.0]`，不在气相柔性锚定链上做轴向投影）；`score.py` / `scorer.py` 仍严格走 `GFN2-xTB` 平衡几何，ETKDG 仅作定性预览。
2. **`device-physics` 刚性头基**：切掉柔性尾链后用头基的轴向投影 `mu_head_par_mdp_v39_D`（有符号，单位 D）驱动 `dPhi_mol` / `dPhi_top`（eV）；生产默认 `SAMS_HEADGROUP_DIPOLE="mdp"`（`headgroup_xtb.py` / `device_physics.py`），保留 `SAMS_HEADGROUP_DIPOLE=xtb` 一键回退。当前代码实际生效的修正为 `use_dehard = (dip_mode != "xtb")`、`gamma_top = 0.35`、`born_f` 介电修正与衬底预设 `s_pin`（ITO 0.25 / ITO/NiOx 0.04 / FTO 0.25）；仓库内不存在 `gamma_dip=0.42` 参数（以代码为准）。
3. **禁止使用微调权重的 `polarizability` 输出**（训练时极化率读出头冻结，而 `products.1` 已面向偶极微调）；`charges` 也不得替代 xTB Mulliken 电荷计算 `ESP_min_top`（外部对照 r = −0.27）。

### 兼容回退与限制

- 回退：`PEROV_MACE_MODEL` 指向 `samdomain_dipole_ft821.model`（或任意旧标量 `MACE` 权重），模块按类名自动走 `MACECalculator.get_potential_energy()`（返回值即 Debye，不是 eV）。
- 词表仅 10 元素 `H C N O P S Cl Br I`（含 Si/Se 返回 `UNSUPPORTED_ELEMENT`）；最小原子间距 `< 0.70 Å` 返回 `BAD_GEOMETRY`；只在 `GFN2-xTB` 平衡几何上验证为 0.05 D 级精度，ETKDG 几何仅供定性。

### 文档/口径核查备注

- 本 ADR 取代 ADR-0009 的「默认标量 ft821」；`docs/ARCHITECTURE_AND_GUIDE.md`、`skills/dipole/SKILL.md`、`campaign/agent_server.py`、`campaign/chat_runtime.py`、`skills/device-physics/*`、`README.md` 等同步改为 MDP 默认描述，旧 `ft821` 仅标注为回退/基线。
- `campaign/data/device_headgroup_cache.json` 当前仓库内为 **250** 个分子（含 `mu_head_par_mdp_v39_D` 字段 250 条；`.xtb_bak.json` 为旧 v3.7 备份）；历史文档的 248/246/237 为旧口径，已统一改为 250。
- PDD 盲测 AUC：历史文档宣称 46 篇 `NO_BENCH ΔVoc AUC = 0.731`，但 2026-12-21 复算（43 篇）仅 `0.5444 (ρ=−0.095)`（内部复算审计报告 `PDD_INPUT_AUDIT_AND_PIPELINE_REVIEW.md`、`recal_summary.json`）；在正式审计冻结前，文档不再单方面断言 `0.731`，统一标注「复算核查中/待审计」。

## Considered Options

- **继续默认标量 `ft821`**：MAE 0.771 D，重难族误差大；仅在无矢量权重的环境下作为兼容回退保留。
- **纯 `GFN2-xTB` 偶极**：免权重但系统误差大于微调模型（刚性头基对 PySCF 真值 MAE 0.921 D vs MDP 0.054 D），不采用。
- **默认矢量 MDP + 标量 ft821 回退**：精度与可回退性兼得，采纳。

## Consequences

- `skills/dipole` 的 `dipole_D` 与 `vec_D` 接口保持向后兼容；`score_cache` 以 `model_tag()` 分桶（`mdp821` 与 `ft821` 隔离）。
- 评测与文档必须携带模型 tag 与 split protocol；评测脚本输出需包含 `model` / `model_tag` / `is_vector_model` / `split_protocol` 字段，并按 `<model_tag>` 命名输出，不覆盖历史无 tag 记录。
- 后续如要声称「跨骨架泛化」，需补按 Murcko scaffold / 家族分组的严格留出评测；在此之前对外数字必须注明「同分布内插（VAL151）」或「组外严格集（OOD17 / 外部 n=109）」。
