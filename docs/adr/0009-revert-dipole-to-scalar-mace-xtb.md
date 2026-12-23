---
status: superseded by ADR-0011
---

# 偶极评估回退为 GFN2-xTB 几何上的标量 MACE ft821 模长（取代 ADR-0002）

> 本 ADR 仅作历史记录；默认权重已于 2026-12-21 升级为 `samdomain_dipole_mdp_s2_821.model`（`MACE-MDP` 矢量头），现行决策见 [ADR-0011](0011-mace-mdp-vector-dipole.md)。

偶极打分与展示回退为原方案：**GFN2-xTB 唯一几何上的 `MACE ft821` 标量偶极模长 `dipole_D`（不乘 `axial_cos` 投影、不做硬减 `-0.37 D` 偏移）**，默认参考窗保持 `2.0–4.0 D`。实测发现单分子气相 xTB 构象中柔性烷基链（如 `-CH2CH2-PO3H2`）会发生弯曲折叠，用气相「P → 母核质心」向量做轴向投影会严重失真（导致经典有效分子 `2PACz` 被折成 `0.67 D`、`F-2PACz` 被折成 `1.05 D`），无法代表分子锚定在 ITO/NiOx 表面伸展后的真实法向偶极。

## Considered Options

- **继续使用气相 `P → core` 投影 `μ∥`**：气相链折叠引入不可控的构象噪声，会系统性误杀柔性长链 SAM 候选。
- **把烷基链强制拉直再算投影**：属于人为构造的非平衡构象，缺乏量子化学一致性。

## Consequences

- `score.py` 的 `dipole_value` 直接返回 `dipole_xtb_D`（`MACE ft821`，`dipole_cal = [1.0, 0.0]`）；保留 `GFN2-xTB` 唯一几何口径（ADR-0008 移除 `etkdg` 仍然生效）。
- `design_brief.py`、`agent_core.py`、`agent_server.py` 与前端物理指标视图统一展示 `dipole_D`（单位 D），不再以失真的气相轴向投影作为主判据。
