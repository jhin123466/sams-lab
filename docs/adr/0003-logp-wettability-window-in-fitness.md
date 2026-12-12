---
status: accepted
---

# 将 logP 双边窗口因子 f_logp 纳入 fitness 连乘

浸润性代理 `logP` 以双边平台衰减因子 `f_logp`（默认理想窗 `[2.0, 4.5]` 满分，窗外平滑衰减，支持按实验工艺覆盖）纳入 `score.py` 的 `fitness` 连乘，并在三条设计路线中一致生效。单纯做单边上限会纵容过亲水分子（可能导致醇溶剂成膜不良或被极性前驱液洗脱），而不纳入 `fitness` 则会导致自动多核探索不断产出 `logP > 6` 的难铺展大疏水分子。

## Considered Options

- **仅作展示列与后置过滤**：不会扭曲电子结构排序，但在多轮自动寻优中无法引导生成器避开高疏水区域。
- **单边上限门控（`logP <= 4.5`）**：忽略了过低 `logP` 带来的工艺与洗脱风险。

## Consequences

- `score.py` 的 `FACTORS` 需新增 `f_logp`，`weakest` 诊断将能直接暴露「浸润性超窗」瓶颈。
- 历史数据集 `rescore` 时可离线补算 RDKit `logP` 并重算 `fitness`，无需重跑量子化学计算。
