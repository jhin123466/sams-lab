---
status: accepted
---

# 步进设计分层开放三档取代模式，并扩展非平面/非对称并环母核

`stepwise_design` 将取代模式从写死的 `symmetric=True` 改为显式三档开关——默认 `symmetric`（对称双取代），按需显式切换 `mono`（单取代）或 `asymmetric`（非对称双取代）；同时在母核库中补充 2–3 个非平面/非对称并环骨架（如 `A-4PADCB` 核、螺环/扭曲芳胺核）并补算统一的 `B3LYP/def2-SVP` 基准。仅保留平面核 + 对称双取代会错失近年主流的抗胶束聚集与推拉偶极设计，而若在默认枚举中无门槛混入全部非对称双取代，又会引发组合爆炸并把大量需多步保护/分步偶联的高成本分子推到前排。

## Considered Options

- **仅开放 `mono` + `symmetric`**：规避双不同取代基的合成复杂度，但失去推拉型非对称偶极微调能力。
- **默认全量混入非对称枚举**：组合空间膨胀一个量级，且稀释步进设计前 10 个候选的合成性价比。

## Consequences

- `FixedCoreSpace` 枚举器需支持 `mode in ("symmetric", "mono", "asymmetric")` 并保持远端优先排序。
- 新增母核需同步经 `calc_core_benchmarks.py` 产出真实 Gaussian 基准并更新至 `core_dft_benchmarks.json`。
- 非对称双取代在合成审查中需自动提示「分步偶联/单边保护成本」风险。
