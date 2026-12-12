---
status: accepted
---

# 以钙钛矿 VBM 为唯一能级入口并采用非对称对齐评分

所有设计路线统一接收 `perovskite_vbm` 而非手动换算后的 `target_homo`，并将能级排序收紧为 **HOMO 先中再谈其他** 的两层机制：最佳无势垒紧窗 `[VBM + 0.01, VBM + 0.10] eV`（命中者严格排在所有未命中分子之前，再按偶极/logP/SA/新颖度排序；深于 `VBM + 0.01` 陡降重罚 `σ_deep=0.08`，浅于上限紧凑衰减 `σ_shallow=0.12`）。此前宽窗口（`+0.20`）与平权连乘会让偏浅 `0.3–0.4 eV` 的分子仅凭偶极/logP 挤占前排，违背能级优先匹配原则。

## Considered Options

- **对称高斯 + VBM 自动偏移**：实现最简，但无法区分空穴提取势垒（深于 VBM）与轻微 $V_{\text{oc}}$ 权衡（浅于上限）的物理不对称性。
- **维持 `target_homo` 入口**：把物理换算交给 LLM 提示词，易在多轮对话与不同路线间出现标准不一致。

## Consequences

- 历史以 `target_homo` 运行的 `fitness` 数值与新口径不可直接横向比较，需在重评（`rescore`）时统一换算。
- OpenAPI 工具（`quick_design`、`stepwise_design`、`explore_sams`）需同步将能级参数统一为 `perovskite_vbm`。
