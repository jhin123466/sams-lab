---
status: accepted
---

# 合成可行性审查采用显式分子图拓扑 + 大模型简易推断（取代 ADR-0007）

当前 Demo 阶段不接入外部逆合成 API（`AiZynthFinder / ASKCOS`），`check_synthesizability` 统一采用 **RDKit `SA <= 2.5` + 静态结构风险标 + 规则化 SAM 关键偶联线索 + 显式分子图拓扑结构**，交由基座大模型直接完成合成可行性与关键断键步骤的简易推断（对外展示与提示词不暴露底层拓扑编码工具名称）。此举消除外部服务依赖与「引擎未就绪」降级噪音，让单分子与 Shortlist 审查在秒级内稳定给出可用的实验参考。

## Considered Options

- **接入外部 AiZynthFinder / ASKCOS 逆合成树**：路线商业可得性核验更严谨，但当前 Demo 阶段引入额外部署与权重维护成本，且未配置时会产生反复降级提示。

## Consequences

- `check_synthesizability` 移除外部 API 调用与 `retro_backends` 状态块，直接返回 `SA`、`risk_flags`、`retrosynthesis_hints` 与 `topology_graph`。
- 前端点击「合成审查」直接联动对话流由大模型结合显式图拓扑给出简洁偶联步骤。
