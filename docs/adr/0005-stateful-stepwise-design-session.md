---
status: accepted
---

# 为步进协同设计引入独立持久化 DesignSession 状态机

步进协同设计引入带 `session_id` 的独立持久化 `DesignSession`（落盘 JSON），自动维护关联的 `DesignBrief`、已展示分子集合（跨轮自然去重）、用户否决特征与钦点短名单（`Shortlist`），而不是依赖大模型手动传参翻页，也不强行复用自动多轮探索的 `campaign/boards/` 结构。此前 `stepwise_design` 无状态且确定性枚举，用户要求「换一批」时会重复吐出完全相同的分子，且缺乏承接人机筛选沉淀的短名单载体。

## Considered Options

- **无状态 + 大模型自传 `exclude_smiles`**：对话拉长后极易遗漏历史 SMILES 导致重复生成或上下文膨胀。
- **直接复用 `campaign/boards/board.json`**：`board.json` 面向自动多轮探索（含 bandit 扩核与自动 LLM 决策），与人工主导的步进微调生命周期不同，强行混用会造成字段耦合。

## Consequences

- `stepwise_design` 接口新增可选 `session_id` 以及对短名单/否决项的更新动作（pin / reject）。
- 明确了领域边界：自动批探索产 `board`，人机步进产 `DesignSession`，二者最终产出均可汇入 `Shortlist` 进入合成审查与 DFT 验真。
