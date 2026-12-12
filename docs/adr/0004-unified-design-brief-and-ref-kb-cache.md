---
status: accepted
---

# 三条设计路线统一收口到 DesignBrief，并为 269 文献库建立独立自算只读缓存

`quick_design`、`explore_sams`、`stepwise_design` 全部统一接收同一份 `DesignBrief` 并复用 `score.py` 的同一套 `fitness` 计算逻辑；同时对 269 分子只读文献库离线跑一遍本系统的 `TM-HOMO 821`、`logP`、`SA` 与 xTB 轴向偶极并存为独立只读缓存，使快速检索既能严格隔离原始文献杂口径 HOMO，又能按统一物理尺度精准命中目标分子。此前 `explore_sams` 忽略第 0 步输入写死 `goal_start.json`，`quick_design` 对文献库完全不按能级/浸润性排序，导致同一需求在不同路线表现割裂。

## Considered Options

- **文献库仅按母核与器件 PCE 排序**：实现更轻，但当用户给定特定 VBM（如宽带隙钙钛矿深 VBM）时无法从文献库筛出能级匹配的起点分子。
- **直接使用文献原表里的 HOMO/LUMO 排序**：文献各自泛函/基组/UPS 口径差异可达 0.5 eV 以上，会误导快速设计选型。

## Consequences

- `nodes_molecules.csv` 保持原样只读，严禁被修改或导入 `janus-generate` 种子池；离线自算缓存存放在独立只读缓存文件（如 `campaign/cache/ref_kb_self_scored.json`）。
- 后续调整打分函数时，只需改 `score.py` 一处即可同步覆盖三条路线。
