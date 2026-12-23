# SAMs Lab — 钙钛矿 SAM 自主发现 Agent 架构与使用指南（v3.5）

> 本文档与代码库完全同步，统一领域术语见根目录 [CONTEXT.md](../CONTEXT.md)，全部 11 项架构决策记录见 [docs/adr/](../docs/adr/)。

---

## 1. 系统定位与架构总览

**SAMs Lab** 是一套面向钙钛矿太阳能电池自组装单分子层（SAM）空穴传输材料的人机协同发现系统，实现「物理指标驱动检索 → 多核定向生成 → 真 DFT / 代理口径透明标注 → 逆合成推断 → 实验表与 3D 构象导出」的一体化闭环。

- **独立交互前端（`frontend/`）**：React 19 + TypeScript + Vite + Tailwind CSS 单页应用，由 FastAPI 单端口（`http://127.0.0.1:8000`）托管。提供流式思考过程折叠展示、实时 SSE 阶段进度条（`tool_progress` + 10 秒心跳保活）、**物理指标视图**（2D 结构图 + **3Dmol.js 交互式 GFN2-xTB 3D 构象弹窗** + 能级对齐标尺 + 红绿达标状态 + **DFT 真值 / 代理预测** 口径徽章）、19 核交互式选核抽屉、钦点 Shortlist（支持 CSV / 3D SDF / Markdown 导出）、多历史对话管理、分子卡片一键「微调」与「DFT 验真」，以及默认标准 OpenAI 兼容协议（DeepSeek 官方 `deepseek-chat`/`deepseek-reasoner`、OpenAI、OpenRouter、vLLM 等）与可选 Ollama 的自由模型配置与探测。
- **科研工具后端（`campaign/agent_server.py` + `campaign/chat_runtime.py`）**：FastAPI 服务与流式 Function Calling 引擎，三条设计路线共享同一份结构化 `DesignBrief`（[ADR-0004](../docs/adr/0004-unified-design-brief-and-ref-kb-cache.md)），并由 `campaign/dft_truth.py` 统一把关「已有库/母核真 DFT 优先、新生成分子代理预测」的口径边界。
- **物理计算与可移植 Skill 层（`skills/`）**：
  - 电子结构代理：`tm-homo`（基于 821 条 `B3LYP/def2-SVP` 二次微调的 Transformer-M，自动优先 GPU 推理、输入 `ETKDG(seed=42)` 3D 构象；`val MAE = 0.094 eV`，全库回测 `MAE = 0.035 eV, r = 0.989`）。
  - 分子偶极代理：`dipole`（基于 `GFN2-xTB` 平衡几何的 `MACE-MDP s2` 矢量头偶极模型，整分子筛选取 `||vec_D||`，VAL151 MAE = 0.053 D（家族分层同分布内插）/ 严格 OOD17 MAE = 0.039 D；旧标量 `ft821` 0.771 D 保留为 `PEROV_MACE_MODEL` 回退，[ADR-0011](../docs/adr/0011-mace-mdp-vector-dipole.md)）。
  - 3D 构象、量子化学与器件物理：`conformer3d`（6 线程并行 `GFN2-xTB` + SDF 缓存）、`pyscf-dft`（跨平台本机快速真 DFT 单点 `RI-B3LYP(b3lypg)/def2-SVP @ GFN2-xTB`，算完自动回流真值库）、`device-physics`（分子 → 器件多尺度物理引擎：1B 纯 Python 1D Scharfetter–Gummel PDD 偏微分方程 + `ITO / ITO/NiOx / FTO` 衬底预设 + 独立界面诊断徽章 + 单实验室 3 参 LOSO 标定）、`mol-logp`（Wildman-Crippen `logP`）、`sa-score`（RDKit SA）、`mol-draw`、`smiles-parse`、`split-core`、`janus-generate`。

---

## 2. 物理口径与真值边界（核心纪律）

### 2.1 设计任务书（DesignBrief）
三条设计路线共享同一份任务书（支持前端 `0.01 eV` 精度实时微调）：

1. **钙钛矿 VBM（`perovskite_vbm`, eV）**：唯一能级外部入口，紧对齐窗口 `[VBM + 0.01, VBM + 0.10] eV`（[ADR-0001](../docs/adr/0001-asymmetric-vbm-alignment.md)）。排序严格执行 **HOMO 先中再谈其他** 的分层机制：HOMO 命中窗口的分子恒排在未命中分子之前，深于 `VBM + 0.01 eV` 立即标记 **势垒风险**。
2. **分子偶极窗（`dipole_window`, D）**：默认 `2.0–4.0 D`，采用 `GFN2-xTB` 平衡几何上的 `MACE-MDP s2` 矢量偶极模长 `||vec_D||`（[ADR-0011](../docs/adr/0011-mace-mdp-vector-dipole.md)，取代 ADR-0009；不做气相轴向投影；旧标量 `ft821` 仅作回退）。
3. **浸润性窗口（`logP`）**：默认 `2.0–4.5` 双边窗口，兼顾钙钛矿前驱液铺展与醇类成膜稳定性（[ADR-0003](../docs/adr/0003-logp-wettability-window-in-fitness.md)）。
4. **锚定与合成门槛**：锚定基团严格限定膦酸（`-P(=O)(O)O`）或羧酸（`-C(=O)O`），快速合成门槛 `SA <= 2.5`。

### 2.2 真 DFT 与代理预测的分界线（`campaign/dft_truth.py`）
- **真 DFT 真值（绿色 `DFT 真值` 徽章）**：19 个母核基准 + 821 DFT 库 + 269 文献库中已实算条目（均统一为 `B3LYP/def2-SVP @ GFN2-xTB`），任意工具命中 Canonical SMILES 即直接返回真 DFT 的 HOMO 与偶极，并关闭代理模型 OOD 警报。支持对 `campaign/data/ref_kb_dft_269.json` 按修改时间热重载。
- **代理模型预测（灰标 `代理预测` 徽章）**：仅在步进/完整探索中生成的新分子，或文献库中尚未完成 DFT 补算的条目使用代理模型（`tm-homo` + `MACE-MDP` 矢量偶极，旧 `ft821` 仅兼容回退），对 `SO2Me / CF3 / CN / N` 等外域高偏差族自动提示 `OOD` 警示以建议 `B3LYP/def2-SVP` 验真。
- **物理指标视图（[ADR-0008](../docs/adr/0008-prune-non-robust-heuristics-and-unify-presentation.md)）**：面向用户彻底隐藏黑盒 `fitness` 小数、`weakest`、`pool_size` 与杂口径原始文献 HOMO/LUMO。

---

## 3. 三条显式设计路线

| 路线 | 后端工具 | 适用场景 | 核心流程 |
|---|---|---|---|
| **① 快速设计** | `POST /tools/quick_design` | 秒级检索现成或微调候选 | 统一按 `DesignBrief` 检索 **269 只读文献库**（优先命中真 DFT，绝不混入原始杂口径文献能级）与 **821 真 DFT 库**，输出带器件数/PCE 对照与口径徽章的候选卡片 |
| **② 完整探索** | `POST /tools/explore_sams` | 19 核空间三段物理漏斗寻优 | **漏斗 1**：按 19 核真 DFT 基准自动锁定 VBM 可达 Top 6 母核（保底含抗聚集核，跳过严重偏离核）；**漏斗 2**：纯 RDKit 廉价预筛 `SA / logP / 锚定 / 禁非芳香 C=C`；**漏斗 3**：对聚焦后的 ~30 个高潜力候选跑 6 线程 xTB + GPU 精算，全池落盘且仅回传精简 Top 4 摘要防上下文超限 |
| **③ 步进协同设计** | `GET /tools/list_core_benchmarks` → `POST /tools/stepwise_design` | **由人选核、小步精修** | 先展示 **19 核全量 `B3LYP/def2-SVP` 真 DFT 基准表与缩略图**，由研究者自选母核、烷基链长（`2C/3C/4C/6C`）与取代模式（`symmetric` / `mono` / `asymmetric`），支持 `strict_subs=True` 纯位点扫描，由 `DesignSession`（[ADR-0005](../docs/adr/0005-stateful-stepwise-design-session.md)）跨轮去重并沉淀 `Shortlist` |
| **④ 文献机理问答** | `POST /tools/search_mechanism_kb` | **界面/锚定/抗聚集机理解释** | 纯本地三通道混合检索（`char_wb` TF-IDF + 化学感知稀疏 CSR BM25 + 实体/DOI 精确倒排），毫秒级（中位 `7.55 ms`）检索 **439 篇文献 / 2,766 条机理**（64 题实测 `hit@1 = 0.641, hit@5 = 0.922, MRR@10 = 0.761`），输出带 DOI、依据类型与英文原文 Quote 的证据卡片 |

---

## 4. 19 类母核真 DFT 基准库（`B3LYP/def2-SVP @ GFN2-xTB`）

全部 19 个可用母核均已完成统一 `B3LYP/def2-SVP` 实算（`campaign/data/core_dft_benchmarks.json`，零缺失项），覆盖经典平面并环、折角异构并环（如正牌 `[c,g]` 4PADCB 核、单侧菲并 `[a,c]` A-4PADCB 核、折角 `[3,2-c]` 苯并呋喃/噻吩/吲哚并咔唑）以及 3D 螺环/蝶形抗聚集核：

| 母核 (`core`) | 中文名 | 构型类别 | HOMO (eV) | LUMO (eV) | Gap (eV) | 偶极 (D) | 裸核 SA |
|---|---|---|---:|---:|---:|---:|---:|
| `carbazole` | 咔唑 | 平面并环 | -5.691 | -0.877 | 4.814 | 1.75 | 1.47 |
| `benzofurocarbazole` | 苯并呋喃并[3,2-b]咔唑 (线性 BFPCz) | 线性并环 | -5.569 | -1.413 | 4.156 | 2.37 | 2.02 |
| `benzothieno_32c_carbazole` | 苯并噻吩并[3,2-c]咔唑 (折角) | 折角非对称并环 | -5.565 | -1.028 | 4.537 | 2.45 | 2.10 |
| `dibenzocarbazole` | 二苯并[a,i]咔唑 (N-邻位双并环) | N-邻位双并环 | -5.542 | -1.092 | 4.450 | 1.42 | 1.91 |
| `benzofuro_32c_carbazole` | 苯并呋喃并[3,2-c]咔唑 (折角 BFPCz) | 折角非对称并环 | -5.518 | -1.011 | 4.507 | 2.39 | 2.06 |
| `benzocarbazole_c` | 苯并[c]咔唑 (远 N 并环) | 远 N 折角并环 | -5.501 | -1.272 | 4.229 | 2.12 | 1.73 |
| `benzocarbazole` | 苯并[a]咔唑 (N-邻位并环) | N-邻位并环 | -5.460 | -1.090 | 4.370 | 1.61 | 1.74 |
| `asym_dibenzocarbazole` | 二苯并[a,g]咔唑 (跨侧非对称) | 跨侧非对称并环 | -5.429 | -1.265 | 4.165 | 1.93 | 1.96 |
| `dibenzocarbazole_ac` | 二苯并[a,c]咔唑 (正牌 A-4PADCB 核) | 单侧菲并非对称 | -5.425 | -1.246 | 4.180 | 1.97 | 1.86 |
| `benzothienocarbazole` | 苯并噻吩并[3,2-b]咔唑 (线性) | 线性并环 | -5.414 | -1.422 | 3.992 | 2.40 | 2.10 |
| `indolo_32c_carbazole` | 吲哚并[3,2-c]咔唑 (折角非对称) | 折角非对称并环 | -5.330 | -0.900 | 4.430 | 1.91 | 2.04 |
| `dibenzocarbazole_cg` | 二苯并[c,g]咔唑 (正牌 4PADCB 核) | 远 N 螺旋双并环 | -5.318 | -1.370 | 3.948 | 2.46 | 1.89 |
| `dithienopyrrole` | 二噻吩并吡咯 | 平面并环 | -5.268 | -0.670 | 4.599 | 2.85 | 2.80 |
| `spiro_acridine` | 螺[吖啶-9,9'-芴] (3D 螺环核) | 3D 螺环非平面 | -5.191 | -0.986 | 4.205 | 1.24 | 2.39 |
| `iminodibenzyl` | 亚氨基二苄 (七元环蝶形核) | 蝶形非平面 | -5.163 | -0.288 | 4.875 | 0.51 | 1.80 |
| `indolocarbazole` | 吲哚并[3,2-b]咔唑 (线性) | 线性并环 | -5.133 | -1.218 | 3.914 | 0.00 | 1.96 |
| `dimethylacridine` | 9,9-二甲基吖啶 | 空间位阻杂环 | -5.094 | -0.302 | 4.792 | 0.86 | 2.01 |
| `phenoxazine` | 吩噁嗪 | 微弯杂环 | -4.905 | -0.456 | 4.449 | 1.95 | 1.87 |
| `phenothiazine` | 吩噻嗪 | 微弯杂环 | -4.803 | -0.654 | 4.148 | 2.02 | 1.94 |

---

## 5. 合成可行性评估与实验交付

- **轻量显式分子图拓扑 + 大模型逆合成推断（[ADR-0010](../docs/adr/0010-graph-topology-llm-synthesis-demo.md)）**：`POST /tools/check_synthesizability` 自动提取 RDKit SA（阈值 `<= 2.5`）、空间位阻/非对称/裸卤素/硫醚风险标、SAM 常规 N-烷基化与 Suzuki 偶联线索，并将显式分子拓扑图传给推理大模型输出 2–4 步关键断键路线。
- **Shortlist 一键交付（`POST /tools/export_shortlist`）**：支持一键导出 UTF-8-SIG 实验对比表（`sams_shortlist.csv`）、附带 `GFN2-xTB` 3D 坐标与物理属性 SD 标签的结构文件（`sams_shortlist_3d.sdf`，可直接导入 GaussView / Multiwfn / Materials Studio）以及 Markdown 汇报表格。

---

## 6. 核心 API 与启动命令

### API 端点一览（`campaign/agent_server.py`）
- `GET /`：托管 SAMs Lab 独立前端（`frontend/dist`）。
- `GET /health`：服务状态、19 核清单与真 DFT 真值覆盖统计。
- `GET /api/models`、`POST /api/models/discover`、`POST /api/chat/stream`：标准 OpenAI 兼容（含 DeepSeek 官方 `deepseek-reasoner` 多轮 `reasoning_content` 完整回传、裸域名自动补 `/v1`、同域 Key 隔离）与 Ollama 多模型配置、自动探测模型列表、SSE 流式推理、实时 `tool_progress` 阶段推送与多轮工具调用。
- `GET /tools/list_core_benchmarks`、`POST /tools/quick_design`、`POST /tools/explore_sams`、`POST /tools/stepwise_design`：三条核心设计路线。
- `POST /tools/score_smiles`、`POST /tools/run_fast_dft`（本机 PySCF `RI-B3LYP/def2-SVP` 即时验真并自动回流真值库）、`POST /tools/predict_device_pv`（分子 → 器件多尺度物理评估：1B 1D-PDD PDE + `ITO/NiOx` 衬底模式 + 3 项独立诊断徽章 + 单实验室 3 参 LOSO 标定）、`POST /tools/mol_3d`（GFN2-xTB 3D 平衡构象 SDF 接口，供前端 `3Dmol.js` 弹窗渲染）、`POST /tools/check_synthesizability`、`POST /tools/export_shortlist`、`POST /tools/update_shortlist`、`POST /tools/search_ref_kb`、`POST /tools/search_mechanism_kb`、`POST /tools/draw_molecules`。

### 本地启动与验证

```bash
# 1. 启动 SAMs Lab 后端与独立前端（浏览器打开 http://127.0.0.1:8000）
python campaign/agent_server.py

# 2. 重新构建前端（修改 frontend/src 后）
cd frontend && npm install && npm run build

# 3. 运行核心回归单测
python campaign/smoke/test_agent_fixes.py
```

---

## 7. 架构决策索引（ADR）

| ADR | 决策主题 | 当前状态 |
|---|---|---|
| [ADR-0001](../docs/adr/0001-asymmetric-vbm-alignment.md) | `perovskite_vbm` 唯一入口 + 紧对齐窗 `[VBM+0.01, VBM+0.10] eV` 与 HOMO 先中分层排序 | 已落地并验证 |
| [ADR-0002](../docs/adr/0002-signed-axial-dipole.md) | 有符号轴向偶极 `μ∥` | 已被 ADR-0009 取代（现行见 ADR-0011） |
| [ADR-0009](../docs/adr/0009-revert-dipole-to-scalar-mace-xtb.md) | 回退为 GFN2-xTB 标量 MACE `ft821` 偶极（2.0–4.0 D 窗） | 已被 ADR-0011 取代 |
| [ADR-0011](../docs/adr/0011-mace-mdp-vector-dipole.md) | 默认升级为 `MACE-MDP s2` 矢量头偶极（51.72 MB，SHA256 `9a17dbad0241c835`；VAL151 0.0534 D / 严格 OOD17 0.0387 D / 外部 n=109 0.1407 D；整分子模长窗与刚性头基轴向投影两套口径） | 已落地并验证 |
| [ADR-0003](../docs/adr/0003-logp-wettability-window-in-fitness.md) | `logP` 双边窗口 `[2.0, 4.5]` 纳入排序 | 已落地并验证 |
| [ADR-0004](../docs/adr/0004-unified-design-brief-and-ref-kb-cache.md) | 三路线统一 `DesignBrief` + 269 文献库真 DFT 优先隔离缓存 | 已落地并验证（**269/269 100% 统一 PySCF 真 DFT 全覆写**，总真值库 944 唯一分子） |
| [ADR-0005](../docs/adr/0005-stateful-stepwise-design-session.md) | 步进设计持久化 `DesignSession` + `Shortlist` + CSV/3D SDF 导出 | 已落地并验证 |
| [ADR-0006](../docs/adr/0006-tiered-substitution-modes-and-nonplanar-cores.md) | 三档取代模式 + `strict_subs` 纯位点扫描 + 19 类平面/折角/3D 母核 + 禁非芳香 `C=C` | 已落地并验证（19/19 真 DFT 补齐） |
| [ADR-0007](../docs/adr/0007-two-tier-retrosynthesis-for-shortlist.md) | 两层合成审查（外部逆合成树 API） | 已被 ADR-0010 取代 |
| [ADR-0010](../docs/adr/0010-graph-topology-llm-synthesis-demo.md) | 显式分子图拓扑 + 大模型简易逆合成推断（Demo 方案） | 已落地并验证 |
| [ADR-0008](../docs/adr/0008-prune-non-robust-heuristics-and-unify-presentation.md) | 裁撤经验扣分/杂口径原文献 HOMO/黑盒 fitness，建立统一真 DFT 优先视图 | 已落地并验证 |
