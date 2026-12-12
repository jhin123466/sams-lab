---
name: split-core
description: 把 SAM 分子拆成「注册核 + N-链 + 环取代基」，并保证能原样装回去（split→join 往返）。用于新生成分子之后的批量拆解、建候选池、按位点/片段筛选。触发词：拆核、拆分分子、拆取代基、候选池、roundtrip、core/substituent 分解。
version: 0.1.0
---

# split-core

## 一句话

拆分本身不难，**拆完信息不丢**才是难点。验收标准只有一条：

```
join(split(m)) == m        对每一个分子成立
```

实测：8,555 个枚举分子 **100% 通过**，66 秒。

## 触发条件

- 新生成一批分子，要落成结构化候选池
- 要按「核 / 位点 / 链 / 取代基」筛分子，而不是对 SMILES 做字符串匹配
- 要找出「链里又套了一个核」的分子（governance 判 `multi_core` 的那批）
- 要把片段白名单与分子对齐（哪个片段被用过、用了多少）

## 接口（3 个纯函数）

```python
split(smiles) -> (parts | None, reason | None)
join(parts)   -> (smiles | None, reason | None)
same(a, b)    -> bool          # 两个 SMILES 是否同一分子
```

`parts` 结构：

```python
{
  "smiles":          "规范化 SMILES（removeHs=False）",
  "core":            "carbazole" | "benzofurocarbazole",
  "slots":           {"N": "[13CH3]CCCCP(=O)(O)O", "a4": "[13CH3]c1ccccc1"},
  "chain":           "*CCCCP(=O)(O)O",          # [13C] 换成 [*]，方便看
  "chain_has_core":  False,                     # 链里是否又套了一个注册核
  "ring_subs":       {"3/6": ["[13CH3]c1ccccc1"], "2/7": [...]},
  "n_ring_subs":     2,
  "sites":           ["2/7", "3/6"],
}
```

`reason`：`UNPARSABLE` / `NO_SPACE` / `NO_CORE` / `NOT_IN_SPACE` / `EMPTY_PARTS` / `JOIN_FAILED`。

## 用法

```bash
cd skills/split-core
python split_core.py                              # 自检：4 个 case（含一个反例）
python split_core.py pool.csv                     # 整池拆 + 建候选池
python split_core.py molecules_ranked.csv out.csv # 指定列名与输出
```

输入：CSV（自动认 `smiles` 或 `canonical_smiles` 列）或 SMILES 列表。
输出列：`smiles, ok, reason, core, n_ring_subs, chain_has_core, sites, chain, subs`

```python
from split_core import split, join, same
parts, why = split("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21")
back, _ = join(parts)
assert same(back, parts["smiles"])
```

## 槽位命名（沿用生成器约定）

| 槽位 | 含义 |
|---|---|
| `"N"` | 核氮原子上的支链 |
| `"a<idx>"` | **模板**原子 idx 上的环取代基 |

片段一律带 `[13CH3]` 标记，这是 janusfc 内部表示，直接对得上白名单。

## 已知坑

- **槽位索引属于模板原子空间，不是原分子原子空间。** 位点标签必须问模板：
  `space.templates[core].slot_label[slot]`。用 `_analyze(mol)["labels"]` 查会得到错标签
  （而且不影响往返，所以只靠 roundtrip 发现不了）。
- BFPCz 的位点是 `d2..d7`（拓扑距离），carbazole 是 `3/6` / `2/7` —— 两套命名不通用。
- `chain_has_core=True` 的分子不是拆坏了，是**本体就是两个核相连**；要剔除就在池子里筛这列。

## 依赖

`janusfc`（核注册表 / 模板 / 渲染）。同工作区默认在 `../../janus_fc_ga`，
或用环境变量 `PEROV_JANUSFC_ROOT` 指定。找不到时报 `NO_SPACE`，不会静默降级。
