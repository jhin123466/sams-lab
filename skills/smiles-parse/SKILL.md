---
name: smiles-parse
description: 分层解析 SMILES 并给出失败在哪一层（语法/价键/Kekulé/芳香性）。当需要判断一批 SMILES 能不能用、或者某个分子为什么解析失败时使用。触发词：SMILES 解析、解析失败原因、分子合法性检查、canonical SMILES、分子式。
version: 0.1.0
---

# smiles-parse

## 一句话

`MolFromSmiles()` 把三种错糊成一个 `None`。这个 skill 先 `sanitize=False` 拿到语法级结构，
再逐个 sanitize 步骤跑，**哪一步抛就报哪一步**。

## 触发条件

- 一批 SMILES 进流水线之前，要知道失败率和失败类型
- 某个分子被拒，要区分「写法错」「价键不合法」「芳香环化不了」
- 需要 canonical SMILES 做去重键
- 需要分子式

## 接口（3 个纯函数，都返回 `(值, 原因)`）

```python
parse(smiles)      -> (Mol | None, reason | None)
canonical(smiles)  -> (str | None, reason | None)
formula(smiles)    -> (str | None, reason | None)
```

`reason` 取值与含义见模块里的 `REASONS` 字典：`EMPTY` / `SYNTAX` / `SYNTAX_RING` /
`CLEANUP` / `VALENCE` / `SYMMRINGS` / `KEKULIZE` / `RADICALS` / `AROMATICITY` /
`CONJUGATION` / `HYBRIDIZATION` / `WRITE` / `FORMULA`。原因名就是 RDKit 的 sanitize
阶段名，不需要二次翻译。

## 用法

```bash
cd skills/smiles-parse
python smiles_parse.py                    # 自检：10 个 case
python smiles_parse.py pool.csv           # 整池：输出 reason 分布
```

```python
from smiles_parse import parse
mol, why = parse("c1cccc1")      # (None, "KEKULIZE")
```

## 固定策略（故意不给参数开关）

| 设置 | 值 | 为什么 |
|---|---|---|
| `sanitize` | False | 分层跑才能定位失败步骤 |
| `removeHs` | False | 不让 RDKit 悄悄丢原子 |
| `parseName` | False | 否则「第一个空格之后」会被当分子名静默截断 |
| `allowCXSMILES` | False | CX 坐标/别名会被 `MolToSmiles` 静默丢掉，不如直接拒 |

## 已知坑

- `Chem.MolFromSmiles("")` 返回**空分子不是 None** → 必须另判 `GetNumAtoms() == 0`
- `rdBase.CaptureErrorLog().messages` 返回的是**字符串不是列表**，当 list 去 join 会把每个字符拆开
- `Chem.MolFromSmiles` **只有** `sanitize` / `replacements` 两个关键字；`allowCXSMILES` /
  `parseName` / `removeHs` 必须走 `SmilesParserParams`（关键字名必须是 `params`）；
  `strictParsing` 在 SMILES 侧根本不存在
- `canonical` 只是**同一 RDKit 版本内**的标识，跨版本会变，不能当分子身份

## 依赖

`rdkit`（实测 2026.03.2）。无项目内其它依赖。
