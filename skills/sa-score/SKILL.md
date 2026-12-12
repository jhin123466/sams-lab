---
name: sa-score
description: 算一个分子的合成可及性 SA 分数（1 易 .. 10 难）。给一个 SMILES 或 RDKit Mol，直接返回一个数。触发词：SA、SA score、合成可及性、sascorer、能不能合成。
version: 0.1.0
---

# sa-score

## 一句话

给一个分子，出一个数。`1` = 容易合成，`10` = 很难。

## 接口

```python
sa(smiles_or_mol) -> (score | None, reason | None)
```

- 接受 SMILES 字符串，也接受 `rdkit.Chem.Mol`
- 分数保留 2 位小数
- 失败时 `(None, reason)`，`reason` ∈ `UNPARSABLE` / `COMPUTE_FAILED`

## 用法

```bash
python sa_score.py "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"     # -> 2.14
python sa_score.py "CCO"                                   # -> 1.98
python sa_score.py                                         # 自检：6 个分子
```

```python
from sa_score import sa
sa("CCO")                       # (1.98, None)
sa("not_a_smiles")              # (None, 'UNPARSABLE')
```

## 唯一需要注意的一件事

**必须在去掉显式氢之后算。** sascorer 按原子数加惩罚，显式氢不是真实重原子，含氢会虚高约 3 倍。
这个项目里因为这个坑，fitness 曾经一整轮恒为 0，而且藏了三处。

去氢写在函数内部了，调用方不用记得。实测：

```
重原子分子  (2.14, None)
加氢分子    (2.14, None)
SMILES      (2.14, None)
```

## 实测参考值

| 分子 | SA |
|---|---|
| benzene | 1.00 |
| ethanol | 1.98 |
| 4PACz 型（咔唑 + 丁基膦酸） | 2.14 |
| 双叔丁基咔唑 + 丁基膦酸 | 2.60 |
| 双咔唑（N-链里套一个核） | 2.91 |

## 依赖

`rdkit`（`RDConfig.RDContribDir/SA_Score` 里的 `sascorer`）。无项目内其它依赖。
