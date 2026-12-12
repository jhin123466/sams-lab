---
name: mol-logp
description: Compute RDKit Wildman-Crippen LogP for SAM molecules as a wettability (hydrophilicity/hydrophobicity) proxy.
---

# mol-logp

计算分子的 Wildman-Crippen `LogP`，作为钙钛矿前驱体溶液在 SAM 层表面**浸润性**的快速代理指标。

## 接口

```python
from mol_logp import logp
val, reason = logp(smiles)   # -> (float | None, str | None)
```

## 经验参考

- `logP` 越低（通常 `2.0–4.5`），极性/亲水性相对更强，通常有利于极性钙钛矿前驱体溶液（DMF/DMSO）铺展浸润；
- `logP` 过高（如 `> 6.5`，多芳环或长烷基/多卤代），表面更疏水，需结合锚定基团密度与器件工艺权衡。
