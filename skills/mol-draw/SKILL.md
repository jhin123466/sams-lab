---
name: mol-draw
description: 把分子画成图——网格图、单分子图、SMARTS 高亮。用于快速目检一批生成结果、做候选池总览、检查某个子结构是否还在。触发词：画分子、分子网格、结构图、高亮子结构、molecule grid、draw、出图看分子。
version: 0.1.0
---

# mol-draw

## 一句话

只做「分子 → 图」，不做排版和统计。热图、拼版、标题属于报告层，不要塞进来。

## 触发条件

- 生成完一批分子，要目检（Top-N、抽样、某类取代基）
- 要确认某个 SMARTS 子结构还在（锚定基团、核、某个环）
- 要给报告出结构图（PNG 用于看，SVG/PDF 用于排版）

## 接口（2 个纯函数）

```python
grid(smiles_list, out, ncols=4, cell=(320, 260),
     legends=None, highlight_smarts=None) -> (path | None, reason | None)

one(smiles, out, cell=(600, 600),
    highlight_smarts=None) -> (path | None, reason | None)
```

- 输出格式由扩展名决定：`.png` / `.svg`
- `legends` 必须与 `smiles_list` 等长，**只支持 ASCII**
- `highlight_smarts` 命中的原子标红

## 用法

```bash
cd skills/mol-draw
python draw_mols.py [输出目录]        # 自检：单分子 png/svg、网格、空输入、坏 SMILES
```

```python
from draw_mols import grid, one
grid(pool[:24], "top24.png", ncols=6, cell=(330, 250),
     legends=[f"#{i}" for i in range(24)],
     highlight_smarts="[PX4](=O)([OX2H])[OX2H]")
one("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21", "mol.svg", highlight_smarts="c1ccccc1")
```

## 部分失败怎么报

`grid` 遇到解析失败的分子会**跳过并写进 reason**：`PARTIAL:<跳过数>/<总数>`。
不静默吞——静默跳过的图和正常的图看起来一样，但意思全变了。
全部失败返回 `(None, "NO_MOLECULES")`；`one` 失败返回 `(None, "UNPARSABLE")`。

## 已知坑

- **图注只支持 ASCII。** RDKit 的 PIL 出图用内置字体，中文会变方框。
  要中文标题就在 matplotlib 里加，不要走 legend。
- 分子画得挤就调大 `cell`；`cell` 同时接受单个数字或 `(w, h)`。
- `MolsToGridImage` 的 `highlightAtomLists` 长度必须与分子数一致（跳过分子后会错位），
  这一点已在函数内部对齐。
- SVG 走 `MolDraw2DSVG`，PNG 走 `MolDraw2DCairo`——不是同一个后端，字号缩放会略有差别。

## 依赖

`rdkit`（实测 2026.03.2）。无项目内其它依赖。
