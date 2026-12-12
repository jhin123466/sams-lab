---
name: conformer3d
description: 从 SMILES 生成 3D 构象——ETKDG+MMFF 快速版，或 GFN2-xTB 优化版（与 DFT 标签同一几何口径）。供 Transformer-M / MACE / 量子化学使用。触发词：3D构象、生成坐标、ETKDG、MMFF、xTB优化、GFN2、conformer、xyz。
version: 0.2.0
---

# conformer3d

## 一句话

3D 模型（Transformer-M、MACE）吃坐标不吃 SMILES。两个函数：快的一个（ETKDG）、准的一个（xTB）。

## 接口

```python
conformer(mol_or_smiles, seed=42, max_atoms=192, mmff_iters=500) -> (Mol | None, reason)
xtb_conformer(mol_or_smiles, seed=42, gfn=2, timeout=900)        -> (Mol | None, reason)
```

两个都返回**带显式氢、带一个 conformer** 的 Mol，原子顺序与 `AddHs` 后一致。
要 XYZ 就 `Chem.MolToXYZBlock(mol)`。

## 什么时候用哪个

| 下游 | 用哪个 | 理由 |
|---|---|---|
| `tm-homo`（HOMO） | 都行 | ETKDG 0.0559 vs xTB 0.0541 eV，几乎没差 |
| `dipole`（偶极） | **必须 xTB** | ETKDG **1.59 D** vs xTB **0.44 D**，差 3.6 倍 |
| 送 DFT / 送 xTB 单点 | xTB | 几何口径要统一 |

⇒ 既然偶极离不开 xTB，**整个流水线统一用 `xtb_conformer`** 最省事。

## 用法

```bash
python conformer3d.py          # 自检：4 个分子 + 种子生效 + xTB 通路
```

```python
from conformer3d import conformer, xtb_conformer
mol, why = conformer("c1ccccc1")                 # 快，~30 ms
mol, why = xtb_conformer("c1ccccc1")             # 准，~2 s（39 原子）
```

## xTB 协议（与 `xtb_opt_verify.py` 一致）

```
AddHs → ETKDGv3(randomSeed=42, useRandomCoords 兜底) → MMFF(maxIters=800)
      → 写 XYZ → `xtb mol.xyz --opt --gfn 2` → 读 xtbopt.xyz
```

**起始构象必须用 `ETKDGv3` 参数对象**，不能用 `EmbedMolecule(mol, randomSeed=)`——
两者种子传递路径不同，起始构象不一样，xTB 会落到另一个局部极小。
实测偶极会从 0.58 恶化到 0.84 D，单分子最差能差 2 D。

可执行文件查找顺序：`PEROV_XTB_BIN` 环境变量 → 系统 `PATH` 中的 `xtb`（建议安装 `xtb >= 6.7`）。
找不到返回 `XTB_UNAVAILABLE`（不会静默退回 ETKDG）。

## ⚠️ 本地 xTB 与训练用的 tblite 几何不完全等价

ft204 训练用的几何是 **tblite (ASE BFGS, fmax=0.02)** 算的；本地是 **xtb 6.7.1pre 二进制 (ANC 优化器)**。
两者起始构象相同但优化器不同，柔性分子可能落到不同局部极小：

| 几何来源 | 偶极 MAE（小样本） |
|---|---|
| 缓存 tblite 几何 | 0.58–0.72 D |
| 本地 xtb 二进制 | 0.84–1.24 D |

要严格复现 0.44 D，必须用 tblite（本机装不上，无 Windows wheel）。
本地 xTB 是「同一口径的近似」，够用但不完全等价。

## 已知坑

- 不加显式氢 `EmbedMolecule` 也能跑，但 3D 模型会缺氢位置 → 必须 `AddHs`
- `max_atoms=192` 是 Transformer-M 的 `max_nodes` 限制（加氢后计数）；给 MACE 用传 `max_atoms=0`
- `MMFFOptimizeMolecule` 对少数含金属/异常价态的分子会抛异常；这里吞掉、保留 ETKDG 构象
- Windows 上 xTB 的 stdout 是 GBK，`subprocess` 要用 `capture_output` 读 bytes 再 `decode("utf-8","replace")`

## 依赖

`rdkit`；`xtb_conformer` 另需 xTB 可执行文件（6.7.1pre Windows 版已验证）。
