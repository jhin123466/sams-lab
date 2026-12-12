---
name: dipole
description: 用二次微调的 MACE 模型预测分子偶极（Debye）。给 SMILES 或给定 3D 几何，返回一个数。触发词：偶极、dipole、偶极矩、MACE 偶极、Debye。
version: 0.1.0
---

# dipole

## 一句话

SMILES →（3D 构象）→ ase.Atoms → MACE → **偶极（D）**。

## 接口

```python
dipole(mol_or_smiles, geom=None, seed=42) -> (D | None, reason | None)
env_info()                                -> dict
```

- `geom=None`：自己建 ETKDG+MMFF 构象（快，**但只当定性**）
- `geom=(symbols, positions)` 或带 conformer 的 Mol：用给定几何（**要数值就必须传**）

`reason`：`UNPARSABLE` / `NO_CONFORMER` / `UNSUPPORTED_ELEMENT` / `BAD_GEOMETRY` /
`MODEL_UNAVAILABLE` / `INFERENCE_FAILED`

## 用法

```bash
python dipole.py                                       # 自检：4 个分子 + 元素闸门
python dipole.py "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"    # -> 3.706
```

```python
from dipole import dipole
dipole("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21")                    # ETKDG 构象
dipole(smi, geom=(["C", "H", ...], [[x,y,z], ...]))            # 给定几何
```

## ⚠️ 几何决定一切（实测，58 条抽样）

| 几何 | MAE | RMSE | bias | R² | Pearson | Spearman |
|---|---|---|---|---|---|---|
| ETKDG+MMFF | **1.585** | 2.015 | −1.442 | −0.214 | 0.657 | 0.617 |
| **xTB 优化** | **0.443** | 0.674 | **+0.001** | **0.864** | **0.931** | 0.887 |

**差 3.6 倍。** ft204 是在 xTB 几何上训的（`build_ft204_data.py` 里就是 `xtb_geoms_user/u%03d_xtb.json`），
拿 ETKDG 构象去问它，等于问它没学过的东西——而且误差是**系统性低估**（bias −1.44）。

⇒ 要数值就先把几何过一遍 xTB：`conformer3d.xtb_conformer(smi)`。

⚠️ 但注意：本地 xTB 二进制（ANC 优化器）与训练用的 tblite（ASE BFGS fmax=0.02）
**不是同一批构象**——柔性分子会落到不同局部极小。小样本实测本地 xTB 几何 0.84–1.24 D，
比缓存的 tblite 几何（0.58–0.72 D）差。要严格复现 0.44 必须用 tblite（本机装不上）。
本地 xTB 是「同一口径的近似」，**别再报 0.44 这个数**，要报就报你自己那一批。

## 三个坑

1. **`atoms.get_potential_energy()` 返回的是偶极，单位 D，不是 eV。**
   训练时用 `energy_key=dipole_mag` 把偶极塞进了能量位，接口没改名。读出来别再换算。
2. **MACE 词表只有 10 种元素**：H C N O F P S Cl Br I。含 Si/Se 等直接 `UNSUPPORTED_ELEMENT`
   （不是模型错，是词表没有）。
3. **原子重叠要拦**：最小间距 < 0.70 Å 直接 `BAD_GEOMETRY`，否则 MACE 会给出非物理的值。

## 适用域很窄

ft204 的真值只覆盖 4 个族：咔唑-PA 主体 106 / 芳胺-咔唑 40 / 稠环 23 / 拓展 19。
预测这 4 族近邻可靠（域内 0.44 D）；跳到别的化学空间会退化成一次微调的水平（~1.7 D）。

自检里的苯给 1.623 D（真值 0）不是 bug，是**出域**——苯不在训练集里。

## 速度

CPU 约 **5 s/分子**（这台机器的 GTX 1060 是 sm_61，装不上 CUDA，只能 CPU）。
188 条约 16 分钟。有可用 GPU 的机器设 `PEROV_MACE_DEVICE=cuda`。

## 依赖

- `mace-torch`（实测 0.3.16）、`ase`、`rdkit`、`numpy`
- 权重 `deliverables/dipole_weights_20261209/ours/samdomain_dipole_ft204.model`
  （53 MB，sha256 `94b75a6d…`，**训练目录原件**）
- 可选：`conformer3d`（同工作区），`geom=None` 时用它建构象

⚠️ 仅使用经过 `B3LYP/def2-SVP` 统一口径校验的权重文件（通过 `PEROV_MACE_MODEL` 指定），不要混用不同训练批次的旧权重。
路径可用 `PEROV_MACE_FT204` 覆盖。
