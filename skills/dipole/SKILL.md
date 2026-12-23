---
name: dipole
description: 用矢量头微调 MACE-MDP 模型预测分子偶极（模长 Debye + 3D 分量 μx/μy/μz）。兼容回退标量 ft821。触发词：偶极、dipole、偶极矩、偶极矢量、MACE 偶极、Debye。
version: 0.2.0
---

# dipole

## 一句话

SMILES / 3D 构象 → `ase.Atoms` → **`AtomicDielectricMACE` (`samdomain_dipole_mdp_s2_821.model`)** → **偶极模长（D）+ 3D 分量 `[μx, μy, μz]`（D）**。

## 公开接口

```python
dipole(mol_or_smiles, geom=None, seed=42) -> (D | None, reason | None)
dipole_vector(mol_or_smiles, geom=None, seed=42, include_atomic=False) -> (dict | None, reason | None)
dipole_batch(items, include_atomic=False, seed=42) -> list[(dict | None, reason | None)]
env_info() -> dict
model_tag() -> str   # "mdp821" | "ft821" | ...
```

- `geom=None`：自动建 ETKDG+MMFF 构象（仅作定性预览）。
- `geom=(symbols, positions)` 或带 conformer 的 `Chem.Mol`：**传入 GFN2-xTB 平衡几何**即可复现训练同源高精度。
- `include_atomic=True`：额外返回 `charges`（原子部分电荷）与 `atomic_dipoles_D`（原子偶极矢量）；**勿使用该微调权重的 `polarizability` 输出**（训练时极化率头冻结而 `products.1` 已面向偶极微调）。

`reason`：`UNPARSABLE` / `NO_CONFORMER` / `UNSUPPORTED_ELEMENT` / `BAD_GEOMETRY` / `MODEL_UNAVAILABLE` / `INFERENCE_FAILED`

## 精度对比（同一 `641/151` 切分，GFN2-xTB 几何）

> `641/151` 为按家族/（位点×族）分层的**同分布内插**切分，不是跨骨架泛化；正式组外口径见下表脚注的严格 OOD17 与外部零泄漏集。

| 模型 | 类型 | VAL151 MAE (D) | VAL151 r | 严格 OOD17 MAE (D) | cos 相似度 |
|---|---|---:|---:|---:|---:|
| `samdomain_dipole_ft821.model`（旧默认/回退） | 标量能量头 hack | `0.7710` | `0.8665` | `0.6580` | — |
| **`samdomain_dipole_mdp_s2_821.model`（现默认）** | **`AtomicDielectricMACE` 矢量头** | **`0.0534`** | **`0.9993`** | **`0.0387`** | **`+0.9997`** |

- 严格 OOD17（n=17，B/D/E 未见核）：原 OOD18（n=18，0.0369 D）复算发现 1 条训练重叠 `C0_Me_Me-4PACz`，已剔除，正式口径为 n=17 / MAE `0.0387 D` / r `0.9995` / Spearman `1.0000` / cos `+0.99969`。
- 外部零泄漏中性集（n=109，严格剔除 `TRAIN_641`）：MAE `0.1407 D`（对比 `ft821` `1.2321 D`、`GFN2-xTB` `0.6626 D`）。
- 重难族显著提升：`5–7 D` 档 `1.442 → 0.059 D`，`CN` `1.360 → 0.088 D`，`SO2Me` `1.331 → 0.063 D`，`CF3` `1.220 → 0.025 D`。
- 符号与单位约定：`SIGN = +1`，内部 `out["dipole"] * 4.803204712570263` 直接输出 Debye（与 Gaussian 16 / PySCF 同一 $-\to +$ 方向约定）。

## 权重查找顺序（git worktree / 普通 clone 均可）

1. `PEROV_MACE_MODEL`（显式文件路径，相对路径回退到仓库根解析）；
2. `PEROV_MACE_MODEL_DIR`（目录环境变量）；
3. 当前仓库 `models/`；
4. 通过 `.git` / git common-dir 解析出的主仓库 `models/`。

## 一键回退

保留旧标量权重 `models/samdomain_dipole_ft821.model` 不删；如需回退：

```bash
PEROV_MACE_MODEL=models/samdomain_dipole_ft821.model
```

模块会自动识别旧 `MACE` 标量类并走 `MACECalculator.get_potential_energy()`。

## 速度（本地 RTX 3050 8 GB，`float32` 推理）

- 批量推理（`MAX_BATCH_SIZE = 8`）：**`28.6 ms/分子`**（与 A800 `float64` 最大偏差仅 **`7.3e-6 D`**）。
- 单分子交互调用（如 `mol_3d`）：**`96.7 ms/分子`**（比 `float64` 快 7×）；CPU 回退约 **`247 ms/分子`**。

## 硬限制

1. **词表仅 10 种元素**：`H C N O F P S Cl Br I`。含 `Si` / `Se` 返回 `UNSUPPORTED_ELEMENT`。
2. **原子重叠闸门**：最小间距 `< 0.70 Å` 返回 `BAD_GEOMETRY`。
3. **几何口径**：仅在 **GFN2-xTB 优化几何** 上验证为 `0.037–0.053 D`；ETKDG 几何仅供定性。
4. **整分子筛选口径（ADR-0011，取代 ADR-0009）**：整分子筛选仍用偶极模长 `||vec_D||` 落 `[2.0, 4.0] D` 窗，不在气相柔性锚定链上做轴向投影；`device-physics` 刚性头基另行使用轴向投影 `mu_head_par_mdp_v39_D`（默认 `SAMS_HEADGROUP_DIPOLE=mdp`），两套口径不可混用。
