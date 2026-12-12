---
name: tm-homo
description: 用二次微调的 Transformer-M head 预测分子 HOMO（eV）。给一个 SMILES，先建 3D 构象，再前向，再反标准化。触发词：HOMO、HOMO 预测、TM-HOMO、Transformer-M、能级预测。
version: 0.2.0
---

# tm-homo

## 一句话

SMILES →（3D 构象）→ Transformer-M → CLS → ×std + mean → **HOMO (eV)**。

## 接口

```python
homo(smiles, n_conformers=1)  -> (eV | None, reason | None)
samples(smiles, n_conformers=5) -> [eV, ...]      # 每构象一个，用来看不确定度
env_info()                    -> dict             # rdkit/torch 版本，必须跟着结果存
```

`reason`：`UNPARSABLE` / `NO_CONFORMER` / `TOO_MANY_ATOMS` / `MODEL_UNAVAILABLE` / `INFERENCE_FAILED`

## 用法

```bash
python tm_homo.py                                          # 自检：5 个取代基系列 + 坏输入
python tm_homo.py "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"       # -> -5.45
```

```python
from tm_homo import homo, samples
homo("c1ccccc1")            # 4PACz 型 -> -5.45
samples("c1ccccc1", 5)      # 多构象，估不确定度
```

## 精度（188 条自有 DFT）

| 指标 | 值 |
|---|---|
| **MAE** | **0.050 eV** |
| RMSE | 0.077 |
| bias | −0.022 |
| **R²** | **0.942** |
| Pearson / Spearman | 0.974 / 0.965 |
| max | 0.383 |

对照：留出验证（36 条，按族分层）MAE 0.104。这 188 条基本是训练集内，所以 0.050 是**拟合口径**；
对外报泛化应该用 0.104。

## 为什么默认 1 个构象

微调时用的是**单个 ETKDG(seed=42)** 构象，所以推理也必须用同一个种子。
实测 5 构象平均反而变差（MAE 0.050 → 0.056）——多构象把训练时没见过的几何也掺进来了。
要估不确定度就显式传 `n_conformers=5`，但别拿均值当主结果。

## 怎么装起来的（三处必须对上，否则静默错）

1. **源码不是合法包名。** 目录叫 `Transformer-M`（带连字符），`import` 不了。
   做法：手工造一个 `TransformerM` 父包，`__path__` 指向同一目录，
   这样**不会执行它的 `__init__.py`**（那个会连带 import `criterions`，需要完整 fairseq）。
2. **必须用 `TransformerMQM9`，不是 `TransformerM`。** 依据：`build_model` 里写着
   `if args.load_qm9: TransformerMQM9 else TransformerM`，而训练 cfg 是 `load_qm9=True`。
3. **建模参数必须从 checkpoint 的 `cfg.model` 抄，不能凭默认值猜。**
   `strict` 加载只校验**形状**，不校验**行为**。两个参数会静默改变输出：

   | 参数 | checkpoint 真值 | 写错会怎样 |
   |---|---|---|
   | **`activation_fn`** | **`relu`** | 写成 `gelu`：参数形状一样、strict 过、**4PACz 偏 0.44 eV、188 条 MAE 0.21** |
   | `mode_prob` | `0.2,0.2,0.6` | 影响 2D/3D 混合策略 |
   | `apply_init` | `False` | 只影响初始化（加载权重后无影响） |

   这就是本 skill 踩过的大坑：曾经因为 `gelu`，得出过「方向反了」「跨度不够」「环境差 0.4 eV」
   一堆错误结论——**实际全是这一个拼写错误**。

4. **权重 key 多一层 `encoder.`**（存的是 wrapper 的 state_dict），载入前要剥掉。

另外：`predict_tm_homo_local.py`（同项目里那个）**是语法错误文件**，从没跑通过，别当参考。

## 各版本对照（188 条，同一批构象）

| 模型 | MAE | R² | Pearson |
|---|---|---|---|
| PCQ400k 40ep（未微调） | 0.625 | −3.77 | −0.40 |
| SAM-domain v1 40ep（一次微调） | 0.345 | −0.67 | +0.43 |
| v2 simple / aligned 8ep / aligned 40ep | 0.731 / 0.676 / 0.540 | 全负 | 0.14 / −0.05 / −0.25 |
| **FT head（二次微调，本 skill）** | **0.050** | **0.942** | **0.974** |

⇒ 只有这一版可用。v2 系列比一次微调还差，那条路放弃。

## 依赖

- `conformer3d`（同工作区 `skills/conformer3d`）
- 本地源码 `Perovskite_SAMs_Research/03_mol_generate/TM_src` + `tm_local/fairseq_shim`
  （需确保使用已修复 `atom_output` 定义的 `TransformerMQM9.forward` 推理脚本版本）
- 权重 `scratch/fc1_stage/tm_homo_ft_head.pt`（184.7 MB，sha256 `dc44ce6a…`）
- `torch`、`rdkit`、`numpy`
- **不需要 ogb**：原子 9 维特征在本文件里自己算

路径可用环境变量覆盖：`PEROV_TM_SRC` / `PEROV_TM_SHIM` / `PEROV_TM_FT_HEAD`
