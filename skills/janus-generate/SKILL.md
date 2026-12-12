---
name: janus-generate
description: 正向生成——固定核 × 白名单取代基的枚举（JANUS 的 P2 主线，纯 RDKit 无模型）。给学习源和种子，返回一批合法分子 SMILES。触发词：生成分子、JANUS、枚举、候选池、正向设计、generate。
version: 0.1.0
---

# janus-generate

## 一句话

**正向生成交给它，逆向审核交给 LLM。** 这里只做「按规则铺满空间」，不判断好坏。

## 接口

```python
whitelist(learn_source, extra_learn_source=None) -> (dict | None, reason)
pool(learn_source, extra_learn_source=None, seeds=(), mode="pairs",
     max_substituents=2, per_core_budget=None, limit=200000,
     apply_filter=True) -> (list[str] | None, reason)
```

`pool` 返回**去重后的 SMILES 列表**（按生成顺序，同参数两次完全一致）。

`reason`：`NO_JANUSFC` / `LEARN_SOURCE_MISSING` / `EMPTY_SPACE` / `BAD_MODE` / `ENUM_FAILED`

## 用法

```bash
python janus_generate.py        # 自检：白名单 + 全量枚举 + 确定性
```

```python
from janus_generate import pool, whitelist
w, _ = whitelist(learn, extra)
smis, why = pool(learn, extra, seeds=[bfpcz_seeds], mode="pairs")
```

## 参数怎么影响空间

| 参数 | 影响 |
|---|---|
| `learn_source` | **同时定义搜索空间**（白名单从它学）。改它就是改空间，而且不会报错 |
| `seeds` | **决定注册了哪些核**。缺 BFPCz 种子 → 空间只剩咔唑（1,296 vs 8,233） |
| `mode` | `single` 0..N 个环取代基 / `pairs` 对称双取代 / `both` |
| `per_core_budget` | 每核上限，平衡 BFPCz 多出来的位点 |
| `apply_filter` | 关掉就得到原始空间（17,199），开着自己过 L1（8,233） |

实测（默认 68+8 种子 / 926 条学习源）：白名单 **33 取代基 / 14 链**，
`mode=pairs` 过 L1 后 **8,233 个唯一分子，162 秒**。

## 两个坑（都踩过）

1. **`pairs` 分支不会自动过 filter。** `space.enumerate_pairs()` 是无过滤的原始枚举，
   必须在 `render` 之后自己 `filt(smi)`。曾经漏了这一步，池子里混进一大堆
   只有 COOH、没有膦酸锚的分子（17,199 vs 8,233）。
2. **起始构象/顺序依赖种子列表。** 空间由种子定义，不是由 learn_source 定义——
   `learn_source` 只决定"哪些取代基/链合法"，`seeds` 决定"哪些核存在"。

## 和 GA 的关系

本 skill 只封**枚举**（P2 主线）。JANUS 的 GA（局部精修）不在里面：

```bash
cd project/janus_fc_ga && python -m janusfc.runner --out-dir out/fc_v4 \
    --learn-source <seeds> --generations 15 --generation-size 90
```

GA 需要 GPU 代理模型协同。本平台默认策略是**固定母核受控枚举为主、局部精修为辅**
（双中率 16% → 28% → 40% → 49% 的演进里，枚举一直是更稳的那条）。

## 正向 → 逆向的推荐接法

```
janus-generate.pool()          正向：铺满空间，8,233 个
      ↓
split-core.split()             结构化成 核 / 链 / 取代基 / 位点
      ↓
LLM 审核（逆向）               看字母表、看位点分布、看有没有化学上不该要的东西
      ↓
conformer3d.xtb_conformer()    只对通过审核的那批算
      ↓
tm-homo / dipole / sa-score    打分
```

**审核放在打分之前**，不要反过来——打分器不会告诉你"这个取代基化学上很怪"，
它只会给个数。先由 LLM 用化学常识砍掉明显不合理的，再花算力。
