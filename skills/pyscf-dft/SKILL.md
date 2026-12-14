# pyscf-dft

跨平台、零设备绑定的本机快速真 DFT 单点计算 Skill（基于 PySCF）：在统一 `GFN2-xTB` 3D 构象上直接计算与 Gaussian 16 `B3LYP/def2-SVP` 严格对齐的 `HOMO / LUMO / Gap / Dipole`（采用 `xc="b3lypg"`，即 Gaussian 版 B3LYP-VWN3）。

## 安装依赖

```bash
pip install pyscf
# 或 uv pip install pyscf
```

## Python 接口

```python
from pyscf_dft import single_point

res, why = single_point(
    xyz_block,
    mode="fast",     # 可选: fast (RI-B3LYP/def2-SVP) | exact (B3LYP/def2-SVP) | tzvp (RI-B3LYP/def2-TZVP)
    charge=0,
    spin=None,       # None 时按总电子数自动判断单重态/二重态
    threads=None,    # 默认读取 SAMS_PYSCF_THREADS 或自动按 CPU 核数 75%（上限 16）
)
# -> {"HOMO_eV": ..., "LUMO_eV": ..., "gap_eV": ..., "dipole_D": ..., "energy_Ha": ..., "wall_s": ...}
```

## 三档速度与精度口径

| 档位 | 方法与网格 | 同几何对照 Gaussian 16 偏差 | 典型耗时（多核 CPU） | 推荐用途 |
|---|---|---|---|---|
| `fast`（默认） | `RI-B3LYP(b3lypg)/def2-SVP` + `def2-universal-jkfit` (`grids.level=2`) | `~0.0003–0.003 eV` | 裸核 ~10–15 s；完整 SAM ~25–45 s | 对话中即时 DFT 验真、外域 OOD 分子快检 |
| `exact` | 精确四中心积分 `B3LYP(b3lypg)/def2-SVP` (`grids.level=3`) | `~0.0002 eV` | 比 `fast` 慢约 1.5–3× | 核基准对齐、论文数据复核 |
| `tzvp` | `RI-B3LYP(b3lypg)/def2-TZVP` (`grids.level=3`) | 相对 SVP 偏深约 `-0.06 eV` | 单分子 ~1–3 分钟 | Shortlist 终选候选高精度复核 |

## 工程安全机制

1. **自动二阶牛顿收敛兜底**：若默认 DIIS 120 步未收敛，自动切 `mf.newton()`（SOSCF）再跑 60 步。
2. **原子数交互上限**：默认 `SAMS_PYSCF_MAX_ATOMS=90`，防止 150+ 原子超大齐聚物卡死前端对话（超大分子建议改走集群批处理）。
3. **自动回流真值库**：通过 `POST /tools/run_fast_dft` 算完的 `fast`/`exact` (`def2-SVP`) 分子会自动写入 `campaign/data/pyscf_local_dft.json`，由 `dft_truth.py` 热重载后永久升格为绿色 **DFT 真值**，永不重复计算。

## 快速自检

```bash
python skills/pyscf-dft/pyscf_dft.py
```
