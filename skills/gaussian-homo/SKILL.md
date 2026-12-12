# gaussian-homo

通用、无设备绑定的 Gaussian 16 单点能级与偶极计算 Skill：负责将 3D 分子结构（XYZ）转换为标准 `.com` 输入文件，并从 `.log` 中稳健解析 `HOMO / LUMO / Gap / Dipole`（任何 Linux 服务器或 Slurm 集群均可直接使用）。

## Python 纯变换接口

```python
from gaussian_homo import com_text, parse

text, why = com_text(
    xyz_block,
    basis="def2svp",   # 可选: def2svp | 631gd | 631gdp | 6311gdp | def2tzvp
    name="job",
    charge=0,
    mult=1,
    nproc=16,
    mem="16GB",
)
res, why = parse(log_text)
# -> {"status": "ok", "n_occ": ..., "n_occ_printed": ..., "HOMO_eV": ..., "LUMO_eV": ..., "gap_eV": ..., "dipole_D": ...}
```

## 统一基组口径参考（GFN2-xTB 几何、B3LYP 气相、`int=ultrafine`）

| 基组 | Gaussian 关键字 | 相对 `def2-SVP` 的 HOMO 偏移 | 推荐用途 |
|---|---|---|---|
| `6-31G(d)` | `6-31G(d)` | 浅约 `+0.21 eV` | 对标文献常用双 ζ 口径 / UPS 经验值 |
| `def2-SVP` | `def2SVP` | `0.00 eV`（本平台统一基准） | 高通量单点校验与代理模型对齐 |
| `def2-TZVP` | `def2TZVP` | 深约 `-0.06 eV` | 终选候选分子高精度复核 |

## 标准单机 `.sh` 运行模板（LF 换行）

```bash
#!/bin/bash
set -e
# 1) 初始化 Gaussian 16 环境（按目标服务器实际安装路径设置 GAUSS_ROOT）
GAUSS_ROOT="${GAUSS_ROOT:-/opt/g16}"
set +u
export g16root="$(dirname "$GAUSS_ROOT")"
export GAUSS_EXEDIR="$GAUSS_ROOT/bsd:$GAUSS_ROOT"
[ -f "$GAUSS_ROOT/bsd/g16.profile" ] && source "$GAUSS_ROOT/bsd/g16.profile"
set -u

# 2) 为每个任务分配独立临时目录（避免多任务并发冲突与占满 home）
JOB_NAME="${1:-job}"
export GAUSS_SCRDIR="${GAUSS_SCRDIR:-$(pwd)/scr_${JOB_NAME}}"
mkdir -p "$GAUSS_SCRDIR"

# 3) 执行计算并清理临时文件
g16 < "${JOB_NAME}.com" > "${JOB_NAME}.log" 2>&1
rm -rf "$GAUSS_SCRDIR"
```

## 通用 Slurm 批处理 `.sh` 模板

```bash
#!/bin/bash
#SBATCH --job-name=sam_g16
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=04:00:00
#SBATCH --output=slurm_%j.log

cd "$SLURM_SUBMIT_DIR"
# 按集群环境选择 module load gaussian/g16 或 source $GAUSS_ROOT/bsd/g16.profile
bash run_g16.sh job
```

## 必须避开的 5 个通用工程坑

1. **按占据电子数精确取 HOMO**：大分子常截断 `Alpha occ. eigenvalues` 打印，`parse()` 会先读取 `n alpha electrons` 再定位第 `n_occ` 个轨道，并用 `n_occ_printed == n_occ` 自检是否截断。
2. **轨道能粘连防错**：固定列宽下大负能级会粘连（如 `-101.52454-101.50148`），`parse()` 采用正则抽数而非 `split()`。
3. **关键字无横线**：`def2-SVP` / `def2-TZVP` 在 Gaussian 16 中须写作 `def2SVP` / `def2TZVP`。
4. **必须使用 LF 换行与 `set +u`**：Windows 生成的 CRLF 会导致 `.sh` 与 `.com` 报错；`g16.profile` 可能引用未定义变量，加载前先 `set +u`。
5. **独立 `GAUSS_SCRDIR`**：并发跑多个 `.com` 时每个任务必须独占临时目录，否则会互相覆盖 `.rwf` 导致崩溃。

## 快速自检

```bash
python skills/gaussian-homo/gaussian_homo.py
```
