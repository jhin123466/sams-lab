"""pyscf_dft — 纯本地快速真 DFT 单点计算 Skill（RI-B3LYP/def2-SVP @ GFN2-xTB）。

设计目标：
  - 零设备绑定、跨平台（Linux / macOS / WSL2 直接 `pip install pyscf`；Windows 推荐通过 WSL2/Linux 或兼容 wheel 运行）；
  - 与本平台 Gaussian 16 `B3LYP/def2-SVP` 口径对齐（采用 `xc="b3lypg"` 即 Gaussian 版 B3LYP-VWN3，
    实测 carbazole 同几何对照误差仅 0.0003 eV / 0.001 D）；
  - 默认 `fast` 档启用 RI-JK 密度拟合（`density_fit(auxbasis="def2-universal-jkfit")`）与 `grids.level=2`，
    单核裸核 ~10-15 s、完整 SAM 分子 ~25-45 s 即可在普通多核 CPU 上跑完；
  - 若 DIIS 震荡不收敛，自动切换二阶牛顿求解器（`mf.newton()`）兜底。

纯接口：
    single_point(xyz_block, mode="fast", charge=0, spin=0, threads=None) -> (dict | None, reason | None)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Optional, Tuple

EV = 27.211386245988

MODES = {
    "fast": {
        "basis": "def2-svp",
        "xc": "b3lypg",
        "density_fit": True,
        "auxbasis": "def2-universal-jkfit",
        "grids_level": 2,
        "conv_tol": 1e-7,
        "label": "RI-B3LYP/def2-SVP (fast)",
    },
    "exact": {
        "basis": "def2-svp",
        "xc": "b3lypg",
        "density_fit": False,
        "auxbasis": None,
        "grids_level": 3,
        "conv_tol": 1e-8,
        "label": "B3LYP/def2-SVP (exact)",
    },
    "tzvp": {
        "basis": "def2-tzvp",
        "xc": "b3lypg",
        "density_fit": True,
        "auxbasis": "def2-universal-jkfit",
        "grids_level": 3,
        "conv_tol": 1e-8,
        "label": "RI-B3LYP/def2-TZVP",
    },
}

REASONS = {
    "PYSCF_UNAVAILABLE": "当前 Python 环境未安装 pyscf（请运行 pip install pyscf 或 uv pip install pyscf）",
    "BAD_XYZ": "XYZ 文本格式不合法或原子数为 0",
    "BAD_MODE": "不支持的计算档位，可选: fast / exact / tzvp",
    "TOO_LARGE": "分子原子数超过交互式快速 DFT 安全上限（默认 <= 90 原子；更大分子建议走集群批处理）",
    "SCF_NOT_CONVERGED": "SCF（含二阶牛顿回退）未收敛",
    "DFT_FAILED": "PySCF 计算过程抛异常",
}

MAX_INTERACTIVE_ATOMS = int(os.environ.get("SAMS_PYSCF_MAX_ATOMS", "90"))


def is_available() -> bool:
    try:
        import pyscf  # noqa: F401
        return True
    except ImportError:
        return False


def _parse_xyz_atoms(xyz_block: str) -> Tuple[Optional[str], int]:
    """兼容完整标准 XYZ（带前两行）或纯原子坐标行，返回 (atom_spec, n_atoms)。"""
    raw_lines = [ln.strip() for ln in (xyz_block or "").strip().splitlines() if ln.strip()]
    if not raw_lines:
        return None, 0
    atom_lines = []
    for ln in raw_lines:
        parts = ln.split()
        if len(parts) >= 4 and parts[0][0].isalpha():
            try:
                float(parts[1])
                float(parts[2])
                float(parts[3])
                atom_lines.append(f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}")
            except ValueError:
                continue
    if not atom_lines:
        return None, 0
    return "\n".join(atom_lines), len(atom_lines)


def _default_threads(mode: str = "fast") -> int:
    env_t = os.environ.get("SAMS_PYSCF_THREADS")
    if env_t and env_t.isdigit():
        t = max(1, int(env_t))
        return min(t, 4) if mode == "exact" else t
    n = os.cpu_count() or 4
    # exact 四中心积分每线程需独立 JK scratch 缓冲区，必须限制 <=4 线程防 Windows malloc OOM；
    # fast/tzvp 走 RI-JK，上限 8 线程兼顾速度与内存稳态。
    cap = 4 if mode == "exact" else 8
    return max(1, min(cap, max(2, int(n * 0.5))))


def _single_point_inprocess(
    xyz_block: str,
    *,
    mode: str = "fast",
    charge: int = 0,
    spin: Optional[int] = None,
    threads: Optional[int] = None,
    max_cycle: int = 120,
    max_atoms: int = MAX_INTERACTIVE_ATOMS,
) -> Tuple[Optional[dict], Optional[str]]:
    """进程内执行 PySCF 单点（供独立子进程 worker 直接调用，避免 C 层 OOM 拖垮主 Web 服务）。"""
    try:
        import pyscf
        from pyscf import dft, gto
    except ImportError:
        return None, "PYSCF_UNAVAILABLE"

    mode_key = (mode or "fast").strip().lower()
    cfg = MODES.get(mode_key)
    if cfg is None:
        return None, "BAD_MODE"

    atom_spec, n_atoms = _parse_xyz_atoms(xyz_block)
    if not atom_spec or n_atoms == 0:
        return None, "BAD_XYZ"
    if max_atoms > 0 and n_atoms > max_atoms:
        return None, f"TOO_LARGE: {n_atoms} atoms > limit {max_atoms}"

    n_threads = threads or _default_threads(mode_key)
    max_mem_mb = int(os.environ.get("SAMS_PYSCF_MAX_MEM_MB", "3000"))
    t0 = time.perf_counter()
    try:
        pyscf.lib.num_threads(n_threads)
        # First probe electron count if spin not specified
        heavy_ecp = {
            ln.split()[0]: cfg["basis"]
            for ln in atom_spec.splitlines()
            if ln.strip() and ln.split()[0] in ("I", "Te", "Sn", "Sb", "Xe", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Cs", "Ba", "Pt", "Au", "Hg", "Pb", "Bi")
        }
        mol = gto.Mole()
        mol.atom = atom_spec
        mol.basis = cfg["basis"]
        if heavy_ecp:
            mol.ecp = heavy_ecp
        mol.charge = int(charge)
        mol.spin = 0
        mol.max_memory = max_mem_mb
        mol.symmetry = False
        mol.verbose = 0
        try:
            mol.build()
        except RuntimeError:
            # Odd number of electrons -> doublet
            mol.spin = 1
            mol.build()

        if spin is not None and int(spin) != mol.spin:
            mol.spin = int(spin)
            mol.build()

        mf = dft.RKS(mol, xc=cfg["xc"]) if mol.spin == 0 else dft.UKS(mol, xc=cfg["xc"])
        mf.max_memory = max_mem_mb
        if cfg["density_fit"]:
            mf = mf.density_fit(auxbasis=cfg["auxbasis"])
            mf.max_memory = max_mem_mb
        else:
            # 四中心积分强制 direct SCF，杜绝在内存中分配 GB 级 JK/ERI 张量
            mf.direct_scf = True
            mf.direct_scf_tol = 1e-10
        mf.grids.level = cfg["grids_level"]
        mf.conv_tol = cfg["conv_tol"]
        mf.max_cycle = max_cycle
        mf.kernel()

        # Automatic second-order SOSCF fallback on non-convergence
        if not mf.converged:
            mf_n = mf.newton()
            mf_n.max_cycle = 60
            mf_n.kernel()
            mf = mf_n

        if not mf.converged:
            return None, "SCF_NOT_CONVERGED"

        if mol.spin == 0:
            occ = mf.mo_occ > 0
            homo = float(mf.mo_energy[occ][-1]) * EV
            lumo = float(mf.mo_energy[~occ][0]) * EV
        else:
            # Open-shell: take higher HOMO and lower LUMO across alpha/beta
            occ_a, occ_b = mf.mo_occ[0] > 0, mf.mo_occ[1] > 0
            h_a = float(mf.mo_energy[0][occ_a][-1]) * EV
            h_b = float(mf.mo_energy[1][occ_b][-1]) * EV
            l_a = float(mf.mo_energy[0][~occ_a][0]) * EV
            l_b = float(mf.mo_energy[1][~occ_b][0]) * EV
            homo, lumo = max(h_a, h_b), min(l_a, l_b)

        dip_vec = [round(float(x), 4) for x in mf.dip_moment(unit="Debye", verbose=0)]
        dip_norm = float((dip_vec[0] ** 2 + dip_vec[1] ** 2 + dip_vec[2] ** 2) ** 0.5)
        wall_s = round(time.perf_counter() - t0, 2)

        return {
            "status": "ok",
            "mode": mode_key,
            "method": cfg["label"],
            "basis": cfg["basis"],
            "xc": cfg["xc"],
            "density_fit": bool(cfg["density_fit"]),
            "HOMO_eV": round(homo, 4),
            "LUMO_eV": round(lumo, 4),
            "gap_eV": round(lumo - homo, 4),
            "dipole_D": round(dip_norm, 3),
            "dipole_vec_D": dip_vec,
            "energy_Ha": round(float(mf.e_tot), 6),
            "n_atoms": n_atoms,
            "n_electrons": int(mol.nelectron),
            "charge": int(mol.charge),
            "spin": int(mol.spin),
            "threads": n_threads,
            "converged": True,
            "wall_s": wall_s,
        }, None
    except Exception as exc:                              # noqa: BLE001
        return None, f"DFT_FAILED: {exc}"


def single_point(
    xyz_block: str,
    *,
    mode: str = "fast",
    charge: int = 0,
    spin: Optional[int] = None,
    threads: Optional[int] = None,
    max_cycle: int = 120,
    max_atoms: int = MAX_INTERACTIVE_ATOMS,
    isolated: bool = True,
    timeout: int = 300,
) -> Tuple[Optional[dict], Optional[str]]:
    """对 3D XYZ 几何执行 PySCF 单点 DFT，返回 ({HOMO_eV, LUMO_eV, gap_eV, dipole_D, ...}, reason)。

    默认 `isolated=True` 在独立子进程中执行：即使遇到超大分子或精确四中心积分触发 C 层
    `malloc` 失败 / SIGABRT，也只会退出子进程并返回可读错误，绝不拖垮主 Web 服务。
    """
    if not isolated:
        return _single_point_inprocess(
            xyz_block, mode=mode, charge=charge, spin=spin,
            threads=threads, max_cycle=max_cycle, max_atoms=max_atoms,
        )

    mode_key = (mode or "fast").strip().lower()
    if mode_key not in MODES:
        return None, "BAD_MODE"
    atom_spec, n_atoms = _parse_xyz_atoms(xyz_block)
    if not atom_spec or n_atoms == 0:
        return None, "BAD_XYZ"
    if max_atoms > 0 and n_atoms > max_atoms:
        return None, f"TOO_LARGE: {n_atoms} atoms > limit {max_atoms}"

    payload = json.dumps({
        "xyz_block": xyz_block,
        "mode": mode_key,
        "charge": int(charge),
        "spin": spin,
        "threads": threads,
        "max_cycle": int(max_cycle),
        "max_atoms": int(max_atoms),
    }, ensure_ascii=False)
    env = os.environ.copy()
    t_use = str(threads or _default_threads(mode_key))
    env["OMP_NUM_THREADS"] = t_use
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    try:
        proc = subprocess.run(
            [sys.executable, str(os.path.abspath(__file__)), "--worker-json"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, f"DFT_TIMEOUT: 单点计算超过 {timeout}s（建议改用 mode='fast' RI-B3LYP）"
    except Exception as exc:                              # noqa: BLE001
        return None, f"DFT_WORKER_LAUNCH_FAILED: {exc}"

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0 or not stdout:
        tail = (stderr or stdout)[-240:].replace("\n", " ")
        if "malloc" in tail.lower() or "memory" in tail.lower():
            return None, f"DFT_OOM: 子进程内存不足（{tail}），请改用 mode='fast' (RI-B3LYP/def2-SVP)"
        return None, f"DFT_WORKER_CRASHED (rc={proc.returncode}): {tail or '子进程异常退出'}"

    try:
        last_line = stdout.splitlines()[-1]
        data = json.loads(last_line)
        return data.get("res"), data.get("why")
    except Exception as exc:                              # noqa: BLE001
        return None, f"DFT_WORKER_BAD_OUTPUT: {exc}"


if __name__ == "__main__":
    if "--worker-json" in sys.argv:
        raw = sys.stdin.read()
        req = json.loads(raw)
        res, why = _single_point_inprocess(
            req["xyz_block"],
            mode=req.get("mode", "fast"),
            charge=req.get("charge", 0),
            spin=req.get("spin"),
            threads=req.get("threads"),
            max_cycle=req.get("max_cycle", 120),
            max_atoms=req.get("max_atoms", MAX_INTERACTIVE_ATOMS),
        )
        sys.stdout.write(json.dumps({"res": res, "why": why}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        raise SystemExit(0)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Quick self-test on H2O (~0.3s)
    water_xyz = """3
water
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""
    res, why = single_point(water_xyz, mode="fast")
    assert res is not None and res["converged"], f"pyscf_dft self-test failed: {why}"
    print("pyscf_dft self-test OK ->", json.dumps(res, ensure_ascii=False))
