"""conformer3d — 从 SMILES 建 3D 构象（带显式氢），给 3D 模型和量子化学用。

为什么要有这一步：Transformer-M 和 MACE 都吃 3D 坐标，不吃 SMILES。
而「用什么构象」直接决定预测值——同一个分子换一个 ETKDG 随机种子，
TM-HOMO 的输出可以差 0.2 eV（实测，见 tm-homo 的 SKILL.md）。所以构象种子必须显式。

    conformer(smiles, seed=42) -> (Mol | None, reason | None)

返回的分子**带显式氢**、带一个 conformer。原子顺序与加氢后的分子一致，
所以坐标可以直接喂给 3D 模型；要 XYZ 就 `Chem.MolToXYZBlock(mol)`。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

REASONS = {
    "UNPARSABLE": "SMILES 解析失败",
    "TOO_MANY_ATOMS": "加氢后原子数超过上限（3D 模型的 position embedding 是有限的）",
    "EMBED_FAILED": "ETKDG 生成构象失败（少见，通常是环张力或不合理价态）",
    "NO_CONFORMER": "优化后拿不到坐标",
    "XTB_UNAVAILABLE": "找不到 xtb 可执行文件（设 PEROV_XTB_BIN）",
    "XTB_FAILED": "xtb 运行失败或没产生 xtbopt.xyz",
    "XTB_TIMEOUT": "xtb 超时",
}

MAX_ATOMS = 192          # Transformer-M 的 max_nodes；MACE 没有这个限制


def _mol(x):
    if isinstance(x, Chem.Mol):
        return x
    try:
        return Chem.MolFromSmiles(x)
    except Exception:                                     # noqa: BLE001
        return None


def conformer(mol_or_smiles, seed: int = 42, max_atoms: int = MAX_ATOMS,
              mmff_iters: int = 500) -> Tuple[Optional[Chem.Mol], Optional[str]]:
    """SMILES -> 带显式氢与 3D 坐标的 Mol。失败返回 (None, reason)。"""
    mol = _mol(mol_or_smiles)
    if mol is None:
        return None, "UNPARSABLE"
    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        mol = Chem.AddHs(mol)                             # 3D 模型要显式氢
    if max_atoms and mol.GetNumAtoms() > max_atoms:
        return None, "TOO_MANY_ATOMS"
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        return None, "EMBED_FAILED"
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=mmff_iters)
    except Exception:                                     # noqa: BLE001 - MMFF 缺参数就用 ETKDG 的
        pass
    if mol.GetNumConformers() == 0:
        return None, "NO_CONFORMER"
    return mol, None


def _xtb_bin() -> Optional[str]:
    """xTB 可执行文件。PEROV_XTB_BIN > PATH。"""
    import shutil
    env = os.environ.get("PEROV_XTB_BIN")
    if env and Path(env).is_file():
        return env
    return shutil.which("xtb")


def _embed_like_verify(mol_or_smiles, seed: int = 42, mmff_iters: int = 800):
    """严格按 `xtb_opt_verify.py` 的协议建构象：ETKDGv3 + randomSeed + MMFF 800。

    不能直接用 `conformer()`：那里用的是 `EmbedMolecule(mol, randomSeed=)`，
    种子参数的传递路径不同，起始构象会不一样，xTB 会落到**另一个局部极小**。
    实测偶极会从 0.58 恶化到 0.84 D（单分子能差 2 D）。
    """
    m = _mol(mol_or_smiles)
    if m is None:
        return None, "UNPARSABLE"
    if not any(a.GetAtomicNum() == 1 for a in m.GetAtoms()):
        m = Chem.AddHs(m)
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    if AllChem.EmbedMolecule(m, p) != 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(m, p) != 0:
            return None, "EMBED_FAILED"
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=mmff_iters)
    except Exception:                                     # noqa: BLE001 - MMFF 缺参数就保留 ETKDG 几何
        pass
    if m.GetNumConformers() == 0:
        return None, "NO_CONFORMER"
    return m, None


AU_TO_DEBYE = 2.541746


def _parse_xtb_dipole(stdout: str):
    """解析 xTB 输出中的 3D 偶极矢量（x,y,z 为 a.u.，转 Debye）与总模长（Debye）。"""
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if "molecular dipole:" in line.lower():
            for j in range(i + 1, min(i + 7, len(lines))):
                if "full:" in lines[j].lower():
                    parts = lines[j].split()
                    if len(parts) >= 5:
                        try:
                            vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                            tot = float(parts[4])
                            return [round(vx * AU_TO_DEBYE, 4),
                                    round(vy * AU_TO_DEBYE, 4),
                                    round(vz * AU_TO_DEBYE, 4)], round(tot, 4)
                        except ValueError:
                            return None, None
            break
    return None, None


def compute_axial_cos(mol: Chem.Mol, dipole_vec_D) -> Optional[float]:
    """计算 xTB 偶极矢量沿「锚定端 → 芳香母核」分子轴的功函提升方向余弦。

    xTB 偶极矢量采用物理约定（δ- → δ+）：当头基富电子拉电子导致头基带 δ-、
    锚定端带 δ+（提高 ITO/NiOx 功函，利于空穴提取）时，偶极矢量指向 头基 → 锚定端，
    与「锚定端 → 母核」分子轴反向，因此取负点积使正值对应功函提升方向。
    实测校验：CF3-2PACz (+0.986) > F-2PACz (+0.612) > 2PACz (+0.512) > MeO-2PACz (+0.208)。
    """
    import numpy as np

    if mol is None or mol.GetNumConformers() == 0 or not dipole_vec_D:
        return None
    vec = np.asarray(dipole_vec_D, dtype=float)
    vnorm = float(np.linalg.norm(vec))
    if not np.isfinite(vnorm) or vnorm < 1e-6:
        return 0.0

    pos = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    # 1) 定位锚定端原子：优先膦酸 P，其次羧酸羰基 C，最后 N
    anchor_idx = None
    p_pat = Chem.MolFromSmarts("[PX4](=O)(O)O")
    if p_pat is not None:
        m_p = mol.GetSubstructMatch(p_pat)
        if m_p:
            anchor_idx = m_p[0]
    if anchor_idx is None:
        c_pat = Chem.MolFromSmarts("C(=O)[OH]")
        if c_pat is not None:
            m_c = mol.GetSubstructMatch(c_pat)
            if m_c:
                anchor_idx = m_c[0]
    if anchor_idx is None:
        for a in mol.GetAtoms():
            if a.GetAtomicNum() in (15, 7):
                anchor_idx = a.GetIdx()
                break
    if anchor_idx is None:
        return None

    # 2) 定位芳香母核质心（无芳香环时退回重原子环质心）
    ar_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()]
    if not ar_idx:
        ar_idx = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing() and a.GetAtomicNum() > 1]
    if not ar_idx:
        return None

    axis = pos[ar_idx].mean(axis=0) - pos[anchor_idx]
    anorm = float(np.linalg.norm(axis))
    if not np.isfinite(anorm) or anorm < 1e-6:
        return None
    cos_val = float(-np.dot(vec, axis) / (vnorm * anorm))
    return round(max(-1.0, min(1.0, cos_val)), 4)


def xtb_dipole_vector(mol: Chem.Mol, gfn: int = 2, timeout: int = 120) -> Tuple[Optional[dict], Optional[str]]:
    """对已有 3D 构象做极速 GFN2-xTB 单点（--scc，~0.2s），提取 3D 偶极矢量与轴向余弦。"""
    import subprocess
    import tempfile

    if mol is None or mol.GetNumConformers() == 0:
        return None, "NO_CONFORMER"
    exe = _xtb_bin()
    if not exe:
        return None, "XTB_UNAVAILABLE"

    with tempfile.TemporaryDirectory(prefix="xtb_scc_") as td:
        work = Path(td)
        (work / "mol.xyz").write_text(Chem.MolToXYZBlock(mol), encoding="utf-8")
        q_charge = int(Chem.GetFormalCharge(mol))
        cmd = [exe, "mol.xyz", "--scc", "--gfn", str(gfn)]
        if q_charge != 0:
            cmd += ["--chrg", str(q_charge)]
        try:
            proc = subprocess.run(cmd, cwd=str(work), capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "XTB_TIMEOUT"
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        vec_D, tot_D = _parse_xtb_dipole(stdout)
        if vec_D is None:
            return None, "XTB_DIPOLE_PARSE_FAILED"
    cos_val = compute_axial_cos(mol, vec_D)
    return {"vec_D": vec_D, "tot_D": tot_D, "axial_cos": cos_val}, None


def xtb_conformer(mol_or_smiles, seed: int = 42, gfn: int = 2, timeout: int = 900,
                  max_atoms: int = 0) -> Tuple[Optional[Chem.Mol], Optional[str]]:
    """SMILES -> GFN2-xTB 优化后的 3D 坐标（与 DFT 标签同一几何口径），顺带提取免费 3D 偶极矢量。"""
    import subprocess
    import tempfile

    built, why = _embed_like_verify(mol_or_smiles, seed=seed)
    if built is None:
        return None, why
    if max_atoms and built.GetNumAtoms() > max_atoms:
        return None, "TOO_MANY_ATOMS"
    exe = _xtb_bin()
    if not exe:
        return None, "XTB_UNAVAILABLE"

    with tempfile.TemporaryDirectory(prefix="xtb_") as td:
        work = Path(td)
        (work / "mol.xyz").write_text(Chem.MolToXYZBlock(built), encoding="utf-8")
        q_charge = int(Chem.GetFormalCharge(built))
        cmd = [exe, "mol.xyz", "--opt", "--gfn", str(gfn)]
        if q_charge != 0:
            cmd += ["--chrg", str(q_charge)]
        try:
            proc = subprocess.run(cmd, cwd=str(work), capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "XTB_TIMEOUT"
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        opt = work / "xtbopt.xyz"
        if not opt.is_file():
            tail = stdout[-300:].replace("\n", " ")
            return None, f"XTB_FAILED: {tail}"
        lines = opt.read_text(encoding="utf-8", errors="replace").splitlines()
        try:
            n = int(lines[0].split()[0])
            coords = [[float(x) for x in ln.split()[1:4]] for ln in lines[2:2 + n]]
        except (ValueError, IndexError):
            return None, "XTB_FAILED: 解析 xtbopt.xyz 失败"
        vec_D, tot_D = _parse_xtb_dipole(stdout)

    if len(coords) != built.GetNumAtoms():
        return None, "XTB_FAILED: 原子数对不上"
    conf = Chem.Conformer(built.GetNumAtoms())
    for i, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(i, (x, y, z))
    built.RemoveAllConformers()
    built.AddConformer(conf, assignId=True)
    if vec_D is not None:
        built.SetProp("xtb_dipole_vec_D", ",".join(f"{x:.4f}" for x in vec_D))
        built.SetProp("xtb_dipole_tot_D", f"{tot_D:.4f}")
        cos_val = compute_axial_cos(built, vec_D)
        if cos_val is not None:
            built.SetProp("xtb_axial_cos", f"{cos_val:.4f}")
    return built, None


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import numpy as np

    print("conformer3d — ETKDGv3 + MMFF，带显式氢")
    for smi in ["O=P(O)(O)CCCCn1c2ccccc2c2ccccc21",
                "COc1ccc2c3ccc(OC)cc3n(-c3cc(-n4c5ccc(C)cc5c5cc(C)ccc54)cc(P(=O)(O)O)c3)c2c1",
                "c1ccccc1",
                "not_a_smiles"]:
        mol, why = conformer(smi)
        if mol is None:
            print(f"  FAIL {why:<14} {smi[:64]}")
            continue
        p = np.asarray(mol.GetConformer().GetPositions())
        span = p.max(axis=0) - p.min(axis=0)
        print(f"  OK  n={mol.GetNumAtoms():3d}  盒子 {span[0]:5.1f}x{span[1]:5.1f}x{span[2]:5.1f} Å   {smi[:56]}")

    # 同分子换种子：坐标必须不同，否则说明种子没生效
    a, _ = conformer("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21", seed=1)
    b, _ = conformer("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21", seed=42)
    diff = float(np.abs(np.asarray(a.GetConformer().GetPositions())
                        - np.asarray(b.GetConformer().GetPositions())).max())
    print(f"\n  seed=1 vs seed=42 最大坐标差 {diff:.2f} Å  (应为非零)")

    # xTB
    import time
    print(f"\n  xTB 可执行文件: {_xtb_bin() or '找不到'}")
    t0 = time.time()
    xm, why = xtb_conformer("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21")
    if xm is None:
        print(f"  xTB FAIL {why}")
    else:
        p0, _ = conformer("O=P(O)(O)CCCCn1c2ccccc2c2ccccc21")
        d = float(np.abs(np.asarray(xm.GetConformer().GetPositions())
                         - np.asarray(p0.GetConformer().GetPositions())).max())
        print(f"  xTB OK  {time.time() - t0:.1f}s  与 ETKDG 坐标最大差 {d:.2f} Å")
