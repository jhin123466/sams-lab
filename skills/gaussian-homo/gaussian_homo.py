"""gaussian-homo — 分子单点算 HOMO 的两端：结构 → .com 文本，log → 数值。

只管**纯变换**，不跑 ssh、不写文件：
    执行侧在 `campaign/g16.py`（scp + g16 + 取回），跟 remote_exec 一个套路。

    com_text(xyz_block, basis="631gd", name="job") -> (str | None, reason)
    parse(log_text)                                -> (dict | None, reason)

为什么 HOMO 一定要按电子数取：Gaussian 在大分子里会**截断** `Alpha occ. eigenvalues`
的打印（实测 72 个占据可能只列出一部分），靠"最后一行的最后一个数"会取错轨道。
parse() 先读 `n alpha electrons`，再按出现顺序数到第 n 个。

基组口径（同一 xTB 几何上的实测，B3LYP 气相）：
    6-31G(d) 比 def2-SVP 浅 0.24 eV（2PACz +0.238 / 4PACz +0.244）
    188 条自有真值 = def2-SVP 口径；文献/UPS 对标 = 6-31G(d)
    **默认 def2svp**：与 188 真值同源，也是三 ζ 里最快的（实测 31 s vs 6-311G(d,p) 40 s）
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

EV = 27.211386245988          # Hartree -> eV

ROUTES = {
    "def2svp":  "#p b3lyp/def2svp int=ultrafine nosymm",
    "631gd":    "#p b3lyp/6-31G(d) int=ultrafine nosymm",
    "631gdp":   "#p b3lyp/6-31G(d,p) int=ultrafine nosymm",
    "6311gdp":  "#p b3lyp/6-311G(d,p) int=ultrafine nosymm",
    "def2tzvp": "#p b3lyp/def2TZVP int=ultrafine nosymm",   # 带横线的 def2-TZVP 在 G16 rev C.02 直接语法错
}

REASONS = {
    "BAD_XYZ": "xyz 文本解析不出原子（需要标准 XYZ：首行原子数，次行注释，之后 symbol x y z）",
    "BAD_BASIS": "未知的基组标签，见 ROUTES",
    "BAD_CHARGE": "电荷/多重度不合法（偶数电子体系不能是三重大）",
    "NOT_TERMINATED": "log 里没有 Normal termination",
    "NO_ELECTRONS": "log 里读不到 alpha electrons（可能根本不是 Gaussian log）",
    "NO_OCC": "没有 Alpha occ. eigenvalues 行（SCF 没收敛或打印被吃掉）",
    "NO_VIRT": "没有 Alpha virt. eigenvalues 行（算的是 ROHF/UHF 或输出被截）",
    "BAD_FLOAT": "轨道能字段粘连，解不出来（应已用正则兜住）",
}


def com_text(xyz_block: str, basis: str = "def2svp", name: str = "job",
             charge: int = 0, mult: int = 1, nproc: int = 16,
             mem: str = "16GB") -> Tuple[Optional[str], Optional[str]]:
    """标准 XYZ 文本 -> Gaussian 单点输入。返回 (com 文本, reason)。"""
    raw = xyz_block.strip().splitlines()
    if len(raw) < 3:
        return None, "BAD_XYZ"
    try:
        n = int(raw[0].split()[0])
    except (ValueError, IndexError):
        return None, "BAD_XYZ"
    # 第 2 行是注释，可能是空行（RDKit 无名分子就是空）。直接按元素符号筛原子行，
    # 不靠位置切——否则空注释会把第一个原子当注释吃掉。
    atoms = [ln for ln in raw[1:] if ln.split() and _Z(ln.split()[0]) > 0][:n]
    if len(atoms) != n:
        return None, "BAD_XYZ"
    route = ROUTES.get(basis)
    if route is None:
        return None, "BAD_BASIS"
    n_elec = sum(_Z(ln.split()[0]) for ln in atoms) - charge
    if n_elec % 2 != (mult - 1) % 2:
        return None, "BAD_CHARGE"

    head = [f"%nprocshared={nproc}", f"%mem={mem}", f"%chk={name}.chk", route, "",
            f"{name} B3LYP/{basis} single point", "", f"{charge} {mult}"]
    return "\n".join(head + atoms) + "\n\n", None


def _Z(sym: str) -> int:
    table = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16,
             "Cl": 17, "Br": 35, "I": 53}
    return table.get(sym.capitalize(), 0)


def parse(log_text: str) -> Tuple[Optional[dict], Optional[str]]:
    """Gaussian log -> {status, HOMO_eV, LUMO_eV, gap_eV, dipole_D, n_occ, ...}。"""
    if "Normal termination" not in log_text:
        err = re.search(r"Error termination(.*)", log_text)
        return None, f"NOT_TERMINATED: {err.group(1)[:80].strip() if err else 'no message'}"

    m = re.search(r"(\d+)\s+alpha electrons\s+(\d+)\s+beta electrons", log_text)
    if not m:
        return None, "NO_ELECTRONS"
    n_occ = int(m.group(1))

    occ = []
    for ln in log_text.splitlines():
        if "Alpha  occ. eigenvalues --" in ln:
            # 不能直接 split()：Gaussian 字段宽度固定，大负值会粘连成
            # "-101.52454-101.50148"，用正则抽浮点才稳。
            occ += [float(x) for x in re.findall(r"-?\d+\.\d+", ln)]
    if len(occ) < n_occ:
        return None, "NO_OCC"

    virt = []
    for ln in log_text.splitlines():
        if "Alpha virt. eigenvalues --" in ln:
            virt += [float(x) for x in re.findall(r"-?\d+\.\d+", ln)]
    if not virt:
        return None, "NO_VIRT"

    homo = occ[n_occ - 1] * EV
    lumo = virt[0] * EV
    dm = re.search(r"Dipole moment \(field-independent basis, Debye\):(.*?)Tot=\s*(-?\d+\.\d+)",
                   log_text, re.S)
    comp = None
    if dm:
        xyz = re.findall(r"([XYZ])=\s*(-?\d+\.\d+)", dm.group(1))
        comp = {k.lower(): float(v) for k, v in xyz}
    out = {"status": "ok", "n_occ": n_occ, "n_occ_printed": len(occ),
           "HOMO_eV": round(homo, 4), "LUMO_eV": round(lumo, 4),
           "gap_eV": round(lumo - homo, 4),
           "dipole_D": round(float(dm.group(2)), 3) if dm else None}
    if comp and len(comp) == 3:        # 分量给 MACE/矢量模型用；坐标系是 Gaussian 标准朝向
        out.update({"dipole_x": comp["x"], "dipole_y": comp["y"], "dipole_z": comp["z"]})
    return out, None


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    xyz = ("3\nwater\nO 0.000000 0.000000 0.117790\n"
           "H 0.000000 0.757000 -0.471160\nH 0.000000 -0.757000 -0.471160\n")
    com, why = com_text(xyz, basis="631gd", name="w")
    ok1 = com is not None and com.splitlines()[3].startswith("#p b3lyp/6-31G(d)")
    print(f"com_text  {'OK' if ok1 else 'FAIL ' + str(why)}  ({len(com.splitlines()) if com else 0} 行)")

    fake = """
     2 alpha electrons        2 beta electrons
 Alpha  occ. eigenvalues --  -20.10000
 Alpha  occ. eigenvalues --   -0.25000
 Alpha virt. eigenvalues --    0.10000    0.20000
 Dipole moment (field-independent basis, Debye):
    X=   1.0 Y=   2.0 Z=   2.0  Tot=   3.0000
 Normal termination of Gaussian 16
"""
    d, why = parse(fake)
    ok2 = bool(d) and abs(d["HOMO_eV"] - (-0.25 * EV)) < 1e-3 and d["dipole_D"] == 3.0
    print(f"parse     {'OK' if ok2 else 'FAIL ' + str(why)}  -> {d}")

    print(f"routes    {sorted(ROUTES)}")
