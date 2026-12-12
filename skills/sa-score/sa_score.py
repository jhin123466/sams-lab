"""sa_score — 合成可及性打分。SA 1 = 容易合成，10 = 很难。

一个函数，一个数。不做批量、不做分布。

    sa(smiles_or_mol) -> (score | None, reason | None)

**必须在去掉显式氢之后算**：含氢的分子 SA 会虚高约 3 倍（RDKit 的 sascorer 按原子数
加惩罚，而显式氢不是真实的重原子）。这个坑在本项目里出现过，所以去氢写在函数里，
调用方不需要记得。
"""
from __future__ import annotations

import os
import sys

from rdkit import Chem, RDConfig, RDLogger

RDLogger.DisableLog("rdApp.*")

# sascorer 在 RDKit 的 Contrib 目录里，不在默认 sys.path
_SA_PATH = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_PATH not in sys.path:
    sys.path.append(_SA_PATH)

REASONS = {
    "UNPARSABLE": "SMILES 解析失败",
    "COMPUTE_FAILED": "sascorer 计算抛异常（极少见，通常是不支持的原子）",
}


def _mol(x):
    if isinstance(x, Chem.Mol):
        return x
    try:
        return Chem.MolFromSmiles(x)
    except Exception:                                     # noqa: BLE001
        return None


def sa(mol_or_smiles):
    """-> (score | None, reason | None)。分数 1（易）.. 10（难），保留 2 位小数。"""
    mol = _mol(mol_or_smiles)
    if mol is None:
        return None, "UNPARSABLE"
    if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        mol = Chem.RemoveHs(mol)
    try:
        import sascorer
        return round(float(sascorer.calculateScore(mol)), 2), None
    except Exception:                                     # noqa: BLE001
        return None, "COMPUTE_FAILED"


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) > 1:                                 # python sa_score.py "<smiles>"
        value, why = sa(" ".join(sys.argv[1:]))
        print(value if value is not None else why)
        raise SystemExit(0)

    print("sa_score — SA 1(易) .. 10(难)")
    for smi in ["CCO",
                "c1ccccc1",
                "COc1ccc2c3ccc(OC)cc3n(-c3cc(-n4c5ccc(C)cc5c5cc(C)ccc54)cc(P(=O)(O)O)c3)c2c1",
                "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21",
                "CC(C)(C)c1ccc2c(c1)c1cc(C(C)(C)C)ccc1n2CCCCP(=O)(O)O",
                "not_a_smiles"]:
        value, why = sa(smi)
        shown = f"{value:>6.2f}" if value is not None else f"  {why}"
        print(f"  {shown}  {smi[:74]}")
