"""mol_logp — 计算分子脂水分配系数 Crippen LogP（用于 SAM 浸润性评估）。

遵循项目极简 skill 约定：单文件、纯变换 `str -> (float | None, reason | None)`、底部自检。

    logp(smiles) -> (float | None, reason | None)
"""
from __future__ import annotations

import sys
from typing import Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen

RDLogger.DisableLog("rdApp.*")

REASONS = {
    "EMPTY": "输入为空",
    "UNPARSABLE": "SMILES 解析失败",
}


def logp(smiles: str) -> Tuple[Optional[float], Optional[str]]:
    """计算 Wildman-Crippen LogP。值越小越亲水（钙钛矿前驱液浸润性通常更好）。"""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "EMPTY"
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None, "UNPARSABLE"
    return round(float(Crippen.MolLogP(mol)), 3), None


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cases = [
        ("2PACz", "O=P(O)(O)CCn1c2ccccc2c2ccccc21"),
        ("4PACz", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"),
        ("MeO-2PACz", "COc1ccc2c(c1)c1cc(OC)ccc1n2CCP(=O)(O)O"),
        ("bad", "not_a_smiles"),
    ]
    for name, s in cases:
        v, why = logp(s)
        print(f"  {name:<12} logP={v}  why={why}")
