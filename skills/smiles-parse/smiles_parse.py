"""smiles_parse — 分层解析 SMILES，并说清在哪一层失败。

为什么不直接 `MolFromSmiles(smi)`：它内部 try/catch，把「文法错 / 价键错 /
kekulize 错」全部糊成一个 `None`。本文件先 `sanitize=False` 拿到语法级结构，
再逐个 sanitize 步骤跑，**哪一步抛就报哪一步**，所以失败原因可以分组统计。

固定策略（故意不给参数开关——底层就要行为确定）：sanitize=False / removeHs=False
（不悄悄丢原子）/ parseName=False（不把空格后当分子名）/ allowCXSMILES=False
（不接受会被静默丢掉的 CX 扩展）。

只依赖 rdkit。三个函数都是纯变换：输入一个字符串，返回 `(值, 原因)`；
原因为 None 表示成功。
"""
from __future__ import annotations

from typing import Optional, Tuple

import rdkit
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

__version__ = "0.1.0"
RDKIT_VERSION = rdkit.__version__

# 原因取值。前三个来自解析阶段，其余直接沿用 sanitize 的步骤名，
# 好处是「报什么就是 RDKit 在哪一步失败」，不需要再翻译。
REASONS = {
    "EMPTY": "零原子分子（''、'[]'、或全是空白）",
    "SYNTAX": "SMILES 文法错，RDKit 解析器直接返回 None",
    "SYNTAX_RING": "环闭合数字没配对（syntax 的一个可识别子类）",
    "CLEANUP": "清理阶段失败：异常价态/电荷组合（如硝基写成五价氮）",
    "VALENCE": "显式价键超限（最常见的「化学上不合法」）",
    "SYMMRINGS": "对称环感知失败",
    "KEKULIZE": "芳香环无法 Kekulé 化（例如 5 元全碳芳香环 c1cccc1）",
    "RADICALS": "自由基感知失败",
    "AROMATICITY": "芳香性判定失败",
    "CONJUGATION": "共轭感知失败",
    "HYBRIDIZATION": "杂化判定失败",
    "WRITE": "分子能解析但写不回 SMILES",
    "FORMULA": "分子能解析但分子式算不出来",
}

# sanitize 的标准顺序（RDKit 文档规定的顺序，单步执行不改变语义）
_STEPS = (
    ("CLEANUP", Chem.SANITIZE_CLEANUP),
    ("VALENCE", Chem.SANITIZE_PROPERTIES),
    ("SYMMRINGS", Chem.SANITIZE_SYMMRINGS),
    ("KEKULIZE", Chem.SANITIZE_KEKULIZE),
    ("RADICALS", Chem.SANITIZE_FINDRADICALS),
    ("AROMATICITY", Chem.SANITIZE_SETAROMATICITY),
    ("CONJUGATION", Chem.SANITIZE_SETCONJUGATION),
    ("HYBRIDIZATION", Chem.SANITIZE_SETHYBRIDIZATION),
)


def _parser_params():
    p = Chem.SmilesParserParams()
    p.sanitize, p.removeHs = False, False
    p.parseName = p.allowCXSMILES = False
    return p


_PARAMS = _parser_params()


def _messages(cap) -> str:
    """cap.messages 有时是 str、有时是 list[str]，两种都要能接。

    坑：rdBase.CaptureErrorLog().messages 在 2026.03.2 上是**字符串**。
    当成 list 去 `" ".join()` 会把每个字符用一个空格隔开，于是文本匹配永远失败。
    """
    raw = cap.messages
    return raw if isinstance(raw, str) else " ".join(str(x) for x in raw)


def parse(smiles: str) -> Tuple[Optional[Chem.Mol], Optional[str]]:
    """SMILES -> 已完整 sanitize 的 Mol；失败返回 (None, 原因)。"""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "EMPTY"

    with rdBase.CaptureErrorLog() as cap:
        mol = Chem.MolFromSmiles(smiles, params=_PARAMS)
    if mol is None:
        msg = _messages(cap).lower()
        return None, "SYNTAX_RING" if "unclosed ring" in msg else "SYNTAX"
    if mol.GetNumAtoms() == 0:                     # MolFromSmiles('') 走的是这条
        return None, "EMPTY"

    try:
        mol.UpdatePropertyCache(strict=False)      # 补 H 数、算隐式价，不判合法性
    except Exception:                              # noqa: BLE001
        return None, "VALENCE"

    for name, flag in _STEPS:
        try:
            Chem.SanitizeMol(mol, sanitizeOps=flag)
        except Exception:                          # noqa: BLE001 - boost 异常类型不统一
            return None, name
    return mol, None


def canonical(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    """SMILES -> 规范化 SMILES（保留立体化学）。

    注意：canonical 只是**同一 RDKit 版本内**的标识，跨版本可能变化，不能当分子身份用。
    """
    mol, reason = parse(smiles)
    if mol is None:
        return None, reason
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), None
    except Exception:                              # noqa: BLE001
        return None, "WRITE"


def formula(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    """SMILES -> 分子式（Hill 序，含显式氢）。"""
    mol, reason = parse(smiles)
    if mol is None:
        return None, reason
    try:
        return rdMolDescriptors.CalcMolFormula(mol), None
    except Exception:                              # noqa: BLE001
        return None, "FORMULA"


# ---------------------------------------------------------------- 自检
_CASES = [
    "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21",            # 本项目主力分子，应通过
    "c1ccccc1",                                    # 苯，应通过
    "c1cccc1",                                     # 5 元全碳芳香环 -> KEKULIZE
    "C1CC",                                        # 环没闭合 -> SYNTAX_RING
    "not_a_smiles",                                # 文法错 -> SYNTAX
    "",                                            # -> EMPTY
    "[]",                                          # -> SYNTAX 或 EMPTY
    "C[C@@H](N)C(=O)O",                            # 手性，canonical 应保留 @
    "[Na+].[Cl-]",                                 # 双组分盐
    "c1ccccc1 CH3",                                # parseName 若为 True 会静默截断
]


def _selftest(argv=None) -> int:
    import sys
    from collections import Counter

    if hasattr(sys.stdout, "reconfigure"):        # Windows 上被重定向时默认 cp936
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = list(sys.argv[1:] if argv is None else argv)
    if args:                                       # 传了池子：跑原因分布
        from pathlib import Path
        p = Path(args[0])
        lines = (p.read_text(encoding="utf-8-sig").splitlines()[1:] if p.suffix.lower() == ".csv"
                 else p.read_text(encoding="utf-8-sig").splitlines())
        pool = [ln.split(",")[-1].strip() for ln in lines if ln.strip()] if p.suffix.lower() == ".csv" else [ln.strip() for ln in lines if ln.strip()]
        reasons, ok = Counter(), 0
        for smi in pool:
            mol, reason = parse(smi)
            if mol is None:
                reasons[reason] += 1
            else:
                ok += 1
        print(f"pool {len(pool)}  ok {ok} ({ok / max(1, len(pool)):.1%})  fail {len(pool) - ok}")
        for r, n in reasons.most_common():
            print(f"  {r:<14} {n:>6}  {REASONS.get(r, '')[:40]}")
        return 0

    print(f"rdkit {RDKIT_VERSION}  smiles_parse {__version__}")
    width = max(len(c) for c in _CASES) + 2
    for smi in _CASES:
        mol, reason = parse(smi)
        if mol is None:
            print(f"  {smi!r:<{width}} FAIL  {reason:<14} {REASONS.get(reason, '')[:34]}")
        else:
            can, _ = canonical(smi)
            f, _ = formula(smi)
            print(f"  {smi!r:<{width}} OK    {f:<12} {can}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
