"""mol_draw — 把分子画成图。两个函数，各自独立，不互相依赖。

只做「分子 -> 图」，不做排版和统计（热图/拼版属于报告层，不在这里）。

约定：
* 输出格式由扩展名决定：`.png` / `.svg`。
* **图注（legend）只支持 ASCII**。RDKit 的 PIL 出图用内置字体，中文会变方框；
  要中文标题就在 matplotlib 里加，不要塞进这里。
* 单个分子画不出来就跳过，并且**把跳过数写进 reason**（`PARTIAL:2/24`），
  不静默吞掉——静默跳过的图看起来一样，但意思全变了。

    grid(smiles_list, out, ...)  -> (path | None, reason)
    one(smiles, out, ...)        -> (path | None, reason)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

REASONS = {
    "UNPARSABLE": "SMILES 解析失败",
    "NO_MOLECULES": "全部输入都画不出来（空列表 / 全解析失败）",
    "WRITE_FAILED": "图生成了但写文件失败",
    "PARTIAL": "部分输入被跳过，格式为 PARTIAL:<跳过数>/<总数>",
}


def _mol(smiles) -> Optional[Chem.Mol]:
    if isinstance(smiles, Chem.Mol):
        return smiles
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:                                     # noqa: BLE001
        return None


def _highlight(mol: Chem.Mol, smarts: Optional[str]):
    if not smarts:
        return None
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return None
    idx = sorted({i for match in mol.GetSubstructMatches(patt) for i in match})
    return idx or None


def _save(img, out: Path) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        if isinstance(img, (bytes, str)):
            out.write_bytes(img) if isinstance(img, bytes) else out.write_text(img, encoding="utf-8")
        else:
            img.save(str(out))
        return True
    except Exception:                                     # noqa: BLE001
        return False


def _pixels(cell) -> Tuple[int, int]:
    """把 (w, h) 或单个数字规整成整数像素对。"""
    if isinstance(cell, (int, float)):
        cell = (cell, cell)
    return int(cell[0]), int(cell[1])


def grid(smiles_list: Sequence, out, ncols: int = 4, cell=(320, 260),
         legends: Optional[Sequence[str]] = None,
         highlight_smarts: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """把一批分子排成网格图。

    legends 必须与 smiles_list 等长（会跟着跳过的分子一起对齐）；只支持 ASCII。
    """
    if out is None:
        return None, "WRITE_FAILED"
    out = Path(out)
    mols, texts, hls, skipped = [], [], [], 0
    for i, smi in enumerate(smiles_list):
        mol = _mol(smi)
        if mol is None:
            skipped += 1
            continue
        rdDepictor.Compute2DCoords(mol)
        mols.append(mol)
        texts.append(legends[i] if legends and i < len(legends) else "")
        hls.append(_highlight(mol, highlight_smarts))
    if not mols:
        return None, "NO_MOLECULES"

    w, h = _pixels(cell)
    kwargs = dict(molsPerRow=max(1, ncols), subImgSize=(w, h))
    if any(texts):
        kwargs["legends"] = texts
    if any(hls):
        kwargs["highlightAtomLists"] = [x or [] for x in hls]
    kwargs["useSVG"] = out.suffix.lower() == ".svg"

    try:
        img = Draw.MolsToGridImage(mols, **kwargs)
    except Exception:                                     # noqa: BLE001 - 旧版参数不兼容时退回最简
        img = Draw.MolsToGridImage(mols, molsPerRow=max(1, ncols), subImgSize=(w, h),
                                   useSVG=out.suffix.lower() == ".svg")
    if not _save(img, out):
        return None, "WRITE_FAILED"
    return str(out), (f"PARTIAL:{skipped}/{len(smiles_list)}" if skipped else None)


def one(smiles, out, cell=(600, 600),
        highlight_smarts: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """画单个分子，PNG 或 SVG。"""
    if out is None:
        return None, "WRITE_FAILED"
    out = Path(out)
    mol = _mol(smiles)
    if mol is None:
        return None, "UNPARSABLE"
    rdDepictor.Compute2DCoords(mol)
    w, h = _pixels(cell)
    is_svg = out.suffix.lower() == ".svg"
    drawer = rdMolDraw2D.MolDraw2DSVG(w, h) if is_svg else rdMolDraw2D.MolDraw2DCairo(w, h)
    drawer.drawOptions().addStereoAnnotation = True
    hl = _highlight(mol, highlight_smarts)
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=hl or [])
    except Exception:                                     # noqa: BLE001
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    text = drawer.GetDrawingText()
    payload = text if is_svg else text.encode("utf-8") if isinstance(text, str) else text
    if not _save(payload, out):
        return None, "WRITE_FAILED"
    return str(out), None


# ---------------------------------------------------------------- 自检
_CASES = [
    "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21",
    "COc1ccc2c3ccc(OC)cc3n(-c3cc(-n4c5ccc(C)cc5c5cc(C)ccc54)cc(P(=O)(O)O)c3)c2c1",
    "c1ccccc1",
    "not_a_smiles",                                    # 故意放一个坏的，验证 PARTIAL
]


def _selftest(argv=None) -> int:
    import sys
    from tempfile import mkdtemp

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_dir = Path((list(sys.argv[1:] if argv is None else argv) or [mkdtemp()])[0])
    out_dir.mkdir(parents=True, exist_ok=True)

    p, r = one(_CASES[0], out_dir / "one.png", cell=(600, 600),
               highlight_smarts="[PX4](=O)([OX2H])[OX2H]")
    print(f"one png  -> {p or r}")

    p, r = one(_CASES[1], out_dir / "one.svg")
    print(f"one svg  -> {p or r}")

    p, r = grid(_CASES, out_dir / "grid.png", ncols=2, cell=(420, 340),
                legends=["4PACz-like", "bis-carbazole", "benzene", "bad"],
                highlight_smarts="c1ccccc1")
    print(f"grid png -> {p or r}   reason={r}")

    p, r = grid([], out_dir / "empty.png")
    print(f"empty    -> {p or r}   reason={r}")

    p, r = one("nope", out_dir / "bad.png")
    print(f"bad smi  -> {p or r}   reason={r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
