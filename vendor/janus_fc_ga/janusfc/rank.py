"""Ranking + structure-grid drawing (model-free).

Used for every round's post-processing: take the scored table (or the GA's final
population joined with its cache dump), apply the fitness formula of the moment,
and emit a ranked CSV plus a Top-N structure grid.

    python -m janusfc.rank --input enum.csv --top 16 --png top16.png \
        --ref seeds/learn_source_v4.txt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from janusfc.scorers.base import FitnessParams, compose, f_novelty
from janusfc.scorers.rdkit_table import TableScorer
from janusfc.symmetry import carbazole_36_symmetric


def rank_rows(rows: List[dict], params: FitnessParams, ref_smiles=None,
              smiles_col="smiles", homo_col="HOMO_eV", dipole_col="Dipole_D",
              sym_bonus: bool = True) -> List[dict]:
    sa = TableScorer.sa_score
    ref_fps = None
    if ref_smiles:
        from janusfc.scorers.base import fingerprints
        ref_fps = fingerprints(ref_smiles)

    out = []
    for r in rows:
        smi = (r.get(smiles_col) or "").strip()
        if not smi:
            continue
        try:
            homo = float(r[homo_col])
            dip = float(r[dipole_col])
        except (KeyError, TypeError, ValueError):
            continue
        fsym = (params.sym_bonus if carbazole_36_symmetric(smi) else 1.0) if sym_bonus else 1.0
        sa_score = sa(smi)
        d = compose(homo, dip, sa_score, fsym, params)
        d["f_novelty"] = f_novelty(smi, ref_fps, params)
        d["fitness"] *= d["f_novelty"]
        d.update(r)
        d.update({"smiles": smi, "HOMO_eV": homo, "Dipole_D": dip, "SA": sa_score})
        out.append(d)
    out.sort(key=lambda x: -x["fitness"])
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


def in_band(r: dict, params: FitnessParams, strict: bool = True) -> bool:
    """A 'double hit' = HOMO within the window and dipole inside the band."""
    if strict:
        homo_ok = abs(r["HOMO_eV"] - params.homo_target) <= 2 * params.homo_sigma
        dip_ok = params.dipole_lo <= r["Dipole_D"] <= params.dipole_hi
    else:
        homo_ok = abs(r["HOMO_eV"] - params.homo_target) <= 0.2
        dip_ok = params.dipole_lo <= r["Dipole_D"] <= params.dipole_hi
    return homo_ok and dip_ok


def draw_grid(smiles: List[str], out_png, legends: List[str] | None = None,
              ncols: int = 4, sub_img=(320, 260)) -> str:
    from rdkit import Chem
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D  # noqa: F401  (ensures the cairo backend loads)

    mols = []
    keep_legends = []
    for i, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.rdDepictor.Compute2DCoords(m)
        mols.append(m)
        keep_legends.append((legends[i] if legends else f"#{i + 1}"))
    if not mols:
        raise ValueError("no drawable molecules")
    nrows = (len(mols) + ncols - 1) // ncols
    img = Draw.MolsToGridImage(
        mols, molsPerRow=ncols, subImgSize=sub_img,
        legends=keep_legends, useSVG=False)
    out_png = str(out_png)
    img.save(out_png) if hasattr(img, "save") else open(out_png, "wb").write(img.data)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description="rank a scored table and draw the top hits")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="ranked CSV (default: <input>.ranked.csv)")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--homo-col", default="HOMO_eV")
    ap.add_argument("--dipole-col", default="Dipole_D")
    ap.add_argument("--homo-target", type=float, default=-5.35)
    ap.add_argument("--dipole-lo", type=float, default=2.5)
    ap.add_argument("--dipole-hi", type=float, default=3.5)
    ap.add_argument("--ref", type=Path, default=None, help="SMILES file for the novelty reference set")
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--png", type=Path, default=None)
    a = ap.parse_args(argv)

    rows = list(csv.DictReader(open(a.input, newline="", encoding="utf-8-sig")))
    params = FitnessParams(homo_target=a.homo_target,
                           dipole_lo=a.dipole_lo, dipole_hi=a.dipole_hi)
    ref = None
    if a.ref:
        ref = [ln.strip() for ln in a.ref.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ranked = rank_rows(rows, params, ref_smiles=ref,
                       smiles_col=a.smiles_col, homo_col=a.homo_col, dipole_col=a.dipole_col)

    out = a.out or a.input.with_suffix(".ranked.csv")
    flds = list(ranked[0].keys())
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=flds)
        w.writeheader()
        for r in ranked:
            w.writerow(r)

    hits = [r for r in ranked if in_band(r, params)]
    print(f"ranked {len(ranked)} molecules -> {out}")
    print(f"double hits (HOMO ±{2 * params.homo_sigma:.2f} eV, dipole "
          f"{params.dipole_lo}-{params.dipole_hi} D): {len(hits)}")

    if a.png:
        top = ranked[:a.top]
        draw_grid([r["smiles"] for r in top], a.png,
                  [f"#{r['rank']} fit={r['fitness']:.3f}" for r in top])
        print(f"grid -> {a.png}")


if __name__ == "__main__":
    main()
