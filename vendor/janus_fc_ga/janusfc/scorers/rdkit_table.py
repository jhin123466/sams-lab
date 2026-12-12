"""Model-free scorer: score a table of molecules that already has HOMO/dipole.

Purpose: re-rank an enumerated space, or re-target a finished GA round, without
loading any surrogate model.  This is how the 4PACz round (2026-09-22) produced
179 double-hits in minutes: the 858-molecule enumeration was already scored, and
only the *targets* changed.

    python -m janusfc.rank --input table.csv --homo-col HOMO_eV --dipole-col Dipole_D

Table requirements: a SMILES column plus numeric HOMO (eV) and dipole (D) columns.
SA / symmetry / novelty are (re)computed here from RDKit, so the table never
needs to carry them.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Iterable

from .base import FitnessParams, compose, f_novelty


class TableScorer:
    """JANUS-compatible fitness function backed by a precomputed property dict."""

    def __init__(self, props: Dict[str, Dict[str, float]], params: FitnessParams | None = None,
                 ref_fps=None, sym_bonus: bool = True):
        self.p = params or FitnessParams()
        self.props = props
        self.ref_fps = ref_fps
        self.sym_bonus = sym_bonus
        self.cache: Dict[str, dict] = {}

    @classmethod
    def from_csv(cls, path, smiles_col="smiles", homo_col="HOMO_eV", dipole_col="Dipole_D",
                 **kw) -> "TableScorer":
        props: Dict[str, Dict[str, float]] = {}
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                smi = (row.get(smiles_col) or "").strip()
                if not smi:
                    continue
                try:
                    props[smi] = {"homo": float(row[homo_col]), "dipole": float(row[dipole_col])}
                except (KeyError, TypeError, ValueError):
                    continue
        return cls(props, **kw)

    # --- RDKit-only terms -------------------------------------------------
    @staticmethod
    def sa_score(smiles: str) -> float:
        from rdkit import Chem, RDConfig
        import os, sys
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return float("nan")
        return float(sascorer.calculateScore(Chem.RemoveHs(m)))

    @staticmethod
    def symmetry_bonus(smiles: str, params: FitnessParams) -> float:
        from janusfc.symmetry import carbazole_36_symmetric
        return params.sym_bonus if carbazole_36_symmetric(smiles) else 1.0

    # --- scoring ----------------------------------------------------------
    def score(self, smiles: str) -> dict:
        if smiles in self.cache:
            return self.cache[smiles]
        pr = self.props.get(smiles)
        if pr is None:
            val = {"error": "no_property", "fitness": -1.0}
        else:
            sa = self.sa_score(smiles)
            fsym = self.symmetry_bonus(smiles, self.p) if self.sym_bonus else 1.0
            d = compose(pr["homo"], pr["dipole"], sa, fsym, self.p)
            d["f_novelty"] = f_novelty(smiles, self.ref_fps, self.p)
            d["fitness"] *= d["f_novelty"]
            d.update({"HOMO_eV": pr["homo"], "Dipole_D": pr["dipole"], "SA": sa})
            val = d
        self.cache[smiles] = val
        return val

    def fitness(self, smiles: str) -> float:
        return self.score(smiles)["fitness"]
