"""Scorer registry.

Two families:

* ``tm_mace``     — the real fitness stack (Transformer-M HOMO head + MACE dipole,
                    affine-calibrated).  Needs the model weights; not shipped.
* ``rdkit_table`` — model-free re-ranking of a table that already carries
                    HOMO/dipole values (how the 4PACz re-target round was done).
"""
from __future__ import annotations

from .base import FitnessParams, compose, f_novelty  # noqa: F401

__all__ = ["get_scorer", "FitnessParams", "compose", "f_novelty"]


def get_scorer(kind: str, **kw):
    if kind in ("tm_mace", "tm", "liu"):
        from .tm_mace import scorer as _default
        return _default
    if kind in ("rdkit_table", "table"):
        from .rdkit_table import TableScorer
        path = kw.pop("table")
        return TableScorer.from_csv(path, **kw)
    raise ValueError(f"unknown scorer kind: {kind}")
