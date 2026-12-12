"""Path/config resolution.  All inputs come from the caller or the environment —
nothing in this package reads a data directory of its own.

    JANUSFC_WORKDIR      dir holding the model weights + reference fingerprints
                         (default: current working directory)
    JANUSFC_TM_ROOT      Transformer-M checkout / run dir (default: JANUSFC_WORKDIR)
    JANUSFC_MACE_DIR     dir holding samdomain_dipole_ft.model (default: WORKDIR/mace_sams)
    JANUSFC_FT_HEAD      fine-tuned HOMO head, tm_homo_ft_head.pt (default: WORKDIR/...)
    JANUSFC_NOVELTY_FPS  known_mols_fps.joblib reference fingerprints (default: WORKDIR/...)
"""
from __future__ import annotations

import os
from pathlib import Path


def _p(env: str, default: Path) -> Path:
    v = os.environ.get(env)
    return Path(v).expanduser() if v else default


WORKDIR = _p("JANUSFC_WORKDIR", Path.cwd())
TM_ROOT = _p("JANUSFC_TM_ROOT", WORKDIR)
MACE_DIR = _p("JANUSFC_MACE_DIR", WORKDIR / "mace_sams")
FT_HEAD = _p("JANUSFC_FT_HEAD", WORKDIR / "tm_homo_ft_head.pt")
NOVELTY_FPS = _p("JANUSFC_NOVELTY_FPS", WORKDIR / "known_mols_fps.joblib")

REPO = Path(__file__).resolve().parents[1]


def report() -> str:
    return "\n".join(
        f"{k:<14} {v}" for k, v in [
            ("WORKDIR", WORKDIR), ("TM_ROOT", TM_ROOT), ("MACE_DIR", MACE_DIR),
            ("FT_HEAD", FT_HEAD), ("NOVELTY_FPS", NOVELTY_FPS),
        ]
    )
