"""janusfc — fixed-core constrained JANUS for SAM molecular design.

Four layers (see docs/workflow.md):

    L1 constraint  janusfc.filter      core registry + whitelist + hard bans
    L2 scoring     janusfc.scorers     surrogate stack (or a model-free table)
    L3 search      janusfc.runner      GA round;   seed_design/ builds the seeds
    L4 validation  scripts/            xTB -> Gaussian DFT gate

The one-line version: the filter decides *what is chemistry*, the fitness decides
*what is promising*, and only DFT decides *what is true*.

P1/P2/P3/P4 (2026-12-07) add structure to that:

    janusfc.fixedcore    fixed core + whole substituents; ring tokens are not mutable
    scripts/run_enumeration.py   enumeration-first search (GA only refines a neighbourhood)
    janusfc.governance   manual scaffold approval + budget, per-generation monitor
"""

__version__ = "0.2.0"

from janusfc import (  # noqa: F401
    alphabet,
    config,
    filter,
    fixedcore,
    governance,
    rank,
    seeds,
    symmetry,
)

__all__ = [
    "__version__", "alphabet", "config", "filter", "fixedcore", "governance",
    "rank", "seeds", "symmetry",
]
