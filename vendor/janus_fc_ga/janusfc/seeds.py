"""Start-population handling.

Two facts about JANUS that are easy to get wrong and cost whole 12 h jobs:

1. **The start population is never filtered.**  `JANUS.__init__` only sanitises
   the seeds; `custom_filter` is applied to mutation/crossover children.  A seed
   that violates your own chemistry rules will happily occupy a slot and produce
   only rejected children.
2. **The start population defines the search space.**  The whitelist filter
   learns its allowed substituents and N-chains *from the seed file it is given*.
   If a designed substituent never appears in the learning source, no child can
   ever contain it (`chain-not-in-whitelist` / `sub-not-in-whitelist`).
3. `janus.py` sorts the start population by fitness and **truncates it to
   `generation_size`**, silently.  So `generation_size >= len(population)`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List


def read_smiles(path) -> List[str]:
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_population(*paths) -> List[str]:
    """Deduplicated union of one or more SMILES files (order preserved)."""
    out, seen = [], set()
    for p in paths:
        for s in read_smiles(p):
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def filter_population(smiles: Iterable[str], filt) -> List[str]:
    return [s for s in smiles if filt(s)]


def population_report(smiles: Iterable[str]) -> str:
    from rdkit import Chem

    total = passed = 0
    chains = {}
    for s in smiles:
        total += 1
        m = Chem.MolFromSmiles(s)
        if m is not None:
            passed += 1
    return f"population: {passed}/{total} parse, generation_size must be >= {passed}"
