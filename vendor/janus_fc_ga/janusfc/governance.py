"""Scaffold governance (P3) and per-generation monitoring (P4).

Two jobs, both deliberately separate from the chemistry filter:

*P3 — new-core discovery is not the ordinary SAM pool.*  A scaffold that is not
the registered core family must be admitted by a human, one at a time, and each
round may only spend a fixed scaffold budget.  Discovery output therefore goes to
its own ledger instead of silently joining the candidate list.

*P4 — monitor the generators, not just the winners.*  Every generation is
summarised by unique scaffolds, unapproved scaffolds, external-ring-extension
rejects, ring-size distribution and effective yield.  When an unapproved scaffold
appears, the run has left the registered core space and the monitor says so.

Everything here is RDKit-only and model-free.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from janusfc.filter import (
    CORE_REGISTRY,
    _has_external_ring_extension,
    identify_core,
)
from janusfc.fixedcore import count_cores

RDLogger.DisableLog("rdApp.*")

REGISTERED_CORES = tuple(CORE_REGISTRY)


def murcko(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:  # noqa: BLE001 - RDKit raises broadly on odd graphs
        return None


def ring_sizes(smiles: str) -> List[int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    return sorted(len(r) for r in mol.GetRingInfo().AtomRings())


def classify(smiles: str, ledger: "ScaffoldLedger") -> Dict[str, object]:
    """Tag one molecule against the registered core family and the ledger."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"smiles": smiles, "verdict": "unparsable", "core": None,
                "scaffold": None, "ring_sizes": []}
    core, match = identify_core(mol)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    n_cores = count_cores(smiles)
    base = {
        "smiles": smiles,
        "core": core,
        "n_cores": n_cores,
        "scaffold": scaffold,
        "ring_sizes": sorted(len(r) for r in mol.GetRingInfo().AtomRings()),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
    }
    if n_cores > 1:
        base["verdict"] = "multi_core"
        return base
    if core is None:
        approved = scaffold in ledger.approved_scaffolds
        base["verdict"] = "approved_scaffold" if approved else "unregistered_core"
        return base
    if _has_external_ring_extension(mol, core, match):
        base["verdict"] = "external_ring_extension"
        return base
    base["verdict"] = "registered_core"
    return base


@dataclass
class ScaffoldLedger:
    """Manual approval list plus a per-round scaffold budget."""

    approved_scaffolds: Tuple[str, ...] = ()
    budget_per_round: int = 0
    registered_cores: Tuple[str, ...] = REGISTERED_CORES
    log: List[Dict[str, object]] = field(default_factory=list)

    # ------------------------------------------------------------- persistence
    @classmethod
    def load(cls, path) -> "ScaffoldLedger":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            approved_scaffolds=tuple(data.get("approved_scaffolds", ())),
            budget_per_round=int(data.get("budget_per_round", 0)),
            registered_cores=tuple(data.get("registered_cores", REGISTERED_CORES)),
            log=list(data.get("log", [])),
        )

    def save(self, path) -> None:
        payload = {
            "approved_scaffolds": list(self.approved_scaffolds),
            "budget_per_round": self.budget_per_round,
            "registered_cores": list(self.registered_cores),
            "log": self.log,
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # --------------------------------------------------------------- approval
    def is_approved(self, scaffold: Optional[str]) -> bool:
        return bool(scaffold) and scaffold in self.approved_scaffolds

    def approve(self, scaffold: str, note: str = "") -> bool:
        """Manually admit one scaffold. Returns False if already approved."""
        if not scaffold:
            raise ValueError("empty scaffold")
        if scaffold in self.approved_scaffolds:
            return False
        self.approved_scaffolds = tuple(sorted(self.approved_scaffolds + (scaffold,)))
        self.log.append({"action": "approve", "scaffold": scaffold, "note": note})
        return True

    def revoke(self, scaffold: str, note: str = "") -> bool:
        if scaffold not in self.approved_scaffolds:
            return False
        self.approved_scaffolds = tuple(s for s in self.approved_scaffolds
                                        if s != scaffold)
        self.log.append({"action": "revoke", "scaffold": scaffold, "note": note})
        return True

    # -------------------------------------------------------------- discovery
    def propose_scaffolds(
        self,
        smiles: Iterable[str],
        budget: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """Rank unapproved scaffolds seen in a discovery batch, within budget.

        Proposals are *not* admitted: the caller must approve them explicitly,
        which is the whole point of P3.
        """
        limit = self.budget_per_round if budget is None else budget
        seen: Dict[str, Dict[str, object]] = {}
        for smi in smiles:
            info = classify(smi, self)
            scaffold = info["scaffold"]
            if not scaffold or info["verdict"] not in ("unregistered_core",
                                                       "approved_scaffold"):
                continue
            if self.is_approved(scaffold):
                continue
            rec = seen.setdefault(scaffold, {"scaffold": scaffold, "count": 0,
                                             "example": smi})
            rec["count"] = int(rec["count"]) + 1
        ranked = sorted(seen.values(), key=lambda r: (-int(r["count"]),
                                                      str(r["scaffold"])))
        return ranked[: max(0, limit)]


def generation_report(
    smiles: Iterable[str],
    ledger: Optional[ScaffoldLedger] = None,
    approved_cores: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """P4 summary for one generation (or any batch) of generated molecules."""
    ledger = ledger or ScaffoldLedger()
    cores = tuple(approved_cores or ledger.registered_cores)
    smiles = list(smiles)

    verdicts: Counter = Counter()
    core_counts: Counter = Counter()
    scaffolds: set = set()
    ring_hist: Counter = Counter()
    unapproved: Counter = Counter()
    unparsable = 0
    for smi in smiles:
        info = classify(smi, ledger)
        verdict = str(info["verdict"])
        verdicts[verdict] += 1
        if verdict == "unparsable":
            unparsable += 1
            continue
        scaffold = info["scaffold"]
        if scaffold:
            scaffolds.add(str(scaffold))
        core = info["core"]
        core_counts[str(core) if core else "none"] += 1
        for size in info["ring_sizes"]:  # type: ignore[union-attr]
            ring_hist[int(size)] += 1
        if verdict in ("unregistered_core", "approved_scaffold",
                      "external_ring_extension", "multi_core"):
            if not ledger.is_approved(str(scaffold)):
                unapproved[str(scaffold)] += 1

    total = max(1, len(smiles))
    accepted = verdicts["registered_core"] + verdicts["approved_scaffold"]
    escapes = (verdicts["unregistered_core"] + verdicts["external_ring_extension"]
               + verdicts["multi_core"])
    return {
        "molecules": len(smiles),
        "unique_scaffolds": len(scaffolds),
        "verdicts": dict(verdicts),
        "core_counts": dict(core_counts),
        "ring_sizes": dict(sorted(ring_hist.items())),
        "unapproved_scaffolds": dict(unapproved.most_common()),
        "unapproved_scaffold_count": len(unapproved),
        "unparsable": unparsable,
        "multi_core": verdicts["multi_core"],
        "effective_yield": accepted / total,
        "within_registered_cores": escapes == 0,
        "stop": escapes > 0,
        "approved_cores": list(cores),
    }


def should_stop(report: Mapping[str, object]) -> bool:
    """Stop/rollback condition: unapproved scaffolds entered the pool."""
    return bool(report.get("stop"))
