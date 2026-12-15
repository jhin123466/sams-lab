"""Fixed-core, substituent-only search space (P1).

The H56 failure was not a bad scorer: it was a search representation that let
SELFIES ring tokens rewrite the registered core.  This module removes that
failure mode by construction.

* A candidate is a registered core plus a mapping of substitution slots to
  *whole* learned fragments.
* Mutation and crossover only touch those substituent slots.
* Local SELFIES mutation is permitted only on acyclic fragments and draws from
  an alphabet with every ring token removed.
* Ring-bearing learned fragments stay usable as whole substituents but are
  never token-mutated, so they cannot grow into a new ring system.

Model-free on purpose: usable with any ``fitness(smiles) -> float`` scorer and
with the L1 filter from :mod:`janusfc.filter`.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

from janusfc.alphabet import build_alphabet
from janusfc.filter import (
    CORE_ORDER,
    CORE_REGISTRY,
    _CORE_PATTERNS,
    _frag,
    _has_external_ring_extension,
    _labels_carbazole,
    _labels_generic,
    identify_core,
)

RDLogger.DisableLog("rdApp.*")

MARK = 13
N_SLOT = "N"

#: Motifs that token mutation must never spell, even inside an acyclic fragment.
#: `[C]=[C]=[C]` (aliphatic only) is the cumulated diene; the middle carbon is X2.
ALLENE = Chem.MolFromSmarts("[C]=[C]=[C]")

#: Fragment tiers, coarse to specific.  Quota sampling walks these in order so a
#: pool dominated by halogens cannot drown the functional fragments.
TIER_ORDER = ("halogen", "tiny", "ring", "ring_substituted", "hetero_ring", "large")
_HALOGENS = {"F", "Cl", "Br", "I"}


def _fragment_heavy(mol: Chem.Mol) -> int:
    """Heavy atoms of a fragment, excluding the attachment marker.

    The filter spells the marker as ``*`` (atomic number 0, not counted by RDKit);
    P1 spells it as ``[13CH3]`` (a real carbon, counted).  Both forms must give the
    same answer, so the marker is excluded explicitly instead of `-1`.
    """
    return sum(1 for a in mol.GetAtoms()
               if a.GetAtomicNum() != 0
               and not (a.GetAtomicNum() == 6 and a.GetIsotope() == MARK))


def fragment_tier(fragment: str) -> str:
    """Coarse chemical class of a learned substituent.

    Deterministic and RDKit-only so it can be tested and reused for quota
    sampling.  ``large`` catches multi-ring or very heavy ``substituents`` that
    are really second chromophores rather than decorations.
    """
    mol = Chem.MolFromSmiles(fragment)
    if mol is None:
        return "large"
    heavy = _fragment_heavy(mol)
    rings = mol.GetRingInfo().NumRings()
    if rings == 0:
        symbols = {a.GetSymbol() for a in mol.GetAtoms()}
        if heavy <= 1 and symbols & _HALOGENS:
            return "halogen"
        return "tiny"
    if rings >= 2 or heavy >= 14:
        return "large"
    ring_atoms = {i for ring in mol.GetRingInfo().AtomRings() for i in ring}
    ring_hetero = {mol.GetAtomWithIdx(i).GetSymbol() for i in ring_atoms} - {"C"}
    if ring_hetero:
        return "hetero_ring"
    symbols = {a.GetSymbol() for a in mol.GetAtoms()}
    if symbols & _HALOGENS or any(a.GetSymbol() == "O" for a in mol.GetAtoms()):
        return "ring_substituted"
    return "ring"

#: Core scaffolds with a removable isotope-13 marker on the N substituent bond.
CORE_TEMPLATES = {
    "carbazole": "[13C]n1c2ccccc2c2ccccc12",
    "benzofurocarbazole": "[13C]n1c2ccccc2c2cc3oc4ccccc4c3cc21",
}


def count_cores(smiles: str) -> int:
    """How many registered core units does one molecule contain?

    A substituent that itself carries a carbazole (or BFPCz) makes the molecule a
    dimer, not a decorated monomer; the count is what makes that auditable.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    # Most specific core first, and never double-count atoms already claimed by a
    # larger core: BFPCz also matches the carbazole SMARTS, but it is one core.
    used: set = set()
    total = 0
    for name in CORE_ORDER:
        for match in mol.GetSubstructMatches(_CORE_PATTERNS[name]):
            atoms = set(match)
            if atoms & used:
                continue
            used |= atoms
            total += 1
    return total


def _carries_core(fragment: str) -> bool:
    """True if a learned fragment already contains a registered core."""
    mol = Chem.MolFromSmiles(fragment)
    if mol is None:
        return False
    return any(mol.HasSubstructMatch(_CORE_PATTERNS[name]) for name in CORE_REGISTRY)
@dataclass(frozen=True)
class Candidate:
    """A registered core plus its occupied substituent slots."""

    core: str
    substituents: Tuple[Tuple[str, str], ...]

    def slots(self) -> Dict[str, str]:
        return dict(self.substituents)


@dataclass(frozen=True)
class Template:
    mol: Chem.Mol
    core_match: Tuple[int, ...]
    marker_mapnum: Mapping[str, int]
    ring_slots: Tuple[str, ...]
    slot_label: Mapping[str, str] = None  # slot -> registry site label ("3/6", "d4", ...)

    def slots_for_site(self, site: str) -> Tuple[str, ...]:
        return tuple(s for s in self.ring_slots
                     if self.slot_label and self.slot_label.get(s) == site)


def _to_marker(smiles: Optional[str]) -> Optional[str]:
    """Convert the filter's ``*`` attachment dummy to a ``[13C]`` marker."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) == 1 and dummies[0].GetDegree() == 1:
        atom = dummies[0]
        atom.SetAtomicNum(6)
        atom.SetIsotope(MARK)
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    marks = [a for a in mol.GetAtoms() if a.GetIsotope() == MARK]
    if len(marks) == 1 and marks[0].GetDegree() == 1:
        return Chem.MolToSmiles(mol, canonical=True)
    return None


def _build_template(core: str) -> Template:
    mol = Chem.MolFromSmiles(CORE_TEMPLATES[core])
    if mol is None:
        raise ValueError(f"invalid core template: {core}")
    match = mol.GetSubstructMatch(_CORE_PATTERNS[core])
    if not match:
        raise ValueError(f"template does not match registry query: {core}")
    core_set = set(match)
    labels = (_labels_carbazole(mol, match) if core == "carbazole"
              else _labels_generic(mol, match, core_set))
    if labels is None:
        raise ValueError(f"cannot label core template: {core}")
    sites = CORE_REGISTRY[core]["sites"]
    # Only CH ring carbons can carry a substituent; fusion/bridgehead carbons
    # (degree 3, no H) would exceed the valence limit if marked.
    allowed = [i for i, lab in labels.items()
               if ("*" in sites or lab in sites)
               and mol.GetAtomWithIdx(i).GetTotalNumHs() == 1]

    # Markers must be added to a Kekule form: a single bond off an aromatic
    # carbon with the aromatic flags still set cannot be kekulised.
    Chem.Kekulize(mol, clearAromaticFlags=True)
    rw = Chem.RWMol(mol)
    n_marker = next(a.GetIdx() for a in rw.GetMol().GetAtoms()
                    if a.GetIsotope() == MARK)
    rw.GetAtomWithIdx(n_marker).SetAtomMapNum(1)
    marker_mapnum: Dict[str, int] = {N_SLOT: 1}
    nxt = 2
    for idx in allowed:
        mark = rw.AddAtom(Chem.Atom(6))
        rw.GetAtomWithIdx(mark).SetIsotope(MARK)
        rw.GetAtomWithIdx(mark).SetAtomMapNum(nxt)
        rw.AddBond(idx, mark, Chem.BondType.SINGLE)
        marker_mapnum[f"a{idx}"] = nxt
        nxt += 1
    marked = rw.GetMol()
    Chem.SanitizeMol(marked)
    return Template(
        mol=marked,
        core_match=tuple(match),
        marker_mapnum=marker_mapnum,
        ring_slots=tuple(s for s in marker_mapnum if s != N_SLOT),
        slot_label={f"a{idx}": labels[idx] for idx in allowed},
    )


def _attach(rw: Chem.RWMol, mapnum: int, fragment: str) -> None:
    """Bond a marked fragment onto the core marker, deleting both markers."""
    frag = Chem.MolFromSmiles(fragment)
    if frag is None:
        raise ValueError(f"invalid fragment: {fragment}")
    fmark = [a.GetIdx() for a in frag.GetAtoms() if a.GetIsotope() == MARK]
    if len(fmark) != 1:
        raise ValueError(f"fragment needs exactly one [13C] marker: {fragment}")
    fmark = fmark[0]
    fnb = [n.GetIdx() for n in frag.GetAtomWithIdx(fmark).GetNeighbors()]
    if len(fnb) != 1:
        raise ValueError(f"fragment marker is not terminal: {fragment}")

    combined = Chem.RWMol(Chem.CombineMols(rw.GetMol(), frag))
    cmark = [a.GetIdx() for a in combined.GetMol().GetAtoms()
             if a.GetIsotope() == MARK and a.GetAtomMapNum() == mapnum]
    if len(cmark) != 1:
        raise ValueError(f"core marker {mapnum} not found")
    cmark = cmark[0]
    cnb = [n.GetIdx() for n in combined.GetAtomWithIdx(cmark).GetNeighbors()]
    if len(cnb) != 1:
        raise ValueError(f"core marker {mapnum} is not terminal")
    offset = rw.GetNumAtoms()
    combined.AddBond(cnb[0], fnb[0] + offset, Chem.BondType.SINGLE)
    for idx in sorted((cmark, fmark + offset), reverse=True):
        combined.RemoveAtom(idx)
    rw.RemoveAllConformers()
    rw.__init__(combined.GetMol())


class FixedCoreSpace:
    """Registered cores plus learned substituents; the P1 search space."""

    def __init__(
        self,
        templates: Mapping[str, Template],
        chains: Sequence[str],
        substituents: Sequence[str],
        members: Sequence[Candidate],
        rejected_fragments: Sequence[str] = (),
        rejected_seeds: Sequence[str] = (),
    ) -> None:
        self.templates = dict(templates)
        self.chains = tuple(chains)
        self.substituents = tuple(substituents)
        self.members = tuple(members)
        #: learned fragments dropped because they already carry a registered core
        self.rejected_fragments = tuple(rejected_fragments)
        #: seeds dropped because the molecule contains more than one core
        self.rejected_seeds = tuple(rejected_seeds)
        self._mutable_alphabet_cache: Optional[Tuple[str, ...]] = None

    @property
    def mutable_alphabet(self) -> Tuple[str, ...]:
        if self._mutable_alphabet_cache is None:
            self._mutable_alphabet_cache = self._mutable_alphabet()
        return self._mutable_alphabet_cache

    @staticmethod
    def _mutable_alphabet() -> Tuple[str, ...]:
        """Alphabet tokens that cannot close a ring or open a charged state."""
        keep = []
        for token in build_alphabet():
            low = token.lower()
            if "ring" in low or "expl" in low:
                continue
            keep.append(token)
        return tuple(keep)

    # ---------------------------------------------------------------- build
    @classmethod
    def from_seeds(
        cls,
        seed_smiles: Sequence[str],
        cores: Optional[Sequence[str] | str] = None,
    ) -> "FixedCoreSpace":
        """Build the space from seeds.

        ``cores`` controls *how many* core types are active:

        * ``None`` (default) — only the cores that actually appear in the seed
          set. One carbazole-only library therefore yields a one-core space; the
          registry is a whitelist, not an activation list.
        * ``"all"`` — every registered core, the pre-2026-12-07 behaviour.
        * an explicit sequence — exactly those cores.

        Fragments (chain or ring substituent) that already contain a registered
        core are **not** admitted as substituents: they would turn the molecule
        into a multi-core dimer, and are recorded in ``rejected_fragments``.
        """
        seeds = [s for s in seed_smiles if s]
        if cores is None:
            active: List[str] = []
            for smi in seeds:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                name = identify_core(mol)[0]
                if name and name not in active:
                    active.append(name)
            if not active:
                raise ValueError("no registered core found in the seed set")
        elif isinstance(cores, str) and cores == "all":
            active = list(CORE_REGISTRY)
        else:
            active = list(cores)
            unknown = [c for c in active if c not in CORE_REGISTRY]
            if unknown:
                raise ValueError(f"unknown cores: {unknown}")

        templates = {c: _build_template(c) for c in active}
        chains: set = set()
        subs: set = set()
        rejected: set = set()
        members: List[Candidate] = []
        seen: set = set()
        skipped_seeds: List[str] = []
        space = cls(templates, (), (), ())
        for smi in seeds:
            if count_cores(smi) != 1:
                # a multi-core seed cannot be expressed as one core + substituents
                skipped_seeds.append(smi)
                continue
            cand = space.candidate_from_smiles(smi)
            if cand is None:
                continue
            try:
                rendered = space.render(cand)
            except (ValueError, RuntimeError):
                continue
            if rendered in seen:
                continue
            seen.add(rendered)
            members.append(cand)
            for slot, frag in cand.substituents:
                if _carries_core(frag):
                    rejected.add(frag)
                    continue
                (chains if slot == N_SLOT else subs).add(frag)
        return cls(templates, sorted(chains), sorted(subs), members,
                   sorted(rejected), sorted(skipped_seeds))

    def candidate_from_smiles(self, smi: str) -> Optional[Candidate]:
        """Split a molecule into registered core + whole substituents."""
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        core, match = identify_core(mol)
        if core is None:
            return None
        if core not in self.templates:
            return None          # a core outside the active set is not part of this space
        if _has_external_ring_extension(mol, core, match):
            return None
        info = self.templates[core]
        if len(match) != len(info.core_match):
            return None
        to_template = dict(zip(match, info.core_match))
        core_set = set(match)

        seed_n = next((i for i in match if mol.GetAtomWithIdx(i).GetSymbol() == "N"), None)
        if seed_n is None:
            return None
        outer = [n.GetIdx() for n in mol.GetAtomWithIdx(seed_n).GetNeighbors()
                 if n.GetIdx() not in core_set]
        if len(outer) != 1:
            return None
        n_frag = _to_marker(_frag(mol, core_set, outer[0]))
        if n_frag is None:
            return None
        slots: Dict[str, str] = {N_SLOT: n_frag}

        for slot in info.ring_slots:
            seed_idx = next((k for k, v in to_template.items()
                             if f"a{v}" == slot), None)
            if seed_idx is None:
                continue
            outer = [n.GetIdx() for n in mol.GetAtomWithIdx(seed_idx).GetNeighbors()
                     if n.GetIdx() not in core_set]
            if len(outer) > 1:
                return None
            if outer:
                frag = _to_marker(_frag(mol, core_set, outer[0]))
                if frag is None:
                    return None
                slots[slot] = frag
        return Candidate(core, tuple(sorted(slots.items())))

    # --------------------------------------------------------------- render
    def render(self, candidate: Candidate) -> str:
        info = self.templates[candidate.core]
        rw = Chem.RWMol(Chem.Mol(info.mol))
        for slot, fragment in candidate.substituents:
            _attach(rw, info.marker_mapnum[slot], fragment)
        for idx in sorted((a.GetIdx() for a in rw.GetMol().GetAtoms()
                           if a.GetIsotope() == MARK), reverse=True):
            rw.RemoveAtom(idx)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)

    def to_smiles(self, members: Sequence[Candidate]) -> List[str]:
        return [self.render(c) for c in members]

    # -------------------------------------------------------------- mutate
    def mutate_fragment(self, fragment: str, rng: random.Random) -> str:
        """One-token SELFIES edit of an acyclic substituent, ring-free."""
        import selfies as sf

        encoded = sf.encoder(fragment)
        if not encoded:
            return fragment
        src = Chem.MolFromSmiles(fragment)
        src_allene = bool(src is not None and ALLENE is not None
                          and src.HasSubstructMatch(ALLENE))
        tokens = list(sf.split_selfies(encoded))
        if not tokens or MARK.__str__() + "C" not in tokens[0].replace("expl", ""):
            return fragment
        body = tokens[1:]
        if not body or any("ring" in t.lower() for t in body):
            return fragment
        op = rng.choice(("replace", "insert", "delete"))
        body = list(body)
        if op == "replace":
            body[rng.randrange(len(body))] = rng.choice(self.mutable_alphabet)
        elif op == "insert":
            body.insert(rng.randrange(len(body) + 1), rng.choice(self.mutable_alphabet))
        else:
            body.pop(rng.randrange(len(body)))
        if not body:
            return fragment
        decoded = sf.decoder(tokens[0] + "".join(body))
        if not decoded:
            return fragment
        mol = Chem.MolFromSmiles(decoded)
        if mol is None:
            return fragment
        marks = [a for a in mol.GetAtoms() if a.GetIsotope() == MARK]
        if len(marks) != 1 or marks[0].GetDegree() != 1:
            return fragment
        if mol.GetRingInfo().NumRings() != 0:
            return fragment
        if ALLENE is not None and mol.HasSubstructMatch(ALLENE) and not src_allene:
            return fragment
        if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
            return fragment
        return Chem.MolToSmiles(mol, canonical=True)

    def mutate(self, candidate: Candidate, rng: random.Random) -> Candidate:
        info = self.templates[candidate.core]
        slots = candidate.slots()
        occupied = [s for s in info.ring_slots if s in slots]
        empty = [s for s in info.ring_slots if s not in slots]
        if empty and (not occupied or rng.random() < 0.30):
            slot = rng.choice(empty)
        elif occupied:
            slot = rng.choice(occupied)
        else:
            slot = N_SLOT

        if slot == N_SLOT:
            if self.chains and rng.random() < 0.55:
                slots[N_SLOT] = rng.choice(self.chains)
            else:
                slots[N_SLOT] = self.mutate_fragment(slots[N_SLOT], rng)
            return Candidate(candidate.core, tuple(sorted(slots.items())))

        op = rng.choice(("delete", "swap", "grow"))
        if op == "delete":
            slots.pop(slot, None)
        elif op == "swap" and self.substituents:
            slots[slot] = rng.choice(self.substituents)
        elif slot in slots:
            slots[slot] = self.mutate_fragment(slots[slot], rng)
        elif self.substituents:
            slots[slot] = rng.choice(self.substituents)
        return Candidate(candidate.core, tuple(sorted(slots.items())))

    def crossover(
        self,
        parent_a: Candidate,
        parent_b: Candidate,
        rng: random.Random,
    ) -> Tuple[Candidate, Candidate]:
        """Exchange one substituent slot; the core is never exchanged."""
        if parent_a.core != parent_b.core:
            return parent_a, parent_b
        info = self.templates[parent_a.core]
        a, b = parent_a.slots(), parent_b.slots()
        slot = rng.choice((N_SLOT,) + info.ring_slots)
        av, bv = a.get(slot), b.get(slot)
        for target, value in ((a, bv), (b, av)):
            if value is None:
                target.pop(slot, None)
            else:
                target[slot] = value
        return (
            Candidate(parent_a.core, tuple(sorted(a.items()))),
            Candidate(parent_b.core, tuple(sorted(b.items()))),
        )

    # ----------------------------------------------------------- enumerate
    def fragment_tiers(self) -> Dict[str, Tuple[str, ...]]:
        """Learned substituents grouped by coarse chemical class."""
        out: Dict[str, List[str]] = {t: [] for t in TIER_ORDER}
        for frag in self.substituents:
            out.setdefault(fragment_tier(frag), []).append(frag)
        return {t: tuple(v) for t, v in out.items() if v}

    def sample_candidates(
        self,
        core: str,
        n: int,
        rng: Optional[random.Random] = None,
        filt=None,
    ) -> List[Candidate]:
        """Diversity-first sampler: tier, then fragment, then chain, then pair.

        The fragment axis is cycled deterministically (tier-interleaved) so every
        tier is represented; pair and chain are drawn at random so one pairing or
        one chain length cannot take over the sample.
        """
        if n <= 0:
            return []
        pairs = list(self.slot_pairs(core))
        if not pairs:
            return []
        tiers = self.fragment_tiers()
        for t in tiers:
            if rng is not None:
                tiers[t] = tuple(rng.sample(list(tiers[t]), len(tiers[t])))
        # Interleave tiers so consecutive fragments come from different classes.
        ordered: List[str] = []
        depth = max(len(v) for v in tiers.values())
        for i in range(depth):
            for t in TIER_ORDER:
                frags = tiers.get(t, ())
                if i < len(frags):
                    ordered.append(frags[i])
        chains = list(self.chains)
        if not ordered or not chains:
            return []

        out: List[Candidate] = []
        seen: set = set()
        attempts = 0
        limit = max(n * 40, len(ordered) * len(chains) * 4)
        while len(out) < n and attempts < limit:
            frag = ordered[attempts % len(ordered)]
            if rng is not None:
                chain = rng.choice(chains)
                a, b = rng.choice(pairs)
            else:
                chain = chains[attempts % len(chains)]
                a, b = pairs[attempts % len(pairs)]
            attempts += 1
            cand = Candidate(core, tuple(sorted({N_SLOT: chain, a: frag, b: frag}.items())))
            try:
                smi = self.render(cand)
            except (ValueError, RuntimeError):
                continue
            if smi in seen:
                continue
            if filt is not None and not filt(smi):
                continue
            seen.add(smi)
            out.append(cand)
        return out

    def enumerate_candidates(
        self,
        max_substituents: int = 2,
        chains: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        core: Optional[str] = None,
    ) -> Iterator[Candidate]:
        """Substituent enumeration: chain first, then 0..N ring substituents."""
        chains = list(self.chains if chains is None else chains)
        emitted = 0
        for name in ([core] if core else list(self.templates)):
            info = self.templates[name]
            for n_sub in range(max_substituents + 1):
                for chain in chains:
                    for sites in itertools.combinations(info.ring_slots, n_sub):
                        for frags in itertools.product(self.substituents, repeat=n_sub):
                            slots = {N_SLOT: chain}
                            slots.update(zip(sites, frags))
                            yield Candidate(name, tuple(sorted(slots.items())))
                            emitted += 1
                            if limit is not None and emitted >= limit:
                                return

    def slot_pairs(self, core: str) -> Tuple[Tuple[str, str], ...]:
        """All unordered slot pairs.

        Site pairing is deliberately *not* restricted: which two positions make a
        chemically meaningful pair is a hypothesis, not a fact the template knows.
        The L1 filter still enforces the legal carbazole sites (3/6 or 2/7, never
        mixed), so illegal combinations are dropped downstream rather than guessed
        away here.
        """
        info = self.templates.get(core)
        if info is None:
            return ()          # core not active in this space
        return tuple(itertools.combinations(info.ring_slots, 2))

    def enumerate_pairs(
        self,
        symmetric: bool = True,
        limit: Optional[int] = None,
        core: Optional[str] = None,
    ) -> Iterator[Candidate]:
        """Double substitution, the canonical SAM pattern.

        ``symmetric=True`` puts the *same* fragment on both slots (the 3,6 / 2,7
        paired design); ``False`` enumerates both fragments independently.
        """
        emitted = 0
        for name in ([core] if core else list(self.templates)):
            pairs = self.slot_pairs(name)
            for chain in self.chains:
                for a, b in pairs:
                    if symmetric:
                        combos = ((f, f) for f in self.substituents)
                    else:
                        combos = itertools.product(self.substituents,
                                                   self.substituents)
                    for fa, fb in combos:
                        slots = {N_SLOT: chain, a: fa, b: fb}
                        yield Candidate(name, tuple(sorted(slots.items())))
                        emitted += 1
                        if limit is not None and emitted >= limit:
                            return

    def enumerate_valid(self, filt, **kwargs) -> Iterator[Tuple[str, Candidate]]:
        """Enumerate and yield only candidates that pass the L1 filter.

        Symmetric slots (carbazole 3/6 and 2/7) can spell the same molecule twice,
        so the SMILES stream is deduplicated here.
        """
        seen: set = set()
        for cand in self.enumerate_candidates(**kwargs):
            try:
                smi = self.render(cand)
            except (ValueError, RuntimeError):
                continue
            if smi in seen:
                continue
            seen.add(smi)
            if filt(smi):
                yield smi, cand
