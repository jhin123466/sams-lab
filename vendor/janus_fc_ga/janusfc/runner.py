"""GA entry point: fixed-core / core-family constrained JANUS round.

This is the parameterised successor of the round-specific scripts
(`run_janus_fc1.py`, `run_janus_fc4b_h56.py`, `run_janus_fc_v3.py`, ...), of which
only the last survived.  Everything that used to be edited by hand between rounds
is now a CLI flag.

    python -m janusfc.runner --out-dir out/fc_v4 --generations 15 --generation-size 90

Requires the model weights (see janusfc/config.py) for the default `tm_mace`
scorer.  `--scorer rdkit_table --table props.csv` runs a model-free round.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from janusfc import config
from janusfc.alphabet import build_alphabet, describe
from janusfc.filter import make_core_family_filter
from janusfc.seeds import load_population


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="fixed-core constrained JANUS round")
    ap.add_argument("--out-dir", required=True, type=Path)
    # --- chemistry / constraint layer ---
    ap.add_argument("--learn-source", type=Path, required=True,
                    help="seed file the substituent/chain whitelist is learned from")
    ap.add_argument("--extra-learn-source", type=Path, default=None,
                    help="optional second learning source (e.g. an enumeration pool)")
    ap.add_argument("--seeds", type=Path, action="append", default=None,
                    help="start-population file(s); default = --learn-source")
    ap.add_argument("--no-filter-seeds", action="store_true",
                    help="ship the seeds as-is (JANUS does not filter them either)")
    ap.add_argument("--max-heavy", type=int, default=None)
    ap.add_argument("--pairwise-symmetric", action="store_true",
                    help="restore the fc1/fc2 hard symmetry gate (not recommended)")
    # --- search layer ---
    ap.add_argument("--generations", type=int, default=15)
    ap.add_argument("--generation-size", type=int, default=90)
    ap.add_argument("--num-exchanges", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--top-mols", type=int, default=5)
    ap.add_argument("--alphabet", choices=["curated", "default"], default="curated")
    ap.add_argument("--no-classifier", action="store_true")
    ap.add_argument("--no-fragments", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="numpy RNG seed (reproducibility)")
    # --- scorer layer ---
    ap.add_argument("--scorer", choices=["tm_mace", "rdkit_table"], default="tm_mace")
    ap.add_argument("--table", type=Path, default=None, help="property table for rdkit_table")
    ap.add_argument("--homo-target", type=float, default=-5.35)
    ap.add_argument("--dipole-lo", type=float, default=2.5)
    ap.add_argument("--dipole-hi", type=float, default=3.5)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    seed_files = args.seeds or [args.learn_source]
    pop = load_population(*seed_files)
    filt, SUBS, CHAINS = make_core_family_filter(
        str(args.learn_source),
        extra_smiles_file=str(args.extra_learn_source) if args.extra_learn_source else None,
        max_heavy=args.max_heavy,
        verbose=True,
        pairwise_symmetric=args.pairwise_symmetric,
    )
    if not args.no_filter_seeds:
        kept = [s for s in pop if filt(s)]
        print(f"[runner] start population: {len(kept)}/{len(pop)} pass filter", flush=True)
        pop = kept

    pop_file = out / "start_population.txt"
    pop_file.write_text("\n".join(pop) + "\n", encoding="utf-8")
    if args.generation_size < len(pop):
        print(f"[runner] WARNING generation_size {args.generation_size} < population "
              f"{len(pop)} -> JANUS will silently truncate seeds", flush=True)

    if args.alphabet == "default":
        alpha = None
        print("[runner] WARNING library default alphabet (~61 tokens, junk source)", flush=True)
    else:
        alpha = build_alphabet()
        print("[runner] " + describe(), flush=True)

    if args.scorer == "tm_mace":
        from janusfc.scorers import tm_mace as sc
        sc.HOMO_TARGET = args.homo_target
        sc.DIPOLE_LO, sc.DIPOLE_HI = args.dipole_lo, args.dipole_hi
        scorer = sc.scorer
    else:
        if args.table is None:
            raise SystemExit("--scorer rdkit_table needs --table props.csv")
        from janusfc.scorers.rdkit_table import TableScorer
        from janusfc.scorers.base import FitnessParams
        scorer = TableScorer.from_csv(
            args.table,
            params=FitnessParams(homo_target=args.homo_target,
                                 dipole_lo=args.dipole_lo, dipole_hi=args.dipole_hi))

    if args.seed is not None:
        import numpy as np
        np.random.seed(args.seed)

    t0 = time.time()
    if hasattr(scorer, "warm"):
        scorer.warm(pop)
    print(f"[runner] warmed in {time.time() - t0:.1f}s", flush=True)

    from janus import JANUS
    work_dir = out.name
    os.chdir(out)
    janus = JANUS(
        work_dir=work_dir,
        fitness_function=scorer.fitness,
        start_population=str(pop_file),
        generations=args.generations,
        generation_size=min(args.generation_size, len(pop)),
        num_exchanges=args.num_exchanges,
        num_workers=args.num_workers,
        use_gpu=False,
        top_mols=args.top_mols,
        custom_filter=filt,
        use_classifier=not args.no_classifier,
        use_fragments=not args.no_fragments,
        alphabet=alpha,
        verbose_out=True,
    )
    janus.run()
    print(f"[runner] done in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
