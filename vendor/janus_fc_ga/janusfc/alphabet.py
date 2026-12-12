"""SELFIES alphabet.

JANUS mutates SELFIES strings, so every token in its alphabet can end up in a child
molecule.  The library default is `selfies.get_semantic_robust_alphabet()` — ~61
tokens including charged `expl` states, bare S/P and iodine.  Those charged states
are the documented root cause of the chemically absurd offspring seen in the first
rounds (O–Cl hypochlorites, P=C phosphaalkenes), i.e. the single largest garbage
source, and narrowing the alphabet is the only fix that needs no JANUS source change.

This module ships **one** curated alphabet: the default minus charged states, iodine,
and triple branching.  Everything else — ring closures, oxygen, sulfur — is kept.

A bug worth knowing about: an earlier version of this alphabet also dropped
``[S]``/``[=S]``/``[#S]`` in the belief that they were "bare sulfur" junk tokens.
They are the sulfur atom in thiophene, so that version silently made every
S-heterocycle unspellable — inconsistent with a seed set that contained thiophene.
"""
from __future__ import annotations

_DROP_SUBSTR = ("+1expl", "-1expl")
# Deliberately kept: [S], [=S], [#S] — the sulfur atom and its bond forms.  The
# historical version dropped them and thereby made thiophene (a legitimate SAM
# substituent) unspellable; see docs/workflow.md, pit 13.
_DROP_TOKENS = {"[I]"}


def build_alphabet() -> list[str]:
    """Curated SELFIES alphabet, sorted."""
    import selfies as sf

    full = sorted(sf.get_semantic_robust_alphabet())
    drop = {t for t in full if any(x in t for x in _DROP_SUBSTR)}
    drop |= {t for t in _DROP_TOKENS if t in full}
    drop |= {t for t in full if t.startswith("Branch3")}
    return [t for t in full if t not in drop]


def describe() -> str:
    import selfies as sf
    return (f"alphabet: {len(build_alphabet())} tokens "
            f"(library default {len(sf.get_semantic_robust_alphabet())})")
