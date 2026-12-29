"""Eval corpora. A slice name identifies its corpus, so nothing else needs a corpus flag.

LoCoMo (dialogue) is the primary corpus; HotpotQA-distractor (documents) is the external
validity check. Both produce `EvalItem`s and `Episode`s against the same contract, so
everything downstream -- store, gate, resolver, router, metrics -- is corpus-agnostic.
"""
from . import hotpotqa, locomo
from .locomo import EvalItem, SLICES as LOCOMO_SLICES, conversation_episodes, load_locomo

# slice name -> module that owns it
_OWNER = {**{name: locomo for name in locomo.SLICES},
          **{name: hotpotqa for name in hotpotqa.SLICES}}

SLICES = dict(_OWNER)


def owner(slice_name: str):
    if slice_name not in _OWNER:
        raise KeyError(f"unknown slice {slice_name!r}; known: {sorted(_OWNER)}")
    return _OWNER[slice_name]


def load_slice(slice_name: str, n_items: int, seed: int = 0) -> list[EvalItem]:
    return owner(slice_name).load_slice(slice_name, n_items, seed)


def slice_stats(slice_name: str) -> dict:
    return owner(slice_name).slice_stats(slice_name)


__all__ = ["EvalItem", "SLICES", "LOCOMO_SLICES", "load_locomo", "load_slice",
           "conversation_episodes", "slice_stats", "owner", "locomo", "hotpotqa"]
