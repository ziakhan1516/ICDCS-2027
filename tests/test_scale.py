"""The fast derivation must return exactly what the first one returned, and leave the shared graph untouched."""
from itertools import permutations

import networkx as nx

from debategraph.config import TrustConfig
from debategraph.replication import derived, read_key
from debategraph.scale import KeyReader
from debategraph.trust import TrustGate

from test_replication import edge, setup

KEY = ("ana", "born in")


def test_fast_derivation_matches_the_first_one():
    base, claims = setup(); gate = TrustGate(TrustConfig()); r = KeyReader(base, gate)
    # a claim older than the others, a restatement, and an object that no other fact mentions
    claims = claims + [edge("w3", "Ana", "born in", "Quito", 5, "F"), edge("w4", "Ana", "born in", "Oslo", 50, "G")]
    before = nx.to_dict_of_dicts(r.g)
    for n in range(1, len(claims) + 1):
        for some in permutations(claims, n):
            for rank in ("default", "trust"):
                slow, E = read_key(derived(base, list(some), gate), KEY, rank); (fast, F), = r.replay(KEY, list(some), (rank,))
                assert (slow and slow.as_prompt()) == (fast and fast.as_prompt()) and E == F
    assert nx.to_dict_of_dicts(r.g) == before


def test_cached_text_depends_on_the_set_only():
    base, claims = setup(); r = KeyReader(base, TrustGate(TrustConfig()))
    texts = {r.text(KEY, {e.edge_id: e for e in order}) for order in permutations(claims)}
    assert len(texts) == 1 and len(r.cache) == 1
    assert r.text(KEY, {e.edge_id: e for e in claims[:2]}) not in texts and len(r.cache) == 2
