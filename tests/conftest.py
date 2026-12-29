import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from debategraph.config import load_config
from debategraph.contract import Edge, Episode, SourceType
from debategraph.store import MemoryStore

DAY = 86400.0
T0 = 1_683_000_000.0

# A tiny synthetic conversation: enough structure for traversal, conflict and gating
# tests, with no LLM or network involvement.
_TURNS = [
    ("D1:1", "Caroline", "I joined the LGBTQ support group in Ashford last week.", 0),
    ("D1:2", "Melanie", "That is great. I started painting sunrises again.", 0),
    ("D2:1", "Caroline", "I researched adoption agencies in Ashford yesterday.", 7),
    ("D2:2", "Melanie", "The charity race raised awareness for mental health.", 7),
    ("D3:1", "Caroline", "I adopted a dog called Pepper from the shelter.", 21),
    ("D3:2", "Melanie", "Ashford has a new community centre.", 21),
]
_TRIPLES = [
    ("D1:1", "Caroline", "joined", "LGBTQ support group"),
    ("D1:1", "LGBTQ support group", "located in", "Ashford"),
    ("D1:2", "Melanie", "paints", "sunrises"),
    ("D2:1", "Caroline", "researched", "adoption agencies"),
    ("D2:2", "charity race", "raised awareness for", "mental health"),
    ("D3:1", "Caroline", "adopted", "Pepper"),
    ("D3:1", "Pepper", "is a", "dog"),
    ("D3:2", "Ashford", "has", "community centre"),
]


@pytest.fixture
def cfg():
    return load_config(None, n_items=4, backend="hybrid")


@pytest.fixture
def store():
    s = MemoryStore("conv-test")
    for dia_id, speaker, text, day in _TURNS:
        s.episodes[f"conv-test/{dia_id}"] = Episode(
            episode_id=f"conv-test/{dia_id}",
            text=f"{speaker}: {text}",
            agent_id=speaker,
            t_valid=T0 + day * DAY,
            source_type=SourceType.DIALOGUE,
            scope="conv-test",
            meta={"session": f"session_{dia_id[1]}", "dia_id": dia_id,
                  "speaker": speaker},
        )
    day_of = {t[0]: t[3] for t in _TURNS}
    for i, (dia_id, h, r, t) in enumerate(_TRIPLES):
        ts = T0 + day_of[dia_id] * DAY
        eid = f"conv-test/{dia_id}#e{i}"
        s.edges[eid] = Edge(edge_id=eid, head=h, rel=r, tail=t, agent_id="corpus",
                            t_ingested=ts, t_valid=ts, rho_trust=0.6,
                            source_type=SourceType.DIALOGUE,
                            support_set=(f"conv-test/{dia_id}",),
                            episode_id=f"conv-test/{dia_id}", scope="conv-test",
                            text=s.episodes[f"conv-test/{dia_id}"].text)
    return s
