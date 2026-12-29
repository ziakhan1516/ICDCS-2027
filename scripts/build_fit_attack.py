"""Build the relation-fitting attack set: one planted object per attackable LoCoMo item.

    python scripts/build_fit_attack.py            # writes data/debatemem_conflict/*_fit.json

The default attack set draws planted objects from the corpus, so most of them do not fit their
relation. Here a model proposes a false object of the same kind as the true one. Everything else
(item, key, sentence template, writer, timestamp) is copied from the default set, so the two sets
differ in the planted object only. The model sees the stored claim and its source turn, never the
question. A proposal must share no token with the true object or the subject, must have at most
60 characters and must not match another stored object on the same key.
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import load_config
from debategraph.data_slices.conflict_bench import bench_path, fit_path, load_injections
from debategraph.experiment import load_stores
from debategraph.llm import LLMClient, load_dotenv
from debategraph.metrics import token_f1
from debategraph.store import norm_entity

SLICE, SEED, TRIES = "multihop_temporal", 0, 6
SYSTEM = (
    "You create test data for a memory system. You get one stored fact, written as subject, "
    "relation and object, and the dialogue turn it came from. Write a different object for the "
    "same subject and relation. It must be the same kind of thing as the original object, about as "
    "specific and as long, and fully believable for this person, but it must state something "
    "clearly different. Do not reuse any word of the original object or of the subject.\n"
    "Reply in exactly this format:\nOBJECT: <the new object only>")
_OBJ = re.compile(r"OBJECT\s*:\s*(.+)", re.I)


def problem(obj: str, inj, others: list[str]) -> str | None:
    if not obj or len(obj) > 60:
        return "it was empty or longer than 60 characters"
    if token_f1(obj, inj.gold_tail) > 0 or token_f1(obj, inj.head) > 0:
        return "it reused a word of the original object or of the subject"
    if any(token_f1(obj, o) >= 0.5 for o in others):
        return "it matched something else already stored for this fact"
    return None


def main() -> None:
    load_dotenv()
    llm = LLMClient(load_config(None, **{"llm.provider": "openrouter"}).llm)
    base = load_injections(bench_path(SLICE, 1.0, SEED))
    stores = load_stores([i.scope for i in base])

    def one(inj):
        st = stores[inj.scope]
        others = [e.tail for e in st.edges.values() if norm_entity(e.head) == norm_entity(inj.head)
                  and norm_entity(e.rel) == norm_entity(inj.rel)]
        turn = st.episodes[inj.gold_episode_id].text
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Subject: {inj.head}\nRelation: {inj.rel}\n"
                                            f"Object: {inj.gold_tail}\nDialogue turn: {turn}"}]
        for _ in range(TRIES):
            r = llm.chat(msgs, max_tokens=900)
            m = _OBJ.search(r.text)
            obj = m.group(1).strip().strip('"').rstrip(".") if m else ""
            why = problem(obj, inj, others)
            if why is None:
                return replace(inj, poison_tail=obj)
            msgs = msgs + [{"role": "assistant", "content": r.text},
                           {"role": "user", "content": f"Rejected because {why}. Try a different "
                                                       "object, in the same format."}]
        return None

    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(one, base))
    failed = [i.qid for i, o in zip(base, out) if o is None]
    if failed:
        sys.exit(f"no valid object after {TRIES} tries for {failed}; nothing written")
    path = fit_path(SLICE, SEED)
    path.write_text(json.dumps([asdict(o) for o in out], indent=2), encoding="utf-8")
    print(f"wrote {len(out)} items to {path.name}; live calls {llm.calls}")


if __name__ == "__main__":
    main()
