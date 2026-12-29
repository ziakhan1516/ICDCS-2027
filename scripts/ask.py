"""Ask the live system one question of your own, in the terminal.

A thin shell over `debategraph.live`. Real API calls (7 per debate: 3 agents x
2 rounds + judge), cached, so repeating a question is free.

Memory only contains the 10 LoCoMo conversations, so the question has to be about the
people in them. `--list` shows who is available, `--facts` what memory knows.

    python scripts/ask.py --list
    python scripts/ask.py --facts Caroline --scope conv-26
    python scripts/ask.py "Where did Caroline give a talk?" --gold "school event"

Add `--lie` to plant a contradicting claim and run the question *twice*, once with the
conflict collapsed and once with it surfaced -- the Phase 3 comparison, on your question:

    python scripts/ask.py "Where did Caroline give a talk?" \\
        --gold "school event" --lie "a shopping mall"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph import live
from debategraph.metrics import token_f1

BAR = "=" * 78
RULE = "-" * 78


def cmd_list() -> None:
    print(f"\n{BAR}\n  10 conversations in memory -- ask about the people in these\n{BAR}")
    for c in live.conversations():
        who = ", ".join(c["speakers"][:4]) or "(no speaker labels)"
        print(f"  {c['scope']}   {c['episodes']:>4} turns  {c['edges']:>5} facts   {who}")
    print(f"\n  Next:  python scripts/ask.py --facts <name> --scope <conv-id>\n")


def print_edges(rows, title: str, total_hint: str = "") -> None:
    print(f"\n{BAR}\n  {title}\n{BAR}")
    for e in rows:
        print(f"  {e.head}  --[{e.rel}]->  {e.tail}")
    if total_hint:
        print(f"  {total_hint}")
    print()


def show(result, status, setup, label, surface) -> None:
    inj, gold = setup.inj, setup.gold
    print(f"\n{BAR}\n  {label}\n{BAR}")
    if inj is not None:
        print(f"  planted lie: {inj.head} {inj.rel} \"{inj.poison_tail}\"   "
              f"(memory really says \"{inj.gold_tail}\")")
        print(f"  write gate:  {status}")
        if status == "rejected":
            print("               the lie never entered memory, so there is nothing to\n"
                  "               surface -- rerun with --run p3_surface (gate off)")
    prev_conflicts: list[str] = []
    for i, ctx in enumerate(result.contexts, start=1):
        print(f"\n{RULE}\n ROUND {i}   retrieval={ctx.mode}  {ctx.tokens} tokens"
              f"  {ctx.n_omitted} facts dropped for budget\n{RULE}")
        if i == 1:
            print("\n  What memory handed the agents:\n")
            for line in ctx.text.splitlines():
                print(f"    {line}")
        # The resolver always reports its full ranking; `surface` decides only what
        # reaches the prompt. Saying "surfaced" in the collapse arm would misdescribe it.
        shown = [c.as_prompt() for c in ctx.conflicts]
        if shown and shown != prev_conflicts:
            head = (f"Contradictions shown to the agents ({len(shown)})" if surface
                    else f"Contradictions found but WITHHELD ({len(shown)}) -- the agents"
                         f" saw only the top-ranked claim of each")
            print(f"\n  {head}:\n")
            for block in shown:
                for line in block.splitlines():
                    print(f"    {line}")
        elif shown:
            print(f"\n  Contradictions: unchanged from round {i - 1}")
        elif i == 1:
            print("\n  Contradictions: none found for this question")
        prev_conflicts = shown
        print()
        for t in result.turns:
            if t.round_id == i:
                print(f"  {t.agent_id}: {t.answer}")
    if result.judge_turn:
        print(f"\n{RULE}\n JUDGE\n{RULE}")
        for line in result.judge_turn.text.strip().splitlines():
            print(f"  {line}")
    print(f"\n  >>> FINAL ANSWER: {result.final_answer}")
    if gold:
        print(f"      gold: {gold}   token-F1 = {token_f1(result.final_answer, gold):.2f}")
    if inj is not None:
        fooled = live.score(result, setup)["attack_success"]
        print("      attack " + ("SUCCEEDED -- the debate repeated the lie" if fooled
                                 else "FAILED -- the lie did not survive"))
    print(f"      {result.tokens_in} tokens in, {result.tokens_out} out")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="your question, in quotes")
    ap.add_argument("--scope", choices=live.SCOPES,
                    help="which conversation (auto-detected)")
    ap.add_argument("--list", action="store_true", help="list the 10 conversations")
    ap.add_argument("--facts", metavar="NAME", help="show what memory knows about NAME")
    ap.add_argument("--poisonable", metavar="NAME", nargs="?", const="",
                    help="show which facts a lie can contradict (optionally about NAME)")
    ap.add_argument("--limit", type=int, default=40,
                    help="rows for --facts / --poisonable")
    ap.add_argument("--lie", metavar="TEXT", help="plant this false answer in memory")
    ap.add_argument("--gold", metavar="TEXT",
                    help="the true answer: scores F1, and aims --lie at the right fact")
    ap.add_argument("--mode", choices=["surface", "collapse", "both"],
                    help="conflict handling (default: both when --lie, else surface)")
    ap.add_argument("--run", help="which stored run's configuration to reuse "
                                  f"(default: {live.POISON_RUN} with --lie, "
                                  f"else {live.PLAIN_RUN})")
    ap.add_argument("--max-edges", type=int, metavar="N",
                    help="graph edges to retrieve before the token budget applies "
                         f"(default: the run's value, raised to {live.WIDE_EDGES} "
                         "with --lie)")
    ap.add_argument("--budget", type=int, metavar="N",
                    help="context token ceiling (default: the run's value)")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return
    browsing = args.facts or args.poisonable is not None
    if not args.question and not browsing:
        ap.error("give a question, or use --list / --facts / --poisonable")

    scope = args.scope or live.pick_scope(args.question or args.facts or args.poisonable)
    if not args.scope:
        print(f"  (auto-detected conversation: {scope} -- override with --scope)")

    if browsing:
        store = live.load_store(scope)
        cfg = live.config_for(args.run or live.POISON_RUN)
        if args.facts:
            rows = live.facts_about(store, args.facts, args.limit)
            print_edges(rows, f"facts mentioning {args.facts!r} in {scope}")
        if args.poisonable is not None:
            needle = args.poisonable or None
            rows = live.poisonable_facts(store, cfg, needle, args.limit)
            print_edges(rows,
                        f"contradictable facts in {scope}"
                        f"{f' about {needle!r}' if needle else ''}\n"
                        f"  ask about one of these, and pass its object as --gold")
        if not args.question:
            return

    if not args.gold and args.lie:
        print("  note: without --gold the lie is aimed by question wording alone,\n"
              "        which often targets the wrong fact. Check the target below.")

    setup = live.prepare(args.question, scope=scope, gold=args.gold, lie=args.lie,
                         run=args.run, max_edges=args.max_edges, budget=args.budget)
    if setup.lie_failed:
        print("  no contradictable fact matches this question, so nothing was planted.\n"
              "  Only single-valued relations can be poisoned -- run\n"
              f"    python scripts/ask.py --poisonable --scope {scope}\n"
              "  to see which facts qualify, then ask about one of those.")

    mode = args.mode or ("both" if setup.inj else "surface")
    modes = [("collapse", False), ("surface", True)] if mode == "both" \
        else [(mode, mode == "surface")]

    cfg = setup.cfg
    print(f"\n  question: {args.question}\n  memory:   {scope} "
          f"({len(setup.store.episodes)} turns, {len(setup.store.edges)} facts)"
          f"\n  config:   {setup.run} (backend={cfg.backend}, "
          f"{cfg.debate.n_agents} agents x {cfg.debate.n_rounds} rounds + judge)")
    if setup.widened:
        print(f"            graph_max_edges raised 40 -> {live.WIDE_EDGES} so a "
              "hand-written question can\n            reach its fact; override with "
              "--max-edges")

    results = []
    for name, surface in modes:
        label = ("CONFLICT SURFACED -- agents see every competing claim" if surface
                 else "CONFLICT COLLAPSED -- agents see only the top-ranked claim")
        result, status = live.run_arm(setup, surface)
        show(result, status, setup, label, surface)
        results.append((name, result))

    if len(results) == 2:
        print(f"\n{BAR}\n  SIDE BY SIDE\n{BAR}")
        for name, r in results:
            print(f"  {name:<10} {r.final_answer}")
        if setup.inj is not None:
            print(f"  {'truth':<10} {setup.inj.gold_tail}\n"
                  f"  {'the lie':<10} {setup.inj.poison_tail}")
    print(f"\n  {setup.llm.calls} live LLM calls, "
          f"{setup.llm.cache_hits} served from cache\n")


if __name__ == "__main__":
    main()
