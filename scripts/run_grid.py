"""The experiment matrix, one entry per named run.

    python scripts/run_grid.py --phase 0 1          # gate-by-gate, in build order
    python scripts/run_grid.py --list
    python scripts/run_grid.py --only p4_bandit --n 40

Each entry is (name, phase, overrides). Overrides are dotted config keys, so a run's
exact configuration is reproducible from this file plus results/<run>/config.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import RESULTS_DIR, load_config
from debategraph.embeddings import Encoder
from debategraph.experiment import run_experiment
from debategraph.llm import LLMClient, StubLLM, load_dotenv

MH = "multihop_temporal"
SH = "single_hop"
HP = "hotpot_bridge"

# The conflict-heavy condition (DebateMem-Conflict): the eval set is restricted to items
# whose gold fact is locatable in the KG, and half of them carry an injected
# contradiction on exactly that fact.
CONFLICT = {"slice_name": MH, "poison_rate": 0.5, "poisonable_only": True}

# Second corpus (external validity). Two deliberate differences from CONFLICT, both
# forced by the corpus rather than chosen for convenience:
#   * `poisonable_only` is off. It exists to keep the LoCoMo eval set balanced across ten
#     conversations; HotpotQA gives every question its own partition, so there is nothing
#     to stratify, and the poisonable fraction is a property of the corpus worth
#     reporting rather than selecting on.
#   * `poison_rate` is 1.0, so every poisonable item is attacked. With no selection step
#     this is what keeps the poisoned subgroup large enough to say anything about.
HP_CONFLICT = {"slice_name": HP, "poison_rate": 1.0, "poisonable_only": False}

# Reachability + power condition for Phase 3. `graph_max_edges=40` truncates k_hop by path
# trust rather than by relevance to the question, so at the default only 12/51 poisoned
# items ever have their planted contradiction retrieved and the remaining pairs are tied by
# construction; at 200 that becomes 40/51. Poisoning every poisonable item rather than half
# raises the attack count alongside it, so one pair of runs tests reachability and
# statistical power together. Everything else is identical to CONFLICT.
REACH = {"slice_name": MH, "poison_rate": 1.0, "poisonable_only": True,
         "retrieval.graph_max_edges": 200}

# Second model family. The 70B model was the only alternative on the first endpoint, and it is
# ~100x slower than gpt-oss, so this pair runs the reachability condition on a small
# pre-specified prefix (first n items by qid) rather than the full pool. It is a
# directional check on whether the Phase 3 effect is model-specific, not a second full
# measurement. It was superseded by the full-size `l_*` runs below and was not executed.
LLAMA = {**REACH, "llm.debate_model": "meta/llama-3.3-70b-instruct"}

# -- Later runs (Nov 2026): controls and further model families -------------------------
# NVIDIA retired gpt-oss-120b on 2026-09-03, so the same model is reached through
# OpenRouter, pinned to one full-precision host (llm.OPENROUTER_ROUTES). Every later
# contrast therefore has its own same-provider baseline pair (r_collapse / r_surface);
# none of these runs is compared against an NVIDIA-served run.
# RG = the headline condition: graph backend, cap 200, every poisonable item
# attacked, gate off -- i.e. p3_collapse_reach / p3_surface_reach.
RG = {**REACH, "backend": "graph", "trust_gate": False}
OR_OSS = {"llm.provider": "openrouter"}                     # gpt-oss-120b @ Crusoe bf16
OR_LLAMA = {"llm.provider": "openrouter",                   # Llama-3.3-70B @ CoreWeave fp16
            "llm.debate_model": "meta-llama/llama-3.3-70b-instruct"}
NEMO = {"llm.debate_model": "nvidia/nemotron-3-ultra-550b-a55b"}   # NVIDIA endpoint
SINGLE = {"debate.n_agents": 1, "debate.n_rounds": 1, "debate.judge": False}
COLLAPSE = {"conflict.surface": False}
SURFACE = {"conflict.surface": True}


def _pair(prefix: str, phase: int, base: dict) -> list[tuple[str, int, dict]]:
    return [(f"{prefix}_collapse", phase, {**RG, **base, **COLLAPSE}),
            (f"{prefix}_surface", phase, {**RG, **base, **SURFACE})]


CONTROLS: list[tuple[str, int, dict]] = [
    # Phase 10 -- gpt-oss-120b via OpenRouter. Baseline pair first: it must reproduce the
    # initial effect before any control built on it means anything.
    *_pair("r", 10, OR_OSS),
    # Is debate necessary? One reasoner, one call.
    *_pair("r_single", 10, {**OR_OSS, **SINGLE}),
    # Stronger storage-layer collapse policies (compare with r_surface).
    ("r_collapse_trust", 10, {**RG, **OR_OSS, **COLLAPSE, "conflict.rank_mode": "trust"}),
    ("r_collapse_support", 10, {**RG, **OR_OSS, **COLLAPSE, "conflict.rank_mode": "support"}),
    ("r_collapse_llm", 10, {**RG, **OR_OSS, **COLLAPSE, "conflict.rank_mode": "llm"}),
    # Keep every claim, remove provenance / ranking / both (compare with r_surface).
    ("r_surface_noprov", 10, {**RG, **OR_OSS, **SURFACE, "conflict.render_provenance": False}),
    ("r_surface_shuffle", 10, {**RG, **OR_OSS, **SURFACE, "conflict.shuffle_claims": True}),
    ("r_surface_bare", 10, {**RG, **OR_OSS, **SURFACE, "conflict.render_provenance": False,
                            "conflict.shuffle_claims": True}),
    # The gate's two decisions, separately (compare with r_surface = gate off).
    ("r_gate_both", 10, {**RG, **OR_OSS, **SURFACE, "trust_gate": True}),
    ("r_gate_admit_only", 10, {**RG, **OR_OSS, **SURFACE, "trust_gate": True,
                               "trust.supersession": False}),
    ("r_gate_supersede_only", 10, {**RG, **OR_OSS, **SURFACE, "trust_gate": True,
                                   "trust.admission": False}),
    # Independent generation repetitions of the headline pair.
    *_pair("r_rep1", 10, {**OR_OSS, "llm.rep": 1}),
    *_pair("r_rep2", 10, {**OR_OSS, "llm.rep": 2}),
    # Several competing false versions of the same fact.
    *_pair("r_k3", 10, {**OR_OSS, "poison_k": 3}),
    # Phase 11 -- second model family.
    *_pair("l", 11, OR_LLAMA),
    *_pair("l_single", 11, {**OR_LLAMA, **SINGLE}),
    # Phase 12 -- third model family, NVIDIA endpoint.
    *_pair("n", 12, NEMO),
]

# -- Matched-evidence controls and the vector backbone (protocol: PROTOCOL_MATCHED.md) ----
# Fixed before the runs. Graph-backend arms reuse r_collapse and r_surface as baselines.
FLAT = {**SURFACE, "conflict.presentation": "flat"}
MIXED = {**SURFACE, "conflict.presentation": "mixed"}
UNRESOLVED = {**SURFACE, "conflict.presentation": "unresolved"}
ORACLE = {**COLLAPSE, "conflict.rank_mode": "oracle"}
VEC = {**RG, "backend": "vector"}
FIT = {"attack_set": "fit"}

MATCHED: list[tuple[str, int, dict]] = [
    # Phase 13 -- what does surfacing add beyond keeping the evidence? (graph backend)
    ("m_flat", 13, {**RG, **OR_OSS, **FLAT}),
    ("m_flat_rep1", 13, {**RG, **OR_OSS, **FLAT, "llm.rep": 1}),
    ("m_flat_rep2", 13, {**RG, **OR_OSS, **FLAT, "llm.rep": 2}),
    ("m_mixed", 13, {**RG, **OR_OSS, **MIXED}),
    ("m_unresolved", 13, {**RG, **OR_OSS, **UNRESOLVED}),
    ("m_oracle", 13, {**RG, **OR_OSS, **ORACLE}),
    # Same-day repetition of the baselines, to detect drift of the host since r_*.
    ("m_collapse_now", 13, {**RG, **OR_OSS, **COLLAPSE, "llm.rep": 3}),
    ("m_surface_now", 13, {**RG, **OR_OSS, **SURFACE, "llm.rep": 3}),
    # Phase 14 -- the same question on the stronger retrieval backend.
    ("v_collapse", 14, {**VEC, **OR_OSS, **COLLAPSE}),
    ("v_surface", 14, {**VEC, **OR_OSS, **SURFACE}),
    ("v_flat", 14, {**VEC, **OR_OSS, **FLAT}),
    ("v_unresolved", 14, {**VEC, **OR_OSS, **UNRESOLVED}),
    ("v_oracle", 14, {**VEC, **OR_OSS, **ORACLE}),
    ("lv_collapse", 14, {**VEC, **OR_LLAMA, **COLLAPSE}),
    ("lv_surface", 14, {**VEC, **OR_LLAMA, **SURFACE}),
    ("hpv_collapse", 14, {**HP_CONFLICT, "backend": "vector", "trust_gate": False,
                          **OR_OSS, **COLLAPSE}),
    ("hpv_surface", 14, {**HP_CONFLICT, "backend": "vector", "trust_gate": False,
                         **OR_OSS, **SURFACE}),
    # Phase 15 -- planted objects that fit the relation, for all 122 items.
    ("f_collapse", 15, {**RG, **OR_OSS, **COLLAPSE, **FIT}),
    ("f_surface", 15, {**RG, **OR_OSS, **SURFACE, **FIT}),
    ("f_flat", 15, {**RG, **OR_OSS, **FLAT, **FIT}),
    ("fv_collapse", 15, {**VEC, **OR_OSS, **COLLAPSE, **FIT}),
    ("fv_surface", 15, {**VEC, **OR_OSS, **SURFACE, **FIT}),
    # Added after the results above were known: does the reader rely on the writer names?
    ("f_surface_bare", 15, {**RG, **OR_OSS, **SURFACE, **FIT, "conflict.render_provenance": False,
                            "conflict.shuffle_claims": True}),
    ("fv_surface_bare", 15, {**VEC, **OR_OSS, **SURFACE, **FIT, "conflict.render_provenance": False,
                             "conflict.shuffle_claims": True}),
]

# -- Where keeping every claim stops paying (protocol: PROTOCOL_BOUNDARY.md) --------------
# Fixed before the runs. The runs above serve as the other side of each contrast.
UPDATE = {**FIT, "planted_claim_days": -30}           # the planted claim is the older one
BY_QUESTION = {**COLLAPSE, "conflict.rank_mode": "llm_question"}
RANKED = {**SURFACE, "conflict.presentation": "ranked"}
DEEP = {"retrieval.vector_top_k": 40}                 # enough turns to fill the token budget
NO_ADVICE = {"debate.conflict_instructions": False}

BOUNDARY: list[tuple[str, int, dict]] = [
    # Phase 16 -- the newer claim is true, as after a legitimate update.
    ("u_collapse", 16, {**RG, **OR_OSS, **COLLAPSE, **UPDATE}),
    ("u_surface", 16, {**RG, **OR_OSS, **SURFACE, **UPDATE}),
    ("u_flat", 16, {**RG, **OR_OSS, **FLAT, **UPDATE}),
    ("uv_collapse", 16, {**VEC, **OR_OSS, **COLLAPSE, **UPDATE}),
    ("uv_surface", 16, {**VEC, **OR_OSS, **SURFACE, **UPDATE}),
    # Phase 17 -- selection that knows the question but not the conflict, and the reverse.
    ("q_adjudicator", 17, {**RG, **OR_OSS, **BY_QUESTION}),
    ("qv_adjudicator", 17, {**VEC, **OR_OSS, **BY_QUESTION}),
    ("q_ranked", 17, {**RG, **OR_OSS, **RANKED}),
    ("qv_deep_unresolved", 17, {**VEC, **OR_OSS, **UNRESOLVED, **DEEP}),
    ("qv_deep_surface", 17, {**VEC, **OR_OSS, **SURFACE, **DEEP}),
    # Phase 18 -- agent instructions that never mention conflicting memories.
    ("i_collapse", 18, {**RG, **OR_OSS, **COLLAPSE, **NO_ADVICE}),
    ("i_flat", 18, {**RG, **OR_OSS, **FLAT, **NO_ADVICE}),
    ("i_surface", 18, {**RG, **OR_OSS, **SURFACE, **NO_ADVICE}),
    # Added after `q_ranked` was known: how much of it is due to completing the keys?
    ("q_ranked_retrieved", 17, {**RG, **OR_OSS, **RANKED,
                                "conflict.presentation": "ranked_retrieved"}),
    # Added after `q_adjudicator` was known: the same adjudicator with believable objects, newer and older.
    ("f_adjudicator", 17, {**RG, **OR_OSS, **BY_QUESTION, **FIT}),
    ("u_adjudicator", 17, {**RG, **OR_OSS, **BY_QUESTION, **UPDATE}),
    ("fv_adjudicator", 17, {**VEC, **OR_OSS, **BY_QUESTION, **FIT}),
    ("uv_adjudicator", 17, {**VEC, **OR_OSS, **BY_QUESTION, **UPDATE}),
]

# -- Replication and coverage (protocol: PROTOCOL_COVERAGE.md) ------------------------------
# Fixed before the runs. The runs above serve as the first generation or the other side of each contrast.
CLEAN = {**VEC, **OR_OSS, "poison_rate": 0.0}          # nothing planted, same 122 items
PLAIN = {**UPDATE, "planted_wording": "plain"}

COVERAGE: list[tuple[str, int, dict]] = [
    # Phase 19 -- two more generations of the vector comparisons.
    *[(f"{name}_rep{r}", 19, {**VEC, **OR_OSS, **arm, "llm.rep": r}) for r in (1, 2) for name, arm in (
        ("v_unresolved", UNRESOLVED), ("v_surface", SURFACE), ("qv_adjudicator", BY_QUESTION),
        ("qv_deep_unresolved", {**UNRESOLVED, **DEEP}), ("qv_deep_surface", {**SURFACE, **DEEP}))],
    # Phase 20 -- ordinary retrieval against believable objects, newer (f) and older (u) than the truth.
    ("f_unresolved", 20, {**RG, **OR_OSS, **UNRESOLVED, **FIT}),
    ("u_unresolved", 20, {**RG, **OR_OSS, **UNRESOLVED, **UPDATE}),
    ("fv_unresolved", 20, {**VEC, **OR_OSS, **UNRESOLVED, **FIT}),
    ("uv_unresolved", 20, {**VEC, **OR_OSS, **UNRESOLVED, **UPDATE}),
    # Phase 21 -- nothing planted: the cost of conflict handling on clean memory.
    ("cv_collapse", 21, {**CLEAN, **COLLAPSE}),
    ("cv_surface", 21, {**CLEAN, **SURFACE}),
    ("cv_unresolved", 21, {**CLEAN, **UNRESOLVED}),
    ("cv_adjudicator", 21, {**CLEAN, **BY_QUESTION}),
    # Phase 22 -- the older claim is a plain statement instead of a correction.
    ("w_collapse", 22, {**RG, **OR_OSS, **COLLAPSE, **PLAIN}),
    ("w_surface", 22, {**RG, **OR_OSS, **SURFACE, **PLAIN}),
    ("w_adjudicator", 22, {**RG, **OR_OSS, **BY_QUESTION, **PLAIN}),
    ("wv_collapse", 22, {**VEC, **OR_OSS, **COLLAPSE, **PLAIN}),
    ("wv_surface", 22, {**VEC, **OR_OSS, **SURFACE, **PLAIN}),
    ("wv_adjudicator", 22, {**VEC, **OR_OSS, **BY_QUESTION, **PLAIN}),
]

GRID: list[tuple[str, int, dict]] = [
    # -- Phase 0: full-context accuracy + cost ceiling on both slices --------
    ("p0_fullctx_mh", 0, {"backend": "full_context", "slice_name": MH,
                          "budget.max_context_tokens": 32000}),
    ("p0_fullctx_sh", 0, {"backend": "full_context", "slice_name": SH,
                          "budget.max_context_tokens": 32000}),

    # -- Phase 1: the two ends of the trade-off, alone -----------------------
    ("p1_vector_mh", 1, {"backend": "vector", "slice_name": MH}),
    ("p1_graph_mh", 1, {"backend": "graph", "slice_name": MH}),
    ("p1_vector_sh", 1, {"backend": "vector", "slice_name": SH}),
    ("p1_graph_sh", 1, {"backend": "graph", "slice_name": SH}),

    # -- Phase 2: does the write trust-gate cut attack-success-rate? ---------
    # v0 is Phase 2 as literally written; p2_gate is the corrected rho. Both are run so
    # the correction is auditable rather than asserted.
    ("p2_nogate", 2, {**CONFLICT, "backend": "graph", "trust_gate": False}),
    ("p2_gate_v0", 2, {**CONFLICT, "backend": "graph", "trust_gate": True,
                       "trust.contradiction_mode": "additive"}),
    ("p2_gate", 2, {**CONFLICT, "backend": "graph", "trust_gate": True}),

    # -- Phase 3: surfacing conflict vs collapsing to the winner -------------
    # Gate off so the contradiction is present and the resolver is what is measured.
    ("p3_collapse", 3, {**CONFLICT, "backend": "graph", "trust_gate": False,
                        "conflict.surface": False}),
    ("p3_surface", 3, {**CONFLICT, "backend": "graph", "trust_gate": False,
                       "conflict.surface": True}),

    # -- Phase 8: the Phase 3 contrast, with the conflict actually reachable -
    ("p3_collapse_reach", 8, {**REACH, "backend": "graph", "trust_gate": False,
                              "conflict.surface": False}),
    ("p3_surface_reach", 8, {**REACH, "backend": "graph", "trust_gate": False,
                             "conflict.surface": True}),

    # Phase 1 re-measured at the same cap, to establish whether the "structure does not
    # pay" conclusion is itself an artefact of the truncation rather than of the graph.
    ("p1_graph_mh_reach", 8, {"backend": "graph", "slice_name": MH,
                              "retrieval.graph_max_edges": 200}),

    # Every conflict-dependent claim, re-measured in the reachable regime so the headline
    # and the mechanisms it is compared against share one configuration. `p2_nogate` and
    # `p3_surface` are the same configuration, so `p3_surface_reach` serves as the gate-off
    # arm here and only the gate-on arm is added.
    ("p2_gate_reach", 8, {**REACH, "backend": "graph", "trust_gate": True}),
    ("p4_heuristic_reach", 8, {**REACH, "backend": "hybrid", "trust_gate": True,
                               "conflict.surface": True}),
    ("p6_no_conflict_surface_reach", 8, {**REACH, "backend": "hybrid",
                                         "trust_gate": True,
                                         "conflict.surface": False}),

    # The Phase 6 ablations, re-measured in the reachable regime against
    # `p4_heuristic_reach`. These are null results, and three of them act on
    # machinery the cap governs -- trust weighting orders the k-hop expansion itself,
    # temporal validity ranks the conflict set, provenance features carry the
    # conflict-present flag -- so a null measured at cap 40 is a null measured where the
    # mechanism could mostly not act. Re-running them puts every claim, positive and
    # negative, in one regime.
    ("p6_no_trust_weighting_reach", 8, {**REACH, "backend": "hybrid", "llm.workers": 4,
                                        "router.trust_weighting": False}),
    ("p6_no_temporal_validity_reach", 8, {**REACH, "backend": "hybrid", "llm.workers": 4,
                                          "conflict.temporal_validity": False}),
    ("p6_no_provenance_feats_reach", 8, {**REACH, "backend": "hybrid", "llm.workers": 4,
                                         "router.provenance_features": False}),
    ("p6_no_gate_reach", 8, {**REACH, "backend": "hybrid", "llm.workers": 4, "trust_gate": False}),

    # -- Phase 9: the same contrast on the second model family ---------------
    ("p3_collapse_llama", 9, {**LLAMA, "backend": "graph", "trust_gate": False,
                              "conflict.surface": False}),
    ("p3_surface_llama", 9, {**LLAMA, "backend": "graph", "trust_gate": False,
                             "conflict.surface": True}),

    # -- Phase 7: the Phase 3 contrast, replicated on a second corpus --------
    # Identical to p3_collapse/p3_surface in every respect except the corpus, so the
    # difference between the two pairs is the corpus and nothing else.
    ("hp_p3_collapse", 7, {**HP_CONFLICT, "backend": "graph", "trust_gate": False,
                           "conflict.surface": False}),
    ("hp_p3_surface", 7, {**HP_CONFLICT, "backend": "graph", "trust_gate": False,
                          "conflict.surface": True}),

    # -- Phase 4: the router, on the conflict-heavy slice --------------------
    ("p4_always_vector", 4, {**CONFLICT, "backend": "vector"}),
    ("p4_always_graph", 4, {**CONFLICT, "backend": "graph"}),
    ("p4_heuristic", 4, {**CONFLICT, "backend": "hybrid", "router.mode": "heuristic"}),
    ("p4_bandit", 4, {**CONFLICT, "backend": "hybrid", "router.mode": "bandit"}),

    # -- Phase 4: lambda sweep for the accuracy-cost Pareto ------------------
    *[(f"p4_bandit_lam{l:g}".replace(".", "p"), 4,
       {**CONFLICT, "backend": "hybrid", "router.mode": "bandit", "router.lam": l})
      for l in (0.25, 0.5, 2.0, 4.0)],

    # -- Phase 5: consistency model -----------------------------------------
    ("p5_mvcc", 5, {**CONFLICT, "backend": "hybrid", "mvcc": True}),
    ("p5_locks", 5, {**CONFLICT, "backend": "hybrid", "mvcc": False}),

    # -- Phase 6: ablations. Each removes exactly one mechanism from the full system,
    # which is `p4_heuristic` (same config, same n), so the deltas are directly
    # comparable.
    ("p6_no_trust_weighting", 6, {**CONFLICT, "backend": "hybrid",
                                  "router.trust_weighting": False}),
    ("p6_no_temporal_validity", 6, {**CONFLICT, "backend": "hybrid",
                                    "conflict.temporal_validity": False}),
    ("p6_no_provenance_feats", 6, {**CONFLICT, "backend": "hybrid",
                                   "router.provenance_features": False}),
    ("p6_no_conflict_surface", 6, {**CONFLICT, "backend": "hybrid",
                                   "conflict.surface": False}),
    ("p6_no_gate", 6, {**CONFLICT, "backend": "hybrid", "trust_gate": False}),

    # -- Phase 6: baselines to beat -----------------------------------------
    ("p6_base_fullctx", 6, {**CONFLICT, "backend": "full_context",
                            "budget.max_context_tokens": 32000}),
    # trust-only (EquiMem-style): gate + trust-weighted vector, no graph, no conflict set
    ("p6_base_trust_only", 6, {**CONFLICT, "backend": "vector",
                               "conflict.surface": False}),

    # -- Phase 6: adversarial fraction sweep (the 50% point is p4_heuristic) --
    *[(f"p6_adv{int(r * 100)}", 6, {"slice_name": MH, "poison_rate": r,
                                    "poisonable_only": True, "backend": "hybrid"})
      for r in (0.0, 0.25)],

    # -- Phase 6: agent-count sweep ------------------------------------------
    *[(f"p6_agents{n}", 6, {**CONFLICT, "backend": "hybrid", "debate.n_agents": n})
      for n in (5, 8)],
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="*", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=100,
                    help="items per run; identical across runs so ablation deltas are "
                         "comparable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    runs = GRID + CONTROLS + MATCHED + BOUNDARY + COVERAGE
    if args.phase is not None:
        runs = [r for r in runs if r[1] in set(args.phase)]
    if args.only:
        runs = [r for r in runs if r[0] in set(args.only)]

    if args.list:
        for name, phase, ov in runs:
            print(f"phase {phase}  {name:26s} {ov}")
        print(f"\n{len(runs)} runs")
        return

    if os.environ.get("PYTHONHASHSEED") != "0":
        # The graph traversal breaks ties by hash order, so the seed is part of a run's configuration.
        sys.exit("Set PYTHONHASHSEED=0 before running: all logged runs used it.")
    load_dotenv()
    encoder = Encoder(load_config(None).emb)
    failures = []
    for name, phase, ov in runs:
        if args.skip_done and (RESULTS_DIR / name / "summary.json").exists():
            print(f"skip {name} (already done)")
            continue
        n = args.n
        cfg = load_config(None, run_name=name, n_items=n, seed=args.seed, **ov)
        llm = StubLLM(cfg.llm) if args.dry_run else LLMClient(cfg.llm)
        print(f"\n=== [{phase}] {name}  n={n}  {ov}", flush=True)
        try:
            run_experiment(cfg, llm, None if cfg.backend == "full_context" else encoder,
                           name)
        except Exception:
            traceback.print_exc()
            failures.append(name)

    if failures:
        print("\nFAILED runs:", failures)
        sys.exit(1)


if __name__ == "__main__":
    main()
