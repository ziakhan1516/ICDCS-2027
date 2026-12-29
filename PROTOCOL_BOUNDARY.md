# Protocol: where keeping every claim stops paying

Written on 2026-12-29, before any of these runs and after all earlier results were known. Run
list: `BOUNDARY` in `scripts/run_grid.py`. All runs are reported, whatever they show.

All runs use the 122 attackable LoCoMo items, gpt-oss-120b on the second host, three agents, two
rounds and a judge, a budget of 1,500 tokens and no write gate. Graph runs use an edge cap of 200.

## Question 4: what if the newer claim is the true one?

In every earlier run the planted claim is newer than the true one, so recency is always wrong. Here
the planted claim is dated 30 days *before* the true claim. Recency is then right, as after a
legitimate update. Objects (the fitting set), wording and writer are those of `f_*` and `fv_*`; only
the date changes. The sentence template of a planted claim ("Actually, to be accurate, ...") reads
like a correction, which favors the older, false claim here.

| arm | graph | vector |
|---|---|---|
| collapse, most recent claim wins | `u_collapse` | `uv_collapse` |
| surface (claims ranked by recency, without dates) | `u_surface` | `uv_surface` |
| unmarked (`flat`: all claims as ordinary, dated lines) | `u_flat` | |

Main contrasts: surface minus collapse on each backend. Secondary: unmarked minus collapse.
Expectation: collapse wins. With G the gain of surfacing when the newer claim is false (`f_*`,
`fv_*`) and L its loss when the newer claim is true, surfacing has the higher expected F1 if the
share of conflicts whose newer claim is false exceeds L / (L + G). We report this share with a
bootstrap interval over items. It is an interpolation between two measured extremes.

## Question 5: is it the conflict, or just selection that knows the question?

| run | what it does | compared with |
|---|---|---|
| `q_adjudicator`, `qv_adjudicator` | the LLM adjudicator of `r_collapse_llm`, now shown the question, keeps one claim per key | `m_surface_now`, `v_surface` |
| `q_ranked` | the candidates of the surface arm, completed keys included, packed by embedding similarity to the question, with no notion of a conflict | `m_surface_now` |
| `qv_deep_unresolved` | plain vector retrieval of 40 turns instead of 12, which fills the token budget | `qv_deep_surface` |
| `qv_deep_surface` | surfacing on the same 40 turns and budget | `qv_deep_unresolved`, `v_surface` |

Main contrasts: surface minus each question-aware alternative. A ranked arm on the vector backend
would be uninformative, because all of its candidates fit into the budget.

## Question 6: do the agent instructions do the work?

The unmarked control of `PROTOCOL_MATCHED.md` removes the notice of a conflict from the context, but
the agent instructions still say what to do "if the memories conflict", and one agent is told to
check whether memories contradict each other. `i_collapse`, `i_flat` and `i_surface` remove both
passages. Default planted objects, graph backend.

Main contrast: surface minus unmarked without the instructions (`i_surface` minus `i_flat`).
Secondary: unmarked without minus with the instructions (`i_flat` minus `m_flat`), and the gain of
surfacing over collapse without them.

## Analysis

As before: token F1, paired by item, percentile bootstrap with 10,000 resamples at the item level and
with conversations as the unit, exact McNemar test for answers that match the planted object. A
difference is called established when its item-level 95% interval excludes zero. The equivalence
margin remains 0.05 F1. Every arm has one generation, so equivalence may be out of reach.

## Addition after results were known

`q_ranked_retrieved` repeats `q_ranked` without completing the contested keys, so its candidates are
only the edges that retrieval returned. It was added on the same day, after `q_ranked` had matched
surfacing, to separate the effect of ranking by the question from that of completing the keys. It is
exploratory.

`f_adjudicator`, `u_adjudicator` (graph), `fv_adjudicator` and `uv_adjudicator` (vector) give the
adjudicator that sees the question the fitting objects, dated after (`f`) and before (`u`) the true
claim. They were added on the same day, after `q_adjudicator` and `qv_adjudicator` had matched or
exceeded surfacing with default objects and before any of the four was started, because the advice
to leave the choice to a step that knows the question should not rest on implausible objects alone.
Contrasts, on each backend and for each date: adjudicator minus surface, adjudicator minus collapse,
and the break-even share of the adjudicator against collapse. They are exploratory as well.
