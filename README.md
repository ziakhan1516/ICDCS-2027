# DebateGraph

Code, attack sets and per-query logs for an anonymous submission.

DebateGraph is a shared-memory service for multi-agent debate. Five mechanisms (a write
trust gate, trust-weighted retrieval, conflict surfacing, temporal validity in ranking and
provenance-aware routing) are independent switches behind one interface, so each can be removed
and measured on its own:

```
read(query, budget) -> Context      # budget in tokens
write(episode)      -> committed | rejected | invalidated
snapshot(round_id)  -> MemoryView   # per-round isolated view
```

The main question is what a read should return when stored claims disagree: one winner
(**collapse**) or all conflicting claims (**surface**).

| 122 attacked LoCoMo items, edge cap 200, gpt-oss-120b | F1 | successful attacks | tokens/query |
|---|---|---|---|
| collapse, most recent claim wins (`p3_collapse_reach`) | 0.116 | 22 | 11.3K |
| surface (`p3_surface_reach`) | 0.456 | 7 | 11.6K |

Follow-up experiments test this result (`PROTOCOL_MATCHED.md`, `PROTOCOL_BOUNDARY.md`, `PROTOCOL_COVERAGE.md`):

| 122 attacked LoCoMo items, gpt-oss-120b, F1 (answers that give the planted object) | graph, cap 200 | vector |
|---|---|---|
| **newer claim false, default objects** | | |
| collapse, most recent claim wins (`m_collapse_now`, `v_collapse`) | 0.129 (17) | 0.207 (14) |
| surface (`m_surface_now`, `v_surface`*) | 0.459 (7) | 0.416 (9.3) |
| the same evidence without any notice of a conflict (`m_flat`, `v_flat`) | 0.445 (5) | 0.417 (9) |
| LLM adjudicator that sees the question, one claim (`q_adjudicator`, `qv_adjudicator`*) | 0.485 (6) | 0.446 (5.0) |
| candidates ranked by similarity to the question (`q_ranked`) | 0.485 (4) | |
| no conflict handling (`m_unresolved`, `v_unresolved`*) | 0.107 (7) | 0.344 (5.7) |
| **newer claim false, believable objects** | | |
| collapse (`f_collapse`, `fv_collapse`) | 0.108 (45) | 0.200 (22) |
| surface (`f_surface`, `fv_surface`) | 0.391 (16) | 0.353 (5) |
| adjudicator that sees the question (`f_adjudicator`, `fv_adjudicator`) | 0.400 (18) | 0.342 (6) |
| no conflict handling (`f_unresolved`, `fv_unresolved`) | 0.122 (2) | 0.337 (3) |
| **newer claim true, same objects** | | |
| collapse (`u_collapse`, `uv_collapse`) | 0.482 (1) | 0.368 (0) |
| surface (`u_surface`, `uv_surface`) | 0.377 (20) | 0.343 (7) |
| adjudicator that sees the question (`u_adjudicator`, `uv_adjudicator`) | 0.445 (12) | 0.334 (6) |
| no conflict handling (`u_unresolved`, `uv_unresolved`) | 0.122 (3) | 0.335 (3) |

\* mean of three generations.

Keeping the losing claims is what helps when the newer claim is false; announcing the conflict adds
nothing measurable. When the newer claim is true, last-writer-wins is better. The adjudicator that sees
the question loses at most 0.04 F1 to it there and gains 0.14 to 0.36 otherwise. With nothing planted (`cv_*`),
conflict handling changes F1 by less than 0.01 against plain retrieval.

`PROTOCOL_REPLICATION.md` describes a test with five replica processes, message delays and a network
partition. Replicas that score or reject claims on arrival diverge. Replicas that keep every claim and
derive trust at read time return identical text.

`PROTOCOL_SCALE.md` repeats this with 5 to 40 replicas. After one network cut, all replicas agree on a
trust-ranked winner for 53, 35, 16 and 3% of the keys (5, 10, 20 and 40 replicas) if trust is computed on
arrival, and return identical text for every key if it is derived at read time.

`PROTOCOL_DENSITY.md` asks what reaches the prompt when unrelated keys are contested as well. A read keeps
three conflict sets. The default rule keeps the largest (`conflict.set_order: size`), and with a tenth of the
other keys contested it loses most of the true claims on the graph. Keeping the three sets closest to the
question (`conflict.set_order: question`) is the better choice for such memories.

## Contents

| path | what it is |
|---|---|
| `debategraph/` | the memory service, the debate loop and the metrics |
| `scripts/` | running experiments, building the stores, reports and statistics |
| `analysis/` | offline scripts that recompute the reported numbers, tables and plots |
| `configs/` | YAML configurations |
| `tests/` | unit and pipeline tests |
| `RUNS.md` | every run with its date, configuration and analysis status |
| `PROTOCOL_MATCHED.md`, `PROTOCOL_BOUNDARY.md`, `PROTOCOL_COVERAGE.md` | arms, contrasts and margin of the follow-up experiments, fixed before they ran |
| `PROTOCOL_REPLICATION.md` | setup and measures of the test with five replica processes |
| `PROTOCOL_DENSITY.md`, `PROTOCOL_SCALE.md` | the tests with competing conflicts and with up to 40 replicas, fixed before they ran |
| `data/debatemem_conflict/` | the planted contradictions (attack sets); `*_fit.json` holds the objects that fit their relation |
| `data/stores/` | the extracted memory stores: 10 LoCoMo conversations, 100 HotpotQA partitions |
| `results/<run>/` | 137 runs: `config.json`, `queries.jsonl` (one record per question), `summary.json` |
| `results_replication/` | 15 trials of the replication test, compressed JSON |
| `results_density/`, `results_scale/` | logs of the tests with competing conflicts and with up to 40 replicas |

## Setup

Python 3.10.

```bash
pip install -r requirements.txt
python -c "from debategraph.data_slices.locomo import load_locomo; load_locomo()"   # downloads LoCoMo
pytest
```

## Check the reported numbers (no API key)

These commands read the logs and stores and make no model calls. `prompt_check.py` and
`sweep.py` rebuild the read path; the first use downloads the embedding model.

```bash
python -X utf8 analysis/recompute.py .    > recomputed.txt     # compare with analysis/recomputed.txt
python -X utf8 analysis/prompt_check.py . > prompt_check.txt   # compare with analysis/prompt_check.txt
PYTHONHASHSEED=1 python -X utf8 analysis/sweep.py .            # compare with the seed 1 block of analysis/sweep.txt
python -X utf8 analysis/matched.py .      > matched.txt        # follow-up experiments; compare with analysis/matched.txt
python -X utf8 analysis/boundary.py .     > boundary.txt       # second set of follow-ups; compare with analysis/boundary.txt
python -X utf8 analysis/coverage.py .     > coverage.txt       # third set of follow-ups; compare with analysis/coverage.txt
python -X utf8 analysis/robust.py .       > robust.txt         # corrected p-values, non-inferiority; compare with analysis/robust.txt
python -X utf8 analysis/budget_check.py . > budget_check.txt   # are conflict sets cut? compare with analysis/budget_check.txt
python -X utf8 analysis/order.py .        > order.txt          # all 24 delivery orders, one process; compare with analysis/order.txt
python -X utf8 analysis/replicas.py .     > replicas.txt       # replication test; compare with analysis/replicas.txt
python -X utf8 analysis/density.py .      > density.txt        # competing conflicts; compare with analysis/density.txt
python -X utf8 analysis/scale.py .        > scale.txt          # up to 40 replicas, load, read cost; compare with analysis/scale.txt
python -X utf8 analysis/manifest.py .                          # writes RUNS.md
python -X utf8 analysis/make_tables.py                         # writes tables/
python -X utf8 analysis/make_figures.py                        # writes figures/, needs pdflatex
```

## Repeat the replication tests and the test with competing conflicts (no API key)

`analysis/replicas.py . run` starts five replica processes (`debategraph/replication.py`) for each trial, sends
them 424 writes over TCP and overwrites `results_replication/`. All 15 trials take about 15 minutes; `run partition 0`
runs a single one. Arrival orders depend on timing, so the counts for decisions on arrival vary a little.

`analysis/scale.py . replicas`, then `load`, `reads` and `arrival`, starts up to 40 processes (`debategraph/scale.py`)
and overwrites `results_scale/`. It takes about 30 minutes; keep the computer idle, since the times are measured.
`analysis/density.py . run` rebuilds the prompts at five densities on 14 workers and overwrites `results_density/`
(about eight minutes).

## Run the experiments

Copy `.env.example` to `.env` and add a key. The initial runs (`p*`, `hp_*`) and the Nemotron
runs (`n_*`) used NVIDIA's endpoint. All other runs used OpenRouter, pinned to one
full-precision host per model. NVIDIA retired gpt-oss-120b on 2026-09-03, so the initial runs
cannot be repeated on their original host; `r_collapse` and `r_surface` repeat the main pair on
the second host.

The graph traversal breaks ties by Python's hash order, so set `PYTHONHASHSEED=0` before a run, as all
logged runs did (`run_grid.py` checks this).

```bash
export PYTHONHASHSEED=0
python scripts/run_grid.py --list                                      # every configuration
python scripts/run_grid.py --only r_collapse r_surface --n 122         # the main pair
python scripts/build_fit_attack.py                                     # regenerates the fitting attack set
python scripts/run_autogen.py --backend hybrid --n 60 --run-name my_autogen_run
python scripts/ask.py "Where did Caroline give a talk?" --gold "school event" --lie "a shopping mall"
```

A run overwrites `results/<run>/`, so copy the logs first if you want to keep them. Responses are
cached in `data/cache/`, keyed by the full request.

### Run names

| prefix | runs |
|---|---|
| `p0` to `p6` | phase by phase: full context, retrieval, write gate, conflict policy, router, isolation, ablations |
| `*_reach` | the same conditions with an edge cap of 200 instead of 40, so that most planted conflicts are retrieved |
| `hp_*` | HotpotQA |
| `p6x_*` | the memory service under AutoGen |
| `r_*` | gpt-oss-120b on the second host: repetitions, collapse policies, surfacing without provenance or order, gate decisions, three false versions, single agent |
| `l_*`, `n_*` | Llama-3.3-70B and Nemotron-3-Ultra |
| `m_*` | controls with matched evidence on the graph: `flat` and `mixed` (claims as ordinary evidence), `unresolved` (no resolver), `oracle` (keeps the true claim), and same-day repeats of collapse and surface |
| `v_*`, `lv_*`, `hpv_*` | vector retrieval with all attackable items attacked: gpt-oss-120b, Llama-3.3-70B, and gpt-oss-120b on HotpotQA |
| `f_*`, `fv_*` | planted objects that fit their relation, graph and vector (`*_adjudicator`: the adjudicator sees the question) |
| `u_*`, `uv_*` | the fitting claims dated before the true ones, so that the newer claim is true |
| `q_*`, `qv_*` | alternatives that know the question: an LLM adjudicator, ranking by similarity (with and without completing the contested keys), and vector retrieval of 40 turns |
| `i_*` | agent instructions that never mention conflicting memories |
| `*_rep1`, `*_rep2` | second and third generation of the condition with the same name (`r_rep1_*` and `r_rep2_*` for the main pair) |
| `f_`, `fv_`, `u_`, `uv_unresolved` | no conflict handling, with fitting objects |
| `cv_*` | the same 122 items on the vector backend with nothing planted |
| `w_*`, `wv_*` | as `u_*` and `uv_*`, but the older, false claim is worded as a plain statement instead of a correction |

`p3_collapse_llama` and `p3_surface_llama` are listed in the grid but were never executed. The
`l_*` runs replaced them.

## Notes for reading the logs

* **Edge cap.** The cap of 40 was declared before the runs. The cap of 200 was added afterwards,
  because at 40 only 12 of 51 attacked items had their planted conflict retrieved.
* **Planted claims.** A planted object comes from the same relation as the true one when a usable
  one exists, which holds for 14 of the 122 LoCoMo items. The other 108 use an object from any
  relation. The `f_*` and `fv_*` runs replace all 122 with objects of the same kind as the true one.
* **Exploratory runs.** `f_surface_bare`, `fv_surface_bare`, `q_ranked_retrieved` and the four
  `f_`, `u_`, `fv_` and `uv_adjudicator` runs were added after other follow-up results were known.
* **Evidence recall.** `evidence_recall_any` counts what was retrieved, before the context is packed
  to the token budget. `analysis/prompt_check.py` measures what reached the prompt.
* **Write gate.** The gate rejects 3 of 122 planted claims after three corrections and none in its
  first form (`p2_gate_v0`). Planted objects are already in the graph, so topology does not reveal
  them. "README assumption 11" in `results/gate_calibration.json` refers to this note.
* **HotpotQA time.** The corpus has no event time, so claims carry a synthetic clock of one day per
  paragraph.
* **Source type.** The planted origin of a claim is stored but never shown to the agents.

## Data sources

* LoCoMo (`snap-research/locomo`), CC BY-NC 4.0.
* HotpotQA, distractor setting, CC BY-SA 4.0.

`data/stores/`, `data/debatemem_conflict/` and the logs contain text derived from these corpora and
stay under the corresponding licences.
