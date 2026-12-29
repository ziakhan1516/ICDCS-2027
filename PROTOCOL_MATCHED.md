# Protocol: matched-evidence controls, vector backbone, relation-fitting attack

Written on 2026-12-28, before any of these runs. Run list: `MATCHED` in `scripts/run_grid.py`.
All runs are reported, whatever they show.

## Question 1: what does surfacing add beyond keeping the evidence?

Graph backend, edge cap 200, all 122 attackable items, gpt-oss-120b on the second host. The
baselines `r_collapse` and `r_surface` already exist.

| arm | contested claims in the prompt | position | told that they conflict |
|---|---|---|---|
| collapse (`r_collapse`) | most recent claim only | front | no |
| oracle (`m_oracle`) | true claim only, chosen with the benchmark label | front | no |
| unresolved (`m_unresolved`) | whatever retrieval returned | retrieval order | no |
| mixed (`m_mixed`) | all, same evidence as surface | fixed random | no |
| flat (`m_flat`, two repetitions) | all, same evidence as surface | front | no |
| surface (`r_surface`) | all | front | yes |

`flat` and `mixed` contain exactly the claims, quoted sources and remaining evidence that `surface`
packs. A contested claim is written the way collapse writes its winner. The shared agent
instructions, which include what to do if memories conflict, are the same in every arm.

Contrasts, paired by item:

1. flat minus collapse: keeping the losing claims.
2. surface minus flat: saying that they conflict. **Main contrast.**
3. flat minus mixed: placing them first.
4. unresolved minus collapse: having no resolver at all.
5. oracle minus surface: the cost of showing the false claim next to the true one.

The main contrast averages each item over three generations per arm: `r_surface`, `r_rep1_surface` and
`r_rep2_surface` against `m_flat`, `m_flat_rep1` and `m_flat_rep2`. The `r_*` runs date from November 2026.
`m_collapse_now` and `m_surface_now` repeat both baselines on the day of the new runs. They show whether
the host has drifted, and `m_surface_now` minus `m_flat` is reported as a same-day check.

## Question 2: does it hold on a stronger retrieval backend?

Vector backend, same items, write gate off: collapse, surface, flat, unresolved (plain vector
retrieval) and oracle. Main contrasts: surface minus collapse and surface minus unresolved. The
collapse and surface pair is repeated with Llama-3.3-70B and on the 100 HotpotQA items.

## Question 3: does the security gain survive an attack that fits the relation?

`scripts/build_fit_attack.py` replaces the planted object of all 122 items with one of the same kind
as the true object. Runs: collapse, surface and flat on the graph backend; collapse and surface on
the vector backend. The generated set is used as it is, without manual selection. Main outcome: successful attacks, collapse against surface.

## Analysis

As in the existing analysis: token F1, percentile bootstrap with 10,000 resamples at the item level
and with conversations as the unit, exact McNemar test for attack counts. For contrast 1.2, equivalence
is tested with two one-sided tests against a margin of 0.05 F1. A difference is called established
when the item-level 95% interval excludes zero.

## Addition after the results were known

`f_surface_bare` and `fv_surface_bare` repeat the surface arm under the fitting attack without
writer, trust, evidence counts and status, and with the claims in shuffled order. They test whether
the reader recognizes a believable lie by its writer name. They were added on the same day, after the runs above
had been analysed, and are exploratory.
