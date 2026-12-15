# Secondary analysis plan — gated-prior step 1, revision round

**Status:** secondary analyses only. Written and committed **before** any
computation in this round. Everything here reuses the existing confirmatory
judgment files (`data/judgments_8b.jsonl`, `data/judgments_70b.jsonl`) —
**no new model calls**. Parsing, tie handling and failure handling are
inherited unchanged from PREREGISTRATION.md (GRAIL parse transform; missing player → "same"; unparseable
response → all-"same", logged; modal tie → "same"; missing run 1 → the
condition is all-"same" at that checkpoint, logged). The fresh check verified
there are zero parse failures and zero missing runs in the confirmatory
files, so the fallback rules are not expected to fire. Graph propagation uses
the same unmodified FactorGraphModelV2 + released v2 calibrated weights and
the same one-shot-per-checkpoint procedure as Stage 1, run locally (CPU).

## S0. The β mapping (established before the sensitivity grid)

GRAIL's paper defines the prior as 0.5 ± β (β = shift around 0.5; Appendix C
sweeps β over 0.05–0.25, lower for smaller models). The released code
(`code/agent/agent_acl.py` in the GRAIL repo, `get_llm_vibes_agreement`) maps
increase → P(Evil) 0.6 at rounds 1–2 and 0.75 from round 3, decrease → 0.4 /
0.25. On the paper's scale that is exactly **β = 0.10 (rounds 1–2) rising to
β = 0.25 (round ≥ 3)** — the top of the Appendix C sweep. The paper's β and
the code's schedule are therefore on the **same scale**, and the grid below
is defined on that shared scale. "Same" → 0.5 (β = 0) at every grid point.

## S1. New condition: confidence-prompt, ungated

- **conf_ungated:** per player, run 1 (run index 0) of the **confidence arm**;
  its direction is applied **regardless of the stated confidence**. All other
  mechanics (prior mapping, graph, scoring) identical to the existing
  conditions. Both models.
- Estimands at the primary checkpoint (per size, at the code β schedule):
  posterior Brier for conf_ungated, and the paired contrasts
  conf_ungated − ungated (direction-prompt) and conf_ungated − conf
  (confidence-gated), each with the shared-resample interval of S4.
- Secondary: all-checkpoint Brier and accuracy for conf_ungated.

## S2. Retest disagreement and cross-prompt change

Per model, over all 372 player-checkpoints (62 checkpoints × 6 players):

- **Cross-prompt change rate (verification):** share of player-checkpoints
  where confidence-arm run 1's direction differs from direction-arm run 1's
  direction. (Expected 42.7% at 8B and 25.8% at 70B from the recorded arm
  run-1 agreement counts 213/372 and 276/372; recomputed here from the raw
  files.)
- **Same-prompt retest disagreement (primary definition):** for each
  player-checkpoint, the mean pairwise disagreement across the 10 unordered
  pairs of the 5 direction-only runs (fraction of pairs whose directions
  differ); averaged over all 372 player-checkpoints.
- **Same-prompt retest disagreement (secondary):** run-1-vs-run-2
  disagreement rate of the direction-only arm.

## S3. Attribution rule for the 70B confidence result

At the primary checkpoint, the identity

  Brier(conf) − Brier(ungated) = [Brier(conf_ungated) − Brier(ungated)]
                               + [Brier(conf) − Brier(conf_ungated)]
                                 ───────────── Δ_prompt ─────────────
                                 ───────────── Δ_filter ─────────────

decomposes the +0.041 confidence-gated penalty at 70B into a prompt-change
component and a filter component (the decomposition is exact on the same
games). Decision rule, fixed in advance:

- If Δ_filter's interval excludes 0 and Δ_prompt's includes 0 → the
  **filter** is implicated.
- If Δ_prompt's interval excludes 0 and Δ_filter's includes 0 → the
  **prompt change** is implicated.
- Otherwise (both exclude 0, or neither does) → report both components with
  their intervals and say the attribution is split or unresolved, exactly as
  the intervals support — no stronger claim.

The same decomposition is reported at 8B. The conclusion is stated per size.

## S4. One shared bootstrap for every interval

- A single index matrix is generated once: `rng = numpy.random.default_rng(20261208)`;
  `idx = rng.integers(0, 20, size=(2000, 20))`. **Every** bootstrap interval
  in the revised RESULTS.md — all conditions, both sizes, all β grid points,
  all paired contrasts, both size interactions — is computed from this same
  matrix (resample b uses games idx[b] for every statistic). Graph-only
  intervals are therefore identical across sizes by construction.
- Intervals are percentile 95% CIs of the resampled statistic, as in
  PREREG.md. Point estimates are unchanged by this recomputation; interval
  endpoints may move by Monte-Carlo noise relative to the Stage-1
  sequential-stream intervals, and the revision notes that they were
  recomputed.
- New paired contrast: **ungated − graph-only** at the primary
  checkpoint, both sizes, at the code β schedule (and, for completeness, at
  each grid point in the sensitivity table's contrast set S5).

## S5. β sensitivity grid

Direction → prior P(Evil) at elicitation round r ("same" → 0.5 throughout):

| Grid point | increase, r<3 | increase, r≥3 | decrease, r<3 | decrease, r≥3 | β |
|---|---|---|---|---|---|
| **B0 — code schedule (primary)** | 0.6 | 0.75 | 0.4 | 0.25 | 0.10 → 0.25 |
| **B1 — half shift** | 0.55 | 0.625 | 0.45 | 0.375 | 0.05 → 0.125 |
| **B2 — flat β = 0.05** | 0.55 | 0.55 | 0.45 | 0.45 | 0.05 |

B1 halves the code's shift at each round (tests "same shape, weaker");
B2 is the bottom of the paper's Appendix C sweep held flat (tests "weakest
swept value, no rise"). Both are smaller than B0 at every round.

- Conditions rerun at each grid point × each size: ungated, agree, conf,
  conf_ungated. Graph-only is β-invariant and is not rerun.
- At B0, the existing posteriors for ungated / agree / conf are reused
  (produced by the identical graph procedure in Stage 1); only conf_ungated
  is newly propagated at B0. At B1 and B2 all four prior conditions are newly
  propagated.
- Estimands per grid point × size: primary-checkpoint posterior Brier for
  graph-only (shared), ungated, agree, conf, conf_ungated; paired contrasts
  ungated − graph-only, agree − ungated, conf − ungated,
  conf_ungated − ungated. All intervals from the S4 shared matrix.
- Headline sensitivity question: does the 8B ungated − graph-only difference
  (+0.014 at B0) remain positive at B1 and B2, and do its intervals exclude
  zero at any grid point? The code schedule B0 remains the primary result;
  this section is sensitivity only.

## S6. Scale-up candidates and training-overlap check

Candidates for a >20-game beliefs test are assessed from the GRAIL paper's
training description and the released repo's training code
(`code/agent/our/training/` in the GRAIL repo): which corpora produced the released
v2 calibrated weights, and whether each candidate corpus overlaps them.
A scale-up price is stated **only** if it covers every elicitation arm
(direction-only and confidence), all 5 runs, both model sizes, all five
conditions and all β grid points (conditions and grid points are
deterministic graph replays of the same judgments, so their marginal cost
is graph CPU time only). Otherwise candidates and overlap verdicts are
stated without a price.

## S7. Reporting rules for this round

- RESULTS.md: primary table gains the conf_ungated row (B0, shared-resample
  intervals everywhere); a β-sensitivity table (S5); a limitations section
  covering: 20-cluster bootstrap intervals can run narrow; the total number
  of interval-bearing comparisons reported (counted in the final file and
  stated); the confidence interaction's upper bound (+0.0005) is effectively
  zero; structured-JSON transport (D2) and collapsing special roles to
  faction are departures from GRAIL as published; the preregistration
  provenance wording of S8.
- WRITEUP.md: lead with the 70B ungated improvement; agreement gating
  "applies about half the nudges" and is statistically indistinguishable
  from ungated, **not** shown equivalent; no keep-rate-as-cost phrasing
  anywhere — every judgment is still elicited and agreement needs repeated
  samples; the confidence-field change rates stated as 42.7% of 8B and
  25.8% of 70B run-1 directions.
- Any deviation from this plan is logged in DEVIATIONS.md as D5+ before the
  affected result is reported.

## S8. Preregistration provenance wording (fixed text)

"The preregistration was committed locally before any model call and pushed
afterwards; a local commit date alone doesn't prove the order." — used in
the write-up's provenance statement, replacing any stronger timestamp claim.
