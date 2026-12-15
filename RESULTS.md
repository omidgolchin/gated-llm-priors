# Gated-prior step 1 — results

Beliefs-only test of gating the LLM prior in GRAIL (Rahimirad et al., ACL 2026)
under GRAIL's own prompt, on all 20 Avalon-NLU games, Llama-3.1-8B-Instruct and
Llama-3.1-70B-Instruct. Design, hypotheses, gate rules and scoring were fixed
in PREREGISTRATION.md. The preregistration was committed locally on
2026-12-08 before any model call and pushed afterwards; a local commit
date alone doesn't prove the order.
A revision round (rules fixed in SECONDARY_ANALYSIS.md, committed before any
revision computation) added the confidence-prompt ungated condition, a
β-sensitivity analysis, a prompt/filter attribution, and a single shared
bootstrap for every interval. Deviations D1–D5 are listed at the end.

## Setup in brief

- 62 quest-end checkpoints across 20 games; primary checkpoint per game = the
  last quest end before the final quest (20 primary checkpoints).
- Elicitation: GRAIL's Good-player prior prompt (`PromptHint.get_vibes_player_agreement`),
  5 runs per judgment at temperature 1.0 (the code's value), two arms
  (direction-only; direction + stated confidence). All 1,240 elicitations per
  model parsed successfully (620/620 per arm pair; see D2).
- Priors converted with the released code's schedule (increase → P(Evil) 0.6
  in rounds 1–2, 0.75 from round 3; decrease → 0.4 / 0.25; same → 0.5) and
  propagated through the repo's factor graph (FactorGraphModelV2, calibrated
  v2 weights), one-shot per checkpoint, exactly as the live agent does.
- **β mapping (paper ↔ code).** The paper defines the prior as 0.5 ± β and
  its Appendix C sweeps β over 0.05–0.25. The code's schedule is on the same
  scale: increase 0.6 / 0.75 and decrease 0.4 / 0.25 are exactly β = 0.10
  (rounds 1–2) rising to β = 0.25 (round ≥ 3) — the top of the paper's sweep.
  Verified against `agent_acl.py` (`get_llm_vibes_agreement`).
- Primary outcome: posterior Brier score over the 5 non-self players at the
  primary checkpoint (lower is better). Intervals: game-clustered bootstrap,
  2,000 resamples. **Revision round:** every interval in this file is computed
  from one shared resample matrix (seed 20261208, the same 2,000 resampled
  game sets for all conditions, sizes and β values), so graph-only intervals
  are identical across sizes; endpoints may differ from the Stage-1 file by
  Monte-Carlo noise. Point estimates are unchanged.

## Gate behaviour (per model, 372 player-checkpoints each)

| Quantity | 8B | 70B |
|---|---|---|
| Agreement gate keep-rate (≥4/5 runs agree on increase or decrease; a consensus on "same" applies no nudge and is not counted) | 29.0% (108/372) | 50.3% (187/372) |
| Confidence gate keep-rate (stated confidence ≥ 80) | 23.9% (89/372) | 26.9% (100/372) |
| Direction agreement between arms, run 1 | 57.3% (213/372) | 74.2% (276/372) |
| Direction agreement between arms, modal of 5 | 69.4% (258/372) | 83.9% (312/372) |
| Same-prompt retest disagreement, direction arm (mean over run pairs) | 39.1% | 24.9% |
| Same-prompt retest disagreement, run 1 vs run 2 | 36.6% | 26.3% |

Adding a stated-confidence field changes the model's run-1 direction on
42.7% of judgments at 8B and 25.8% at 70B. The confidence-prompt runs were
sampled at temperature 1.0, the same as the plain-prompt runs, so this
comparison is like-for-like: the cross-prompt change is only slightly above
the same-prompt retest disagreement (39.1% at 8B, 24.9% at 70B), i.e. most
of it is consistent with ordinary run-to-run variation at temperature 1.0.
Keep-rate is not a cost saving: every judgment is still elicited, and the
agreement gate needs the repeated samples — a keep-rate of 50.3% (187/372
player-checkpoints at 70B; 108/372, 29.0%, at 8B) means the gate *applies
about half the nudges* at 70B, not that it makes fewer calls. (The
keep-rate counts only applied increase/decrease nudges; runs agreeing on
"same" apply no nudge and are not counted.)

## Primary outcome: posterior Brier at the primary checkpoint

| Condition | 8B | 70B |
|---|---|---|
| Graph only | 0.148 [0.106, 0.187] | 0.148 [0.106, 0.187] |
| Ungated prior (run 1) | 0.162 [0.100, 0.224] | 0.086 [0.035, 0.150] |
| Agreement-gated | 0.137 [0.084, 0.191] | 0.091 [0.043, 0.149] |
| Confidence-gated | 0.139 [0.092, 0.188] | 0.127 [0.075, 0.185] |
| Confidence-prompt, ungated (secondary) | 0.128 [0.080, 0.180] | 0.099 [0.044, 0.159] |

## Paired gains at the primary checkpoint (Δ Brier; negative = better)

| Contrast | 8B | 70B |
|---|---|---|
| Ungated − graph only | +0.014 [−0.038, +0.065] | −0.062 [−0.111, −0.006] |
| Agreement-gated − ungated | −0.025 [−0.068, +0.013] | +0.005 [−0.012, +0.023] |
| Confidence-gated − ungated | −0.023 [−0.073, +0.025] | +0.041 [+0.011, +0.073] |
| Confidence-prompt ungated − ungated | −0.035 [−0.086, +0.017] | +0.013 [−0.020, +0.050] |
| Confidence-prompt ungated − confidence-gated | −0.011 [−0.034, +0.008] | −0.028 [−0.049, −0.009] |
| Agreement-gated − graph only | −0.011 [−0.050, +0.028] | −0.057 [−0.100, −0.010] |
| Confidence-gated − graph only | −0.009 [−0.032, +0.017] | −0.021 [−0.059, +0.019] |

## Size interaction (gain of gating = ungated − gated; interaction = gain at 70B − gain at 8B)

| Gate | Gain at 8B | Gain at 70B | Interaction [95% CI] |
|---|---|---|---|
| Agreement | +0.025 | −0.005 | −0.030 [−0.079, +0.016] |
| Confidence | +0.023 | −0.041 | −0.064 [−0.130, +0.004] |

## Secondary outcomes (all 62 checkpoints)

| Condition | 8B Brier | 70B Brier | 8B accuracy | 70B accuracy |
|---|---|---|---|---|
| Graph only | 0.205 | 0.205 | 0.665 | 0.665 |
| Ungated | 0.202 | 0.179 | 0.690 | 0.697 |
| Agreement-gated | 0.187 | 0.174 | 0.723 | 0.742 |
| Confidence-gated | 0.201 | 0.186 | 0.652 | 0.716 |
| Confidence-prompt, ungated | 0.200 | 0.191 | 0.639 | 0.697 |

(All-6-players Brier, robustness, Stage-1 conditions: same ordering; 8B
0.171 / 0.168 / 0.156 / 0.168; 70B 0.171 / 0.149 / 0.145 / 0.155.)

## Confidence arm: filter or prompt? (secondary)

The confidence-gated condition differs from ungated in two ways at once: the
prompt (a confidence field is added) and the filter (judgments below the cut
are dropped). The confidence-prompt ungated condition separates them, via the
exact decomposition (primary checkpoint):

| Component | 8B | 70B |
|---|---|---|
| Δ prompt: conf-prompt ungated − ungated | −0.035 [−0.086, +0.017] | +0.013 [−0.020, +0.050] |
| Δ filter: confidence-gated − conf-prompt ungated | +0.011 [−0.008, +0.034] | +0.028 [+0.009, +0.049] |
| Total: confidence-gated − ungated | −0.023 [−0.073, +0.025] | +0.041 [+0.011, +0.073] |

At 70B the decomposition **suggests** the filter, not the prompt change:
the prompt-change component's interval includes zero (+0.013
[−0.020, +0.050]), while the filter component's excludes zero (+0.028
[+0.009, +0.049]) — applying the confidence prompt's judgments ungated
costs little, and dropping the low-confidence ones is what makes beliefs
worse. This is suggestive evidence only: the filter component is one of
46 unadjusted comparisons reported in this file, so its
exclusion of zero carries less weight than a preregistered contrast's
would. At 8B neither component's interval excludes zero (and the total
itself includes zero), so the attribution there is unresolved.

## β sensitivity (secondary)

The code schedule (B0) — GRAIL's own setting — is the primary result. The
two smaller-shift variants are a **post hoc sensitivity check**: the check
was chosen after the Stage-1 8B result was seen, in response to it (the
grid values themselves were fixed in SECONDARY_ANALYSIS.md before any
revision computation). B1 halves the shift (β = 0.05 in rounds 1–2, 0.125
from round 3); B2 is flat β = 0.05, the bottom of the paper's Appendix C
sweep. Primary-checkpoint Brier:

| β | Size | Ungated | Agreement-gated | Confidence-gated | Conf-prompt ungated | Ungated − graph only |
|---|---|---|---|---|---|---|
| B1 | 8B | 0.144 [0.098, 0.189] | 0.135 [0.093, 0.177] | 0.140 [0.096, 0.183] | 0.133 [0.092, 0.173] | −0.004 [−0.035, +0.025] |
| B1 | 70B | 0.104 [0.063, 0.150] | 0.107 [0.068, 0.149] | 0.130 [0.087, 0.174] | 0.106 [0.063, 0.152] | −0.044 [−0.072, −0.012] |
| B2 | 8B | 0.145 [0.104, 0.183] | 0.141 [0.100, 0.179] | 0.143 [0.100, 0.183] | 0.140 [0.099, 0.178] | −0.003 [−0.016, +0.009] |
| B2 | 70B | 0.127 [0.088, 0.166] | 0.128 [0.090, 0.166] | 0.139 [0.098, 0.179] | 0.127 [0.088, 0.168] | −0.021 [−0.032, −0.008] |

(Graph only is β-invariant: 0.148 [0.106, 0.187] at every grid point.)

**At 8B there is no clear effect either way, at any grid point.** The
ungated − graph-only contrast is +0.014 [−0.038, +0.065] at B0 — an
interval that includes zero, as it did in Stage 1 — and ≈ 0 at B1 (−0.004
[−0.035, +0.025]) and B2 (−0.003 [−0.016, +0.009]). There was never an 8B
effect whose disappearance needs explaining. The 70B ungated benefit, by
contrast, is present at every grid point with intervals excluding zero,
shrinking as β shrinks (−0.062 → −0.044 → −0.021). One caution about the
smaller-β rows: a smaller β pulls every LLM condition toward graph-only by
construction, so narrow intervals near zero at flat β = 0.05 show a smaller
nudge, not a neutral model.

## Reading

- **At 70B the ungated prior improves the graph's beliefs** (0.086 vs
  0.148 graph-only; paired −0.062 [−0.111, −0.006]). The benefit is
  consistent across the β grid but small: the paired interval's upper bound
  (−0.006) is close to zero, and with 20 bootstrap clusters percentile
  intervals can run narrow, so the exclusion of zero should not be
  over-read. **Neither gate beat ungated at 70B.** Agreement-gated −
  ungated is +0.005 [−0.012, +0.023]: the gate applies about half the
  nudges (187/372 player-checkpoints kept, 50.3%) and is statistically
  indistinguishable from ungated — indistinguishable, not shown
  equivalent; the interval also covers small effects in both directions.
  Confidence-gated − ungated is +0.041 [+0.011, +0.073] — the one gate
  contrast whose interval excludes zero, in the worse direction. The
  decomposition (confidence-arm section above) suggests that cost comes
  from the filter rather than the prompt change, but that evidence is
  suggestive only (the filter component is one of 46 unadjusted
  comparisons in this file).
- **At 8B there is no clear effect either way.** The ungated prior's point
  estimate is worse than graph-only (+0.014 [−0.038, +0.065]), but that
  interval includes zero — as it did in Stage 1 — and the point estimate is
  ≈ 0 at smaller β. **Neither gate beat ungated at 8B either:**
  agreement-gated − ungated is −0.025 [−0.068, +0.013] and
  confidence-gated − ungated is −0.023 [−0.073, +0.025]. Both gates' point
  estimates sit below ungated (the agreement gate kept 108/372
  player-checkpoints, 29.0%), so readers will ask whether gating helped at
  8B; the paired intervals, which all include zero, are the answer: no
  measurable benefit. In short, across both sizes, three of the four
  gate-minus-ungated intervals include zero, and the fourth excludes zero
  in the worse direction.
- **The size question is unsettled at 20 games.** Both interaction
  intervals include zero (agreement −0.030 [−0.079, +0.016]; confidence
  −0.064 [−0.130, +0.004], whose upper bound is effectively zero). The
  preregistered H2 — that gating gains grow with size — is not supported;
  the honest summary is that gating showed no measurable benefit at either
  size in this test, a measurable cost for the confidence gate at 70B, and
  that a decisive size test needs more games (see scale-up below).

## Stage 2: one timed live game per model (ungated, repo agent unmodified)

The repo's literal loop needs its Docker stack (Phaser game server + agent
containers); Docker was unavailable in the run environment, so each game was
run with the repo's own ACLAgent driven through the same manager call
sequence by a scripted game master (harness-only fixes listed in D4; the
harness code is not included in this repository).

| Quantity | 8B (A100-40GB) | 70B (2×H200) |
|---|---|---|
| Game wall time | 204.9 s | 167.2 s |
| Outcome | Evil win (quests F F S S F) | Good win (S F S S) |
| LLM calls / tokens | 13 / 12,550 + 684 | 10 / 9,529 + 452 |
| LLM generation time | 10.4 s | 12.3 s |
| Graph predicts | 20 calls, 194.5 s | 16 calls, 154.9 s |
| Session total (download + load + game) | ≈505 s | ≈1,057 s |
| Session cost | $0.45 | $3.40 |
| Marginal cost per extra game (warm session) | ≈$0.15 | ≈$0.50 |

Graph inference on CPU, not the LLM, dominates live-game wall time and cost.

Full-study projection (live win-rate design, 4 conditions × 300 games per
model size, paired across conditions on shared seeds): ≈1,200 games per size;
at the marginal rates above ≈ $180 (8B) + ≈ $600 (70B) ≈ **$800**, plus
session overheads and any 405B arm if added — the same order as the earlier
≈$1,140 hosted estimate.

## Scaling the beliefs design beyond 20 games

Avalon-NLU has only 20 games, so a decisive size test needs another source.
Candidates, with the training-overlap verdict for each:

- **AvalonLogs** (github.com/WhoaWhoa/avalonlogs; thousands of games) —
  **overlaps.** The repo's training README and code
  (`our/training/dataset/generate_dataset_1.py`) use AvalonLogs 6-player
  games as training corpus 1.
- **ProAvalon** (proavalon.com statistics export) — **overlaps.** Training
  corpus 2 (`generate_dataset_2.py`). The released weights were trained with
  `dataset_number=12` — both corpora combined (`train_main.py`, which saves
  exactly the released `ego_model_2_calibrated.pth`). Evaluating the
  released graph on games from either corpus risks testing on its own
  training data; the per-game train/test split is not recoverable from the
  released artefacts. Either corpus becomes usable only with a retrained
  graph under a clean split — a different artefact from GRAIL's released
  weights.
- **Newly recorded games via the Avalon-NLU online implementation**
  (github.com/sstepput/Avalon-NLU includes a runnable online Avalon) —
  **no overlap**; the cost is recruiting and running human games, not
  compute. Special roles are present, as in Avalon-NLU, and would be
  collapsed to faction as here.
- **GRAIL's human-experiment games** (gated HF dataset
  shahabrahimirad/bayesian-social-deduction) — not a training corpus, but
  few games and the GRAIL agent is itself a participant, so they are at
  best a minor supplement.
- **Fresh agent-vs-agent games in GRAIL's own loop** — unlimited and
  overlap-free, but the beliefs measured are about model opponents, not
  human play.

Compute price for a 100-game beliefs test on a non-overlapping source,
**all arms and conditions included** (both elicitation arms × 5 runs × both
model sizes; all five conditions and all three β points are deterministic
graph replays of the same judgments): elicitation ≈ 5 × ($0.18 + $2.02)
≈ $11 at Stage-1 actual rates, graph propagation ≈ $5 at revision-round
rates — **≈ $16 of compute**. The binding cost of scaling is acquiring
clean games, not compute.

### Recording 100 new human games: what it would actually take

The ≈$16 above is compute only; it buys no games. Recording 100 new
Avalon-NLU-style games means running human players through the Avalon-NLU
online implementation (github.com/sstepput/Avalon-NLU): six players per
game, playing in real time with free-text chat. The original collection
behind Avalon-NLU was 30 players producing 20 games and more than 24 hours
of recorded gameplay, so 100 games is roughly five times that — on the
order of 120+ hours of scheduled play, a recruited pool of dozens of
players coordinated into six-player sessions, and, because the chat of
identifiable people becomes research data, informed consent and an
ethics/IRB review before recording starts. In plain terms: weeks to
months of part-time organising and player time, not a compute purchase.

The cheap alternative, LLM self-play, does not measure the same thing. Its
games are model-generated dialogue — the graph and the prior would be
judging models, with model-typical regularities, not human deception and
persuasion — so the beliefs task changes and results would not speak
directly to human play. (Public self-play corpora already exist, e.g. the
100-game camelot-bench dataset and the 188-game multi-round Avalon agent
dataset; neither is human data.)

Finally: is there any *other* public human-played Avalon corpus, outside
Avalon-NLU and the two training corpora? None was found. Searches of the
web, arXiv, Hugging Face and Kaggle (December 2026) surfaced only
Avalon-NLU's 20 games, GRAIL's gated human-experiment logs (listed above),
and LLM self-play corpora (the two named above, plus
CjangCjengh/sdg_dataset and AVCORP's 250 model-generated games in a
simplified five-player variant). No further human corpus is publicly
available.

## Limitations

- **Verification of the graph outputs.** The Stage-1 fresh check
  re-derived every headline number from the raw judgments but took the
  factor-graph posterior files as given. The graph was afterwards rerun
  independently — by the study author, not a third party: priors rebuilt
  fresh from the raw judgments and GRAIL's FactorGraphModelV2 with the
  released weights driven directly. The rerun script is included
  (`verification/graph_rerun.py`) so a third party can repeat it. It covers
  3 of the 20 games (100 posterior vectors across all five conditions and
  both sizes): 99 of 100 match the project files exactly, and the remaining
  one differs by 6e-08, a single float32 rounding step
  (`verification/GRAPH_RERUN.md`).
- **20 games, 20 bootstrap clusters.** Game-clustered bootstrap intervals
  with 20 clusters can run narrow; borderline exclusions of zero should be
  read cautiously.
- **46 interval-bearing comparisons** are reported in this file (primary
  Brier intervals, paired contrasts, both interactions, and the β-grid
  intervals; the attribution table re-presents three of the paired
  contrasts in decomposed form and is not counted twice). No multiplicity
  adjustment is applied; the preregistered contrasts are the confirmatory
  ones and the rest are labelled secondary.
- The confidence-gate interaction's interval upper bound is effectively
  zero (+0.0005 under the Stage-1 bootstrap stream; +0.004 under the shared
  resamples) — the interaction does not exclude a zero size effect.
- **Departures from GRAIL as published:** (i) elicitation used structured
  JSON output (a fixed schema), where GRAIL's transport uses JSON mode over
  free generation (D2); (ii) special roles (Merlin, Percival, Morgana,
  Assassin) are collapsed to their Good/Evil faction, as GRAIL's own game
  drops them, so recorded chat references to those roles have no graph
  counterpart; (iii) the released code's fixed β schedule is used for both
  sizes, where the paper tunes β per model size (the per-size values are
  not in the released code); (iv) the offline replay adaptations listed in
  PREREGISTRATION.md (graph-only beliefs shown in the prompt, full-round logs, one
  elicitation per round).
- Results are about belief accuracy, not win rates. One game (Avalon), one
  hybrid architecture, two model sizes.

## Cost

Total compute cost for the step was $12.44. [Omitted: the itemised spend
log and account/budget details.]

## Deviations

- **D1 — preregistration push.** The preregistration was committed locally
  before any model call (2026-12-08) and pushed afterwards; a local commit
  date alone doesn't prove the order.
- **D2 — JSON-mode transport.** Free-text serving failed GRAIL's own parse
  rule on 281/620 8B responses (mostly markdown fences), which would have
  measured a transport artefact: GRAIL's own transport enforces JSON mode.
  Elicitation therefore used vLLM structured outputs with a schema fixing the
  six player keys and per-arm value shapes; the preregistered parse rule was
  still applied unchanged (100% parse rate resulted). The free-text run is
  preserved in the project records and excluded from analysis (not included
  in this repository).
- **D3 — serving hardware.** The 70B probe on GRAIL's recipe (4×A100-40GB,
  FP16) ran out of memory in vLLM sampler warmup; the successful probe and the
  timed game used 2×H200, and the 70B elicitation used 2×H200 after long
  A100 queue waits. Quantisation is unchanged (FP16, the repo's recipe); only
  the GPU type/count differs.
- **D4 — Stage 2 harness.** The literal Docker loop could not run (no
  Docker). The equivalent driver instantiates the repo's ACLAgent unmodified
  and speaks its manager protocol; harness-only fixes were needed for the
  current dependency versions (OPENAI_API_KEY placeholder the repo itself
  uses for local clients, full-state updates, proposal/vote message formats,
  JSON mode in the LLM shim). No repo file was modified.
- **D5 — revision-round graph route.** The revision round's graph
  propagations ran on rented CPU (identical unmodified graph code and
  weights; ≈54 s per call locally made the local route ≈17 hours). No LLM
  calls.
