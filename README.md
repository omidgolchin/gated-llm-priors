# Should a hybrid agent trust its LLM's judgment? Gating the prior in GRAIL

An independent, preregistered test of one design choice in GRAIL, a hybrid
agent for the social-deduction game The Resistance: Avalon. The authors of
GRAIL and of the dataset used here were not involved in this study.

## The question

GRAIL combines two parts. A Bayesian factor graph tracks how likely each
player is to be Evil, based on quest outcomes and voting. A language model
reads the chat and, for each player, judges whether suspicion should
*increase*, *decrease*, or stay the *same*. That judgment is turned into a
prior probability and fed to the graph. GRAIL uses every judgment the model
produces.

LLM judgments vary in reliability, and a wrong prior moves the graph's
beliefs in the wrong direction. So: **does reliability-gating the LLM prior
— using a judgment only when it looks reliable — improve the hybrid agent's
beliefs? And does the answer depend on model size?**

Two gates are tested:

- **Agreement gate:** ask the model five times; apply the judgment only if
  at least four of the five runs agree on *increase* or *decrease*.
- **Confidence gate:** ask the model to also state a confidence (0–100);
  apply the judgment only if the stated confidence is at least 80.

## Design

- **Games:** all 20 recorded human games in the Avalon-NLU dataset,
  replayed offline. Beliefs are scored at 62 quest-end checkpoints; the
  primary checkpoint is the last quest end before each game's final quest
  (one per game, 20 in total).
- **Models:** Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct, prompted
  with GRAIL's own prior prompt, verbatim from the released code, at the
  code's temperature (1.0), five runs per judgment, in two arms
  (direction only; direction + stated confidence).
- **Conditions:** graph only; ungated prior (one run, as GRAIL does);
  agreement-gated; confidence-gated; plus a secondary condition that
  applies the confidence prompt's judgments with no filter, to separate
  the effect of the confidence prompt from the effect of the filter.
- **Outcome:** the graph's posterior Brier score over the five non-self
  players at the primary checkpoint (lower is better). Intervals are
  game-clustered bootstrap (2,000 resamples, one shared resample set for
  every interval).
- Hypotheses, gate cut-offs and scoring rules were fixed in
  [PREREGISTRATION.md](PREREGISTRATION.md) before any model was run. The
  preregistration was committed locally on 2026-12-08 before any model
  call and pushed afterwards; a local commit date alone doesn't prove the
  order.

## Headline result

At 70B, the LLM prior is valuable: the ungated condition improves the
primary Brier score from 0.148 (graph only) to 0.086 (paired difference
−0.062 [−0.111, −0.006]). The benefit is consistent across the β grid but
small. Agreement gating applies about half the nudges (187/372
player-checkpoints at 70B, 50.3%) and is statistically indistinguishable
from ungated (+0.005 [−0.012, +0.023]) — indistinguishable, not shown
equivalent. Confidence gating at 70B is worse than ungated
(+0.041 [+0.011, +0.073]); a secondary decomposition attributes +0.028
[+0.009, +0.049] of that to the filter itself, but that attribution is
suggestive only — it is one of 46 unadjusted comparisons.

At 8B there is no clear effect either way: the ungated prior's point
estimate is worse than graph-only (0.162 vs 0.148; paired +0.014
[−0.038, +0.065]), an interval that includes zero, and the point estimate
is ≈ 0 at smaller prior strengths.

Stated plainly: **neither gate beat ungated at either size.** Three of the
four paired gate-minus-ungated intervals include zero, and the fourth —
confidence gating at 70B — excludes zero in the worse direction. The
preregistered size-interaction intervals also include zero, so whether
gating helps more at one size than the other is unsettled at 20 games.

These are belief-accuracy results on recorded games. They say nothing
about win rate: no gated agent has played a game here.

Full numbers are in [RESULTS.md](RESULTS.md); the long-form note is
[WRITEUP.md](WRITEUP.md). A follow-up live pilot, in which gated and
ungated agents actually play games, is at
https://github.com/omidgolchin/gated-llm-prior-avalon-pilot.

## Limits

- One game (Avalon), one hybrid architecture, two model sizes, 20 games.
  With 20 bootstrap clusters, percentile intervals can run narrow, and
  the results file reports 46 interval-bearing comparisons with no
  multiplicity adjustment; borderline exclusions of zero should be read
  cautiously.
- Elicitation used structured JSON output rather than GRAIL's JSON-mode
  free generation; special roles (Merlin, Percival, Morgana, Assassin)
  are collapsed to their Good/Evil faction, as GRAIL's own game drops
  them; and the released code's fixed prior-strength schedule is used for
  both sizes, where the paper tunes the prior strength (β) per model
  size (the per-size values are not in the released code).
- Belief accuracy only, scored at one checkpoint per game — nothing here
  measures win rate.
- Deviations from the preregistration are listed in
  [DEVIATIONS.md](DEVIATIONS.md); the secondary analyses were specified
  in [SECONDARY_ANALYSIS.md](SECONDARY_ANALYSIS.md) before computation,
  except the β-sensitivity check, which was chosen after the 8B result
  was seen and is labelled post hoc.

## Reproducibility

The analysis is reproducible from the files here: the raw model judgments
and the factor-graph posteriors are in `data/`, and

```
python3 analysis.py score            # -> results/results_summary.json
python3 secondary_analysis.py score  # -> results/secondary_summary.json
```

recompute every reported number from them (Python 3 + NumPy). Headline
numbers are also in `results/headline.csv`. An independent check that
re-derived the Stage 1 numbers from the raw judgments is in
[FRESH_CHECK.md](FRESH_CHECK.md), and `verification/graph_rerun.py`
re-runs GRAIL's factor graph for 3 of the 20 games to verify the
posterior files (see `verification/GRAPH_RERUN.md`).

What is **not** included: the elicitation and graph-propagation harness.
Re-running those steps from scratch needs the GRAIL repository (below)
and your own serving of the two Llama models; the prompts, temperatures,
seeds and parsing rules needed are specified in PREREGISTRATION.md.
Total compute cost for the study was $12.44.

## Repository contents

- `PREREGISTRATION.md` — design, hypotheses, gate rules, scoring
  (cleaned public copy; omissions marked).
- `RESULTS.md` — all results, including the β sensitivity, the
  confidence prompt/filter decomposition, scale-up candidates and
  limitations.
- `WRITEUP.md` — the long-form note.
- `DEVIATIONS.md`, `SECONDARY_ANALYSIS.md`, `FRESH_CHECK.md` —
  deviations log, secondary-analysis plan, independent check.
- `analysis.py`, `secondary_analysis.py` — parsing, condition
  construction and scoring.
- `data/` — raw judgments (`judgments_8b.jsonl`, `judgments_70b.jsonl`),
  factor-graph posteriors (`cond_posteriors*.json`,
  `graph_only_posteriors.json`), and the parsed games
  (`games_parsed.json`, derived from Avalon-NLU).
- `results/` — `results_summary.json`, `secondary_summary.json`,
  `headline.csv`.
- `verification/` — graph-rerun script and its result.

## References

- Rahimirad et al., GRAIL (ACL 2026), arXiv:2506.17788. Code:
  https://github.com/shahabrrad/Bayesian-Avalon (commit
  `1f1faaab71fa7eb588846ac4059884eb4fe6256a`), used unmodified.
- Stepputtis et al., Avalon-NLU (Findings of EMNLP 2023). Dataset:
  https://github.com/sstepput/Avalon-NLU
- Wang et al., "Boosting LLM Agents with Recursive Contemplation for
  Effective Deception Handling" (ReCon), Findings of ACL 2024,
  arXiv:2310.01320 — prior LLM-agent work on Avalon.

Model weights: NousResearch mirrors of Meta-Llama-3.1-8B-Instruct
(revision `d10aef7999a2b5ba950ab3974312feeedbfe0b77`) and
Meta-Llama-3.1-70B-Instruct (revision
`d50656ee28e2c2906d317cbbb6fcb55eb4055a84`).

## Licence

MIT — see [LICENSE](LICENSE). The Avalon-NLU-derived game data remains
subject to its original terms.
