# Should a hybrid agent trust its LLM's judgment? Gating the prior in GRAIL

**A preregistered beliefs-only test on Avalon-NLU at two model sizes**

GRAIL (Rahimirad et al., ACL 2026) is a hybrid agent for The Resistance:
Avalon. A Bayesian factor graph tracks each player's probability of being
Evil, and a language model, prompted as a Good player, contributes a
qualitative judgment for each player each round — *increase*, *decrease*, or
*same* — which is converted into a prior and fed to the graph. The design
consumes every judgment the model produces. But LLM judgments vary in
reliability, and a wrong prior is not free: it moves the graph's beliefs in
the wrong direction. This note asks a simple question with a preregistered
test: **would the graph's beliefs be more accurate if the prior were gated —
consumed only when the judgment looks reliable — and does the answer depend
on model size?**

## Design

We replay all 20 games of the Avalon-NLU dataset offline. At each quest-end
checkpoint (62 in total), we elicit judgments with GRAIL's own prior prompt,
verbatim from the released code, at the code's own temperature (1.0), five
runs per judgment, from Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct. A
second elicitation arm adds a stated-confidence field to the same prompt.
Judgments are converted to priors with the released code's schedule and
propagated through the repo's factor graph, unmodified. Four conditions are
compared: graph only; ungated prior (one run, as GRAIL does); agreement-gated
prior (the modal direction of five runs, applied only when at least four
of the five agree on increase or decrease; otherwise — including agreement
on "same" — no nudge is applied); and confidence-gated prior (run 1 of the confidence arm, used
only when stated confidence is at least 80, else "same"). A fifth condition,
added in a secondary analysis whose rules were fixed before computation,
applies the confidence arm's run-1 judgments with no filter at all, to
separate the effect of the confidence prompt from the effect of the
confidence filter. The primary outcome is the graph's posterior Brier score
over the five non-self players at the last checkpoint before each game's
final quest; intervals are game-clustered bootstrap (2,000 resamples, one
shared resample set for every interval). Hypotheses, gate cut-offs, and
scoring rules were fixed in a preregistration committed before any model
was run.

## Results

At 70B, the LLM prior is valuable: the ungated condition improves the
primary Brier score from 0.148 (graph only) to 0.086 (paired difference
−0.062 [−0.111, −0.006]). The benefit is consistent across the β grid but
small — the interval's upper bound is close to zero, and with 20 bootstrap
clusters percentile intervals can run narrow. Agreement gating applies
about half the nudges (it keeps 187 of 372 player-checkpoints, 50.3%) and
is statistically indistinguishable from ungated (+0.005 [−0.012, +0.023]) —
indistinguishable, not shown equivalent; the interval covers small effects
in both directions. Confidence gating at 70B is worse than ungated
(+0.041 [+0.011, +0.073]). A secondary decomposition separates the two ways
the confidence condition differs from ungated — the prompt change and the
filter: applying the confidence prompt's judgments with no filter costs
+0.013 [−0.020, +0.050], while the filter itself adds +0.028
[+0.009, +0.049]. On these intervals the filter, not the prompt change, is
what makes beliefs worse at 70B — but that attribution is suggestive only:
the filter component is one of 46 unadjusted comparisons in the
results file.

At 8B there is no clear effect either way. The ungated prior's point
estimate is worse than graph-only (0.162 vs 0.148; paired +0.014
[−0.038, +0.065]) — an interval that has included zero in every round. A
post hoc sensitivity check, chosen after the 8B result was seen —
rerunning the graph at half the code's prior shift and at a flat
β = 0.05, the bottom of the paper's sweep — puts that point estimate at
≈ 0 (−0.004 and −0.003). (A smaller β pulls every LLM condition toward
graph-only by construction, so the narrow intervals near zero at flat
β = 0.05 show a smaller nudge, not a neutral model.) Stated plainly,
neither gate beat ungated at either size: three of the four paired
gate-minus-ungated intervals include zero, and the fourth — confidence
gating at 70B — excludes zero in the worse direction. At 8B both gates'
point estimates sit below ungated (agreement −0.025 [−0.068, +0.013];
confidence −0.023 [−0.073, +0.025]), with every paired interval including
zero. Mechanically, the models differ in stability: run-to-run agreement
is higher at 70B (the agreement gate keeps 187/372 player-checkpoints,
50.3%, vs 108/372, 29.0%, at 8B), and adding a confidence field changes
the model's run-1 direction on 42.7% of 8B judgments and 25.8% of 70B
judgments — only slightly above the same-prompt retest disagreement
(39.1% and 24.9%), so most of that change is ordinary run-to-run variation
at temperature 1.0, not a systematic effect of the field; both arms were
sampled at temperature 1.0, so that comparison is like-for-like. (A
keep-rate is not a cost saving: every judgment is still elicited, and the
agreement gate needs its repeated samples. What a gate changes is which
nudges the graph applies.)

The preregistered size-interaction estimates are −0.030 [−0.079, +0.016]
for the agreement gate and −0.064 [−0.130, +0.004] for the confidence gate.
Both intervals include zero, so the size question is unsettled at 20 games:
this test finds no measurable gating benefit at either size, one measurable
gating cost (the confidence filter at 70B), and a prior whose value at 70B
needs no gate to show. A decisive size test needs more games than
Avalon-NLU's 20; the repository's results file names candidate sources and
checks each against the graph's training data (the two largest public
corpora, AvalonLogs and ProAvalon, turn out to be the released weights'
own training data, which rules them out for a clean test).

## What this step does and doesn't show

These are belief-accuracy results on recorded games, scored at one
checkpoint per game — the last quest end before the final quest. They
measure how close the graph's posterior probabilities were to the players'
true factions, under each way of consuming the LLM's judgments. They say
nothing yet about win rate: no gated agent has played a game. The open
question — whether gating the prior raises GRAIL's win rate, and whether
that depends on model size — can only be answered with live GRAIL games,
where beliefs feed back into proposals, votes and quests.

## Cost and reproducibility

The beliefs-only design is cheap: the full elicitation for one model size is
620 judgments, and a live timed game (the repo's agent, unmodified, in its
own loop) takes about three minutes of wall time, of which the factor
graph's CPU inference — not the LLM — is over 90%. Scaling the beliefs
design to 100 games, all arms and conditions included, is ≈ $16 of compute;
the binding cost is acquiring games the graph was not trained on. The analysis code, raw judgments, posteriors and the preregistration are
in the accompanying repository; re-running the elicitation or the graph
propagation itself needs the GRAIL repository and your own model serving
(see the README's reproducibility section). The preregistration was
committed locally before any model call and pushed afterwards; a local
commit date alone doesn't prove the order.

## Limitations

One game (Avalon), one hybrid architecture, two model sizes, 20 games.
With 20 bootstrap clusters, the intervals can run narrow, and the results
file reports 46 interval-bearing comparisons with no multiplicity
adjustment; borderline exclusions of zero should be read cautiously.
Departures from GRAIL as published: elicitation used structured JSON
output (a fixed schema) rather than GRAIL's JSON-mode free generation;
special roles (Merlin, Percival, Morgana, Assassin) are collapsed to their
Good/Evil faction, as GRAIL's own game drops them; and the released code's
fixed prior-strength schedule is used for both sizes, where the paper
tunes β per model size (the per-size values are not in the released code).
Results are about belief accuracy, not win rates; a live win-rate study is
costed in RESULTS.md (≈$800 for 4 conditions × 300 paired games at
both sizes) but not run here.
