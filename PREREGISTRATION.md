# Pre-registration: Gated LLM priors in GRAIL — Stage 1 beliefs-only test

**Date:** 2026-12-08.

> **Cleaned public copy.** This file is a cleaned copy of the original
> project document: budget, account and internal-process details are omitted
> (each omission is marked), and local file paths are replaced with the
> paths in this repository. The design, outcomes and every number are
> unchanged.

The preregistration was committed locally on 2026-12-08 before any model
call and pushed afterwards; a local commit date alone doesn't prove the
order. [Omitted: the original header's status and budget lines.]

## Question

Under GRAIL's own prompt (Rahimirad et al., ACL 2026, arXiv 2506.17788;
code: shahabrrad/Bayesian-Avalon), does gating the language model's prior
judgments by their reliability — agreement across repeated runs, or a stated
confidence — make the factor graph's beliefs more accurate and better
calibrated than GRAIL's ungated prior, and does the effect differ between
Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct?

## Hypotheses

- **H1:** At the primary checkpoint, the agreement-gated and confidence-gated
  conditions have lower posterior Brier scores than the ungated condition
  (pooled across model sizes).
- **H2 (size interaction):** The gated-minus-ungated Brier gain is larger at
  70B than at 8B, because the 8B prior carries little signal to keep
  (GRAIL's Appendix C: prior F1 0.47 at 8B vs 0.60 at 70B).
- Null results are reportable outcomes; 20 games may not settle H2, and the
  report will say so plainly if the interval is wide.

## Stage 0 facts fixed before any model call

- **Prompt.** GRAIL's prior elicitation is `PromptHint.get_vibes_player_agreement`
  (code/agent/our/prompts.py): the shared `intro` (Good-agent framing, current
  beliefs dictionary, this round's chat log, quest history) plus the "vibes"
  instruction to return, per player, `increase` / `decrease` / `same` as JSON.
  Used **verbatim** (see Stage 1 adaptations for the fields' contents).
- **β (prior mapping), code vs paper.** The paper describes β as a tunable
  hyperparameter rising over the game, tuned per model size (Appendix C sweep
  0.05–0.25; lower for smaller models). The released code implements a fixed
  schedule, which this study uses **unchanged, for both model sizes**:
  direction → prior P(Evil) at the elicitation round r:
  increase → 0.6 (r < 3) / 0.75 (r ≥ 3); decrease → 0.4 / 0.25; same → 0.5.
  (agent_acl.py, `get_llm_vibes_agreement`.) Using the paper's per-size tuning
  instead is impossible from the released code (no per-size values are in it)
  and would confound the size comparison; this is a stated limitation.
- **Temperature.** The code's prior call uses temperature 1.0
  (agent_acl.py, `prompt_llm`); max_tokens 512 (agent_base.py default).
  This study uses temperature 1.0, max_tokens 512, one user message, no
  system prompt, delivered through each model's chat template.
- **Llama code path.** The released GRAIL agent (ACLAgent) routes its prior
  call through `_llm_generate(model=LLM.GPT)` to an OpenAI-compatible
  endpoint set by config (`model`, `openai_base_url`); the shipped config
  points at GPT-4.1. There is no separate functioning Llama prior path in the
  repo (agent_huggingface.py is a different, self-described broken agent).
  Serving Llama-3.1 on an OpenAI-compatible vLLM endpoint and pointing the
  same prompt at it is therefore the code's own Llama route.
- **Graph.** FactorGraphModelV2 with the released v2 calibrated weights
  (our/models/v2/ego_model_2_calibrated.pth), used unmodified. Belief update
  per checkpoint follows `update_predictions_based_on_chat`: set the role
  marginals with `update_priors`, then `predict_probs(state_vector,
  self_role=GOOD, self_index, algorithm="max")`. Priors are one-shot: GRAIL
  resets them to 0.5 after each use, so every checkpoint starts from uniform
  role marginals.
- **Special roles (decision + limitation).** Avalon-NLU games include Merlin,
  Percival, Morgana and the Assassin; GRAIL's game has none. Decision: the
  graph, the prompt and the scoring see **faction only** — Merlin, Percival
  and Servants are Good; Morgana and the Assassin are Evil. Limitation: the
  recorded chat can refer to special roles that GRAIL's prompt says do not
  exist, and role-specific information (e.g. Merlin's knowledge) is discarded.

## Data and checkpoints

- All 20 Avalon-NLU games (public dataset; see References in README.md). Players are the dataset's player-1..player-6.
- The GRAIL agent's seat ("self") in each game: the lowest-index
  Good-faction player. The graph conditions on self being Good, as in GRAIL.
- A game with Q completed quests has checkpoints at quest ends
  q = 1..Q−1 (62 checkpoints in total): the beliefs GRAIL would hold entering
  round q+1. The elicitation for checkpoint q is GRAIL's round-(q+1) prompt:
  - `latest_probabilities`: the graph-only posterior at checkpoint q, keys
    capitalised and values rounded to 1 decimal, exactly as
    `make_prompt_probabilities` formats them.
  - `logs`: round (q+1)'s recorded messages before that round's quest
    outcome, in GRAIL's game-log format (`name : message`, system messages
    as "Voiceover"). GRAIL resets its log each round
    (reset_logs_on_round=True), so only the current round's messages appear.
  - `quest_history`: `make_prompt_quest_history` format for quests 1..q.
  - `quest_num`: q+1. `name`: self's recorded name.
- **Documented adaptations vs the live agent** (unavoidable in an offline
  replay; fixed here in advance): (a) `latest_probabilities` is the
  graph-only posterior at the checkpoint, whereas the live agent shows its
  most recent beliefs, which may include the previous round's prior;
  (b) `logs` contains the full round up to the quest outcome, whereas the
  live agent elicits mid-round with the log up to its action;
  (c) one elicitation per round at this fixed point, whereas the live agent
  may elicit several times per round.
- **Primary checkpoint:** the last quest end before the game's final quest,
  q = Q−1, one per game (20 games).

## Models and serving

- Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct, weights from the ungated
  NousResearch mirrors (meta-llama's repos are gated): 8B revision d10aef7999a2b5ba950ab3974312feeedbfe0b77;
  70B revision d50656ee28e2c2906d317cbbb6fcb55eb4055a84.
- Served by vLLM (FP16, GRAIL's own recipe): 8B on 1×A100-40GB,
  70B on 4×A100-40GB (tensor parallel). [Omitted: serving-provider detail.]

## Elicitation arms

Both arms are run at every checkpoint, for both models, **5 runs** each,
temperature 1.0. Run seeds: seed = 20261208 + 100·(game index) +
10·(checkpoint index within game) + (run index), passed to vLLM per request.

1. **Direction-only arm:** GRAIL's prompt verbatim.
2. **Confidence arm:** GRAIL's prompt verbatim, plus this appended text
   (the only change): "Additionally, for each player, report how confident
   you are that your direction for that player is correct, as an integer
   from 0 to 100, where 100 means completely certain. Return the JSON as a
   mapping from player names to an object with two keys: 'direction' (one
   of 'increase', 'decrease', 'same') and 'confidence' (an integer from 0
   to 100). Example output: {{'Sam': {'direction': 'increase',
   'confidence': 70}, 'Paul': {'direction': 'same', 'confidence': 50}}}.
   Do not explain your reasoning — just return the JSON message."

## Parsing (GRAIL's rule, plus a stated offline fallback)

- Apply GRAIL's transform: replace `'` with `"`, then `json.loads`. Player
  keys are matched case-insensitively (the code lowercases them). A player
  missing from a parsed response counts as "same" (the code's default).
- A response that still fails to parse: that run counts as **all-"same"**
  for every player; the failure is logged and the raw text kept. (The live
  code would raise; an offline rule is required and is fixed here.)
- A call that fails at transport level is retried up to 3 times; if it
  still fails, the run is **missing**. Nothing is silently dropped: every
  raw response and failure is in the raw judgments file.
- Confidence-arm parsing additionally requires an integer confidence in
  [0, 100]; a missing/invalid confidence for a player counts as confidence
  0 for that player in that run (direction still used as parsed).

## Conditions (priors fed to the graph at each checkpoint)

Direction → prior mapping: the code schedule in "Stage 0 facts" above,
at round r = q+1.

1. **Graph only:** every player's prior is 0.5.
2. **Ungated:** run 1 (run index 0) of the direction-only arm, as GRAIL
   does (one call). If run 1 is missing, this condition is all-"same" at
   that checkpoint (logged).
3. **Agreement-gated:** per player, the modal direction across the
   completed direction-only runs; used only if the modal count is ≥ 4
   (and at least 4 runs completed), otherwise "same". No unique mode
   (a tie for the largest count) → "same".
4. **Confidence-gated:** per player, run 1 (run index 0) of the confidence
   arm; its direction is used only if that run's stated confidence for the
   player is ≥ 80, otherwise "same". If run 1 is missing, all-"same"
   (logged).

## Outcomes and analysis

- **Primary outcome:** posterior Brier score — mean over the 5 non-self
  players of (P(Evil) − faction)² — at the primary checkpoint, per
  condition per model, pooled over the 20 games.
- **Secondary outcomes:** Brier and accuracy at every checkpoint
  (accuracy: predict Evil iff P(Evil) > 0.5); all-6-players Brier as a
  robustness check; each gate's keep-rate (share of player-checkpoint
  judgments whose post-gate direction is not "same"); parse-failure and
  missing-run counts.
- **Paired gains:** per game, primary-checkpoint Brier differences
  (gated − ungated, gated − graph-only, ungated − graph-only), and the
  same pooled over all checkpoints. Intervals: game-clustered bootstrap —
  resample the 20 games with replacement, recompute the pooled statistic —
  2,000 resamples, seed 20261208, percentile 95% CIs.
- **Size interaction (estimand):** gain(model) = Brier(ungated) −
  Brier(gated) at the primary checkpoint; interaction = gain(70B) −
  gain(8B), computed for the agreement gate (primary) and the confidence
  gate (secondary). Bootstrap over games jointly (the same resampled game
  set for both models), 2,000 resamples, seed 20261208, percentile 95% CI.
- **Confidence-arm direction change:** per player-checkpoint, agreement
  between direction-only run 1 and confidence run 1 directions, and
  between the two arms' modal directions; reported as rates.
- No other analyses are confirmatory. Anything else computed is labelled
  exploratory in the results.

## Stage 2 (pricing only; not part of the confirmatory analysis)

One full GRAIL game, ungated, per model, in GRAIL's own loop if runnable;
otherwise the closest faithful equivalent, with the blocker stated exactly.
Measure wall time, tokens (prompt/completion, from the serving logs) and
cost per game; project the cost of 300 paired games per condition
for the full study from those numbers.

## Deviations

Any deviation from this file is logged in DEVIATIONS.md with the reason,
and reported as a deviation in RESULTS.md.
