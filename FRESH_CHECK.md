# Fresh independent check — Gated-prior Stage 1

**Verifier:** an independent checker who did none of the original work.
**Date of check:** 2026-12-08.
**Method:** a new script written from PREREGISTRATION.md's rules only (GRAIL
parse transform, gate rules, primary-checkpoint definition, game-clustered
bootstrap spec). It did **not** import or re-run `analysis.py`; `analysis.py`
was read only to understand the preregistered rules and, for the CI
comparison, the order in which its single bootstrap RNG stream is consumed.
Inputs used, and only these: `data/judgments_8b.jsonl`,
`data/judgments_70b.jsonl`, `data/games_parsed.json`,
`data/graph_only_posteriors.json`, `data/cond_posteriors.json`, compared
against `results/results_summary.json`.

> **Cleaned public copy.** Budget, account and internal-process details are
> omitted (each omission is marked) and local paths are replaced with the
> paths in this repository. Every checked number is unchanged.

## 1. Independent re-analysis — headline numbers

Primary checkpoint = last quest-end before the final quest (q = n_quests − 1),
one per game, 20 games; Brier = mean over the 5 non-self players of
(P(Evil) − faction)², using the supplied posterior files.

### Primary-checkpoint posterior Brier (mine vs `results/results_summary.json`)

| Model | Condition | Mine | Reported | Diff |
|---|---|---|---|---|
| 8B | graphonly | 0.1479056016659434 | 0.14790560166594338 | +2.8e-17 |
| 8B | ungated | 0.16232937529038388 | 0.16232937529038388 | 0 |
| 8B | agree | 0.13730093864957577 | 0.13730093864957577 | 0 |
| 8B | conf | 0.1391407442472443 | 0.13914074424724432 | −2.8e-17 |
| 70B | graphonly | 0.1479056016659434 | 0.14790560166594338 | +2.8e-17 |
| 70B | ungated | 0.08580130002506128 | 0.08580130002506128 | 0 |
| 70B | agree | 0.09120292211497436 | 0.09120292211497436 | 0 |
| 70B | conf | 0.12658419566850312 | 0.12658419566850312 | 0 |

All 8 values agree to ≤ 2.8e-17 (floating-point noise). The graph-only value
is identical across models in both mine and the reported summary, as it must
be (same graph posteriors). All-checkpoint Brier means also matched to
≤ 2.8e-17 (e.g. 8B ungated 0.20165445496434015, 70B agree
0.17381700979451536).

### Paired gains at the primary checkpoint (gated − reference; mine vs reported)

| Model | Contrast | Mine | Reported | Diff |
|---|---|---|---|---|
| 8B | agree − ungated | −0.0250284366408081 | −0.025028436640808106 | +6.9e-18 |
| 8B | conf − ungated | −0.023188631043139583 | −0.023188631043139583 | 0 |
| 8B | agree − graphonly | −0.01060466301636762 | −0.010604663016367625 | +5.2e-18 |
| 8B | conf − graphonly | −0.0087648574186991 | −0.0087648574186991 | 0 |
| 70B | agree − ungated | +0.005401622089913088 | +0.005401622089913088 | 0 |
| 70B | conf − ungated | +0.04078289564344184 | +0.04078289564344184 | 0 |
| 70B | agree − graphonly | −0.056702679550969026 | −0.05670267955096904 | +1.4e-17 |
| 70B | conf − graphonly | −0.021321405997440278 | −0.021321405997440278 | 0 |

### Size interaction (gain = ungated − gated; interaction = gain_70B − gain_8B)

| Gate | gain_8B (mine = reported) | gain_70B (mine = reported) | Interaction (mine) | Interaction (reported) | Diff |
|---|---|---|---|---|---|
| agree | 0.0250284366408081 | −0.0054016220899131 | −0.0304300587307212 | −0.030430058730721195 | +6.9e-18 |
| conf | 0.0231886310431396 | −0.04078289564344184 | −0.06397152668658143 | −0.06397152668658143 | 0 |

### Confidence intervals

I re-ran the preregistered bootstrap (2,000 game-clustered resamples, seed
20261208, percentile 95%) replicating the sequential RNG-consumption order of
`analysis.py`. **Every** reported CI endpoint — all 8 primary-Brier CIs, all 8
paired-gain CIs, and both interaction CIs — reproduced to within rounding at
6 decimal places (max absolute difference < 1e-6; most were 0 or ~1e-17).
Reported CI signs are therefore exactly as an independent implementation
produces; e.g. the one clearly-signed confirmatory-relevant interval, 70B
conf − ungated [+0.01242, +0.07289], and the interaction CIs (agree
[−0.07840, +0.01379]; conf [−0.12816, +0.00047]) all reproduce. Note the
graph-only primary CI differs slightly between the 8B and 70B blocks of the
summary ([0.10573, 0.18837] vs [0.10628, 0.18723]) despite identical point
estimates — my replication reproduces that too; it is an artefact of the
shared sequential RNG stream, not an error.

**Discrepancies in §1: none** (beyond ≤2.8e-17 floating-point noise).

## 2. Parse / count integrity

Recomputed from the raw `.jsonl` files under PREREGISTRATION.md's parse rule
(replace `'` with `"`, `json.loads`; missing/invalid player → "same";
unparseable → all-"same", counted as a parse failure):

| Check | 8B mine | Expected | 70B mine | Expected |
|---|---|---|---|---|
| Records in file | 620 | 620 | 620 | 620 |
| Unique job_ids | 620 | — | 620 | — |
| dir-arm records | 310 | 310 (62 cp × 5 runs) | 310 | 310 |
| conf-arm records | 310 | 310 | 310 | 310 |
| Parse failures (dir) | 0 | — | 0 | — |
| Parse failures (conf) | 0 | — | 0 | — |
| Missing expected runs | 0 | — | 0 | — |
| Agreement gate kept | **108 / 372** | 108/372 | **187 / 372** | 187/372 |
| Confidence gate kept | **89 / 372** | 89/372 | **100 / 372** | 100/372 |
| Arm run-1 agreement (dir run 1 vs conf run 1) | **213 / 372** | 213/372 | **276 / 372** | 276/372 |

All six gate/agreement counts match the recorded diagnostics **exactly**.
Zero parse failures in both confirmatory files is expected under the D2
guided-JSON transport. As a cross-check of DEVIATIONS.md D2, the excluded
free-text judgments file (not included in this repository) gives 281/620
parse failures
under the same rule, of which 272 responses contain markdown code fences —
exactly the numbers D2 states.

**Discrepancies in §2: none.**

## 3. Preregistration timing

The preregistration was committed locally on 2026-12-08 before any model
call and pushed afterwards; a local commit date alone doesn't prove the
order. The check verified internal consistency of the project records:
the preregistration commit contained only the preregistration, source
notes and data-preparation files — no judgments, no posteriors, no
results — and no project record (logs, manifests, file timestamps)
recorded a model call before the preregistration commit. File timestamps
are in principle editable, so this verifies internal consistency, not
tamper-proof provenance. [Omitted: the original section's commit-by-commit
table and local file inventory.]

**Discrepancies in §3: none** (the not-pushed-before-calls point is
deviation D1 in DEVIATIONS.md).

## 4. Code fidelity (GRAIL repo)

**(a) Prior prompt.** I reconstructed two payload direction-arm prompts from
scratch — `PromptHint.get_vibes_player_agreement` in
`code/agent/our/prompts.py` of the GRAIL repo formatted exactly as
`ACLAgent.get_llm_vibes_agreement` formats it (name = self player,
latest_probabilities = graph-only posterior capitalised/rounded to 1 decimal,
logs and quest_history from `games_parsed.json`, quest_num = round):

- `1aKReQ|q1|dir|r0`: **byte-for-byte identical** to the recorded elicitation payload (project records; the payload file is not included in this repository) (4,865 chars both).
- `RdG7dD|q4|dir|r0`: **byte-for-byte identical** (11,630 chars both).

The instruction text (analyze chat → per-player increase/decrease/same as JSON,
no reasoning) matches the template verbatim. The confidence-arm prompt for the
first job is exactly the direction prompt plus the preregistered confidence
suffix, and nothing else.

**(b) β conversion.** `code/agent/agent_acl.py` in the GRAIL repo,
`get_llm_vibes_agreement` (lines 568–577): increase → P(Evil) 0.75 if
`state.quest >= 3` else 0.6; decrease → P(Evil) 0.25 if quest ≥ 3 else 0.4;
unchanged players keep the initialised 0.5/0.5 ("same"). `analysis.py`'s
`direction_to_prior` returns (P(Good), P(Evil)): increase (0.4, 0.6) / (0.25,
0.75), decrease (0.6, 0.4) / (0.75, 0.25), same (0.5, 0.5), switching at
round ≥ 3 — **identical P(Evil) schedule**. The round used by `analysis.py`
(r = q+1, the elicitation round) is the same quest number the code tests.

**(c) Temperature.** `agent_acl.py` `prompt_llm` (lines 701–702) calls
`_llm_generate(..., temperature=1.0)`. Confirmed. Independently, all 1,240
records in the two confirmatory judgment files record `"temperature": 1.0`.

**Discrepancies in §4: none.**

## 5. What could not be verified

1. **The factor-graph computation itself.** In this check, the posterior
   files were taken as given. My Brier verification is therefore conditional
   on `graph_only_posteriors.json` / `cond_posteriors.json` being correct,
   and I did **not** verify that `cond_posteriors.json` is the graph output
   for the priors implied by the raw judgments (that requires re-running
   FactorGraphModelV2 with the released weights).
2. **D2's "no outcome statistics were computed from the free-text run before
   the decision"** — record timestamps are consistent with the claim, and
   the free-text parse diagnostics D2 cites (281/620, 272 fenced) are
   exactly right, but a negative of this kind cannot be proven from the
   files.
3. **Absolute timing of the elicitation runs** — the run manifests contain
   no timestamps; timing rests on the records summarised in §3.
4. Bootstrap CIs are Monte-Carlo objects: exact reproduction required
   replicating `analysis.py`'s RNG consumption order. A differently-ordered
   but equally valid implementation would differ by small Monte-Carlo noise;
   no CI's sign or exclusion/inclusion of zero is near enough to a boundary
   for that to matter, except the conf interaction upper bound (+0.00047),
   which is within Monte-Carlo noise of zero either way.

## Addendum, 2026-12-09: graph rerun and second check

Two later checks close gaps this report left open.

**Graph rerun (closes the posterior half of caveat 1).** This check took
the graph posterior files as given. The factor graph was afterwards rerun
directly — by the study author, not a third party — with priors rebuilt
independently from the raw judgment files: 100 posterior vectors (3 of the
20 games × all checkpoints × 5 conditions × 2 model sizes). 99 of 100
match the project files exactly; the remaining one differs by 5.96e-08, a
single float32 rounding step. The rerun script is included as
`verification/graph_rerun.py` so a third party can repeat it; see
`verification/GRAPH_RERUN.md`.

**Second check (wording round).** A fresh check of every changed claim in
the revised RESULTS.md / WRITEUP.md against
`results/secondary_summary.json` and `results/results_summary.json`: the
70B "consistent but small" wording, the 8B "no clear effect either way"
wording, the suggestive-only filter attribution, all four paired
gate-minus-ungated intervals, the keep-rate counts (187/372, 108/372),
the post hoc β-grid labelling, the temperature statement (all 1,240
elicitations, both arms, at temperature 1.0), the graph-rerun note, and
the write-up's scope paragraph — all PASS. One inconsistency was flagged
and fixed: the qualifiers now read "one of 46 unadjusted comparisons",
matching the file's own count of 46 interval-bearing comparisons.

## Bottom line

Every headline number, paired gain, interaction estimate, CI, record count,
parse count, gate keep-rate and arm-agreement rate that I recomputed
independently **matches the reported values** (point estimates to ≤2.8e-17).
The preregistration was committed locally before every recorded model call
and pushed afterwards; a local commit date alone doesn't prove the order.
The elicitation prompts, β schedule and temperature 1.0 all match the
GRAIL code. **Total discrepancies found: none.**
