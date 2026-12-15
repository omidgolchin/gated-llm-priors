# Independent graph rerun — result

**Who:** the study author, not a third party (the independent check in
FRESH_CHECK.md took the posterior files as given; this rerun covers that
gap, and `graph_rerun.py` in this folder lets a third party repeat it).
**When:** 2026-12-08/09.

**Method:** `graph_rerun.py` in this folder drives GRAIL's own
FactorGraphModelV2 with the released calibrated weights
(`ego_model_2_calibrated.pth`) directly. Condition priors were rebuilt
independently from the raw judgment files (`data/judgments_8b.jsonl`,
`data/judgments_70b.jsonl`) under PREREGISTRATION.md's rules at the code's β schedule
(B0): GRAIL's parse transform (apostrophe→quote, json.loads,
case-insensitive keys), direction→prior 0.6/0.75 (increase), 0.4/0.25
(decrease), 0.5 (same) by round; agreement gate = modal direction with
count ≥ 4 and a unique mode, else "same"; confidence gate = conf-arm
run 1 direction iff stated confidence ≥ 80; conf_ungated = conf-arm
run 1 direction applied always.

**Scope:** 3 games (1aKReQ, 1aMAaW, 3YjxjN) × all their checkpoints ×
5 conditions (graph only, ungated, agreement-gated, confidence-gated,
confidence-prompt ungated) × 2 model sizes = **100 posterior vectors**
(600 player probabilities), compared against the posterior files in
`data/` (`graph_only_posteriors.json`, `cond_posteriors.json`,
`cond_posteriors_secondary_B0.json`).

**Result: MATCH.** 99 of 100 posterior vectors agree to exactly 0.0.
The single exception (`8b|conf_ungated|1aMAaW|2`) differs by at most
5.96e-08 = 2^-24, one float32 rounding step — numerical noise, not a
discrepancy.

**Conclusion:** the posterior files the revision round's numbers rest on
are reproduced by this rerun.
