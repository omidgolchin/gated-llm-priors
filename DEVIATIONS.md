# Deviations log

**D1 — Pre-registration not pushed before model calls.**
The preregistration (PREREGISTRATION.md) was committed locally on
2026-12-08 before any model call and pushed afterwards; a local commit
date alone doesn't prove the order. [Omitted: the original entry's
account and tooling details.]

**D2 — JSON-mode transport for the elicitation (decided before any outcome
analysis).** The first 8B elicitation was served free-text; 281 of 620
responses (45%) then fail GRAIL's own parse rule, mostly because the model
wraps its JSON in markdown code fences (272 of 620 responses). GRAIL's live
transport never elicits free text: `_llm_generate` sets
`response_format={"type": "json_object"}` on both its GPT and LOCAL paths
(agent_base.py). Serving free-text would therefore measure a transport
artefact of this harness, not GRAIL's elicitation. Fix: vLLM guided_json
with a schema fixing the six player keys and, per arm, the direction enum
(or direction+confidence object) — the local equivalent of GRAIL's JSON
mode. The preregistered parse rule is unchanged and still applied to the
guided output. The free-text 8B run is preserved as
a separate free-text judgments file (not included in this repository) and
excluded from the confirmatory analysis;
only its parse-rate diagnostics were inspected before this decision, no
outcome statistics were computed from it.

**D3 — 70B serving hardware.** GRAIL's paper recipe for 70B is FP16 vLLM on
4×A100-40GB. That configuration ran out of memory in vLLM's sampler warmup
(probe attempt 1). The successful probe used 4×A100-80GB, and — after long
A100 capacity queues — the 70B elicitation and the 70B timed game used
2×H200. Precision is unchanged (FP16 throughout, the repo's recipe); only
GPU type/count differs from the paper's serving note. Recorded in the run
manifests.

**D4 — Stage 2 harness equivalent.** The repo's literal game loop requires
its Docker stack (Phaser game server + agent containers); Docker is not
installed in the run environment, so the literal loop could not run. The closest
faithful equivalent (stage2_driver.py) instantiates the repo's ACLAgent
unmodified and drives it through the manager's own call sequence
(addPrivateData / addStateInternal / addMessage / getAction) with a scripted
game master in the other five seats. Harness-only fixes, none touching repo
code: OPENAI_API_KEY set to the repo's own local-client placeholder
("EMPTY") because the current OpenAI SDK refuses the shipped empty key;
state updates carry the full state object the manager sends; proposal and
party-vote events are delivered in the repo's message formats (proposal
announcement naming the leader; "Party vote summary:" system message);
quest-result updates carry the next quest number, as the server sends;
JSON mode is enforced in the LLM shim when the agent's calls request it
(same pattern as D2).

**D5 — Revision-round graph propagation ran on rented CPU, not locally
(revision round, 2026-12-08).** SECONDARY_ANALYSIS.md said the new graph
propagations (1,116 tasks: conf_ungated at B0; all four prior conditions at
B1 and B2) would run locally. Local timing measured ≈54 s per
`predict_probs` call locally (≈17 hours serial), so the propagations were
run with the identical unmodified FactorGraphModelV2 code and weights on
rented CPU — the same route Stage 1 itself used. No model (LLM) calls were
made. [Omitted: cost itemisation.]

**Fresh check (2026-12-09).** An independent check, by someone who did none
of the original work, re-derived every Stage 1 headline number from the raw
judgments with a new script: all point estimates matched to ≤2.8e-17, all
bootstrap CIs reproduced, all record/parse/gate counts matched exactly, and
the elicitation prompts, β schedule and temperature confirmed
byte-for-byte / line-for-line against the GRAIL code. See FRESH_CHECK.md.
Its one open caveat: it took the factor-graph posterior files as given
rather than re-running FactorGraphModelV2 itself; a later graph rerun
(`verification/GRAPH_RERUN.md`) covers that gap for 3 of the 20 games.
