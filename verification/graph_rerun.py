#!/usr/bin/env python3
"""Independent graph rerun: verify the published posterior files.

Drives GRAIL's FactorGraphModelV2 directly with the released weights;
priors are rebuilt here from the raw judgment files under
PREREGISTRATION.md's rules at the code beta schedule (B0), for 3 of the
20 games, and compared against the posterior files in data/.

Usage:
  python3 verification/graph_rerun.py /path/to/Bayesian-Avalon

where the argument is a clone of https://github.com/shahabrrad/Bayesian-Avalon
(commit 1f1faaab71fa7eb588846ac4059884eb4fe6256a). Needs the GRAIL repo's
own dependencies (notably torch). Progress is saved incrementally to
verification/rerun_progress.json; delete it to rerun from scratch."""
import json, os, sys, types, time
from enum import Enum
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
if len(sys.argv) < 2:
    raise SystemExit("usage: graph_rerun.py /path/to/Bayesian-Avalon")
AGENT_DIR = os.path.join(os.path.abspath(sys.argv[1]), "code", "agent")
PROGRESS = os.path.join(HERE, "rerun_progress.json")

stub = types.ModuleType("agent_base")
class ATEAM(Enum):
    GOOD = 1
    EVIL = 2
stub.ATEAM = ATEAM
sys.modules["agent_base"] = stub
sys.path.insert(0, AGENT_DIR)
os.chdir(AGENT_DIR)
from our.model_reduced_categories import FactorGraphModelV2

def load_model():
    m = FactorGraphModelV2()
    m.construct()
    m.load_from_file()
    return m

def posterior(model, state_vector, self_idx0, priors_idx):
    model.update_priors({i: {"good": g, "evil": e} for i, (g, e) in priors_idx.items()})
    res = model.predict_probs(game_state=list(state_vector), self_role=ATEAM.GOOD,
                              self_index=self_idx0, algorithm="max")
    return {i: res[i]["evil"] for i in range(1, 7)}

def dir_to_pevil(direction, rnd):
    if direction == "increase":
        return 0.6 if rnd < 3 else 0.75
    if direction == "decrease":
        return 0.4 if rnd < 3 else 0.25
    return 0.5

def load_judgments(path):
    J = {}
    for line in open(path):
        r = json.loads(line)
        obj = json.loads(r["raw_response"].replace("'", '"'))
        J[(r["game_id"], r["quest_end"], r["arm"], r["run"])] = {k.lower(): v for k, v in obj.items()}
    return J

games = {g["game_id"]: g for g in json.load(open(os.path.join(DATA, "games_parsed.json")))}
J8 = load_judgments(os.path.join(DATA, "judgments_8b.jsonl"))
J70 = load_judgments(os.path.join(DATA, "judgments_70b.jsonl"))
proj_cond = json.load(open(os.path.join(DATA, "cond_posteriors.json")))
proj_go = json.load(open(os.path.join(DATA, "graph_only_posteriors.json")))
proj_cu = json.load(open(os.path.join(DATA, "cond_posteriors_secondary_B0.json")))

GAME_IDS = ["1aKReQ", "1aMAaW", "3YjxjN"]
CONDS = ["graphonly", "ungated", "agree", "conf", "conf_ungated"]

def build_priors(J, g, cp, cond):
    gid, q = g["game_id"], cp["quest_end"]
    rnd = cp["round"]
    idx_of = g["idx_of"]
    out = {}
    for name in idx_of:
        i = idx_of[name]
        if cond == "graphonly":
            d = "same"
        elif cond == "ungated":
            d = J[(gid, q, "dir", 0)][name]
        elif cond == "agree":
            dirs = [J[(gid, q, "dir", r)][name] for r in range(5)]
            c = Counter(dirs)
            top, cnt = c.most_common(1)[0]
            d = top if cnt >= 4 and list(c.values()).count(cnt) == 1 else "same"
        elif cond == "conf":
            e = J[(gid, q, "conf", 0)][name]
            d = e["direction"] if e["confidence"] >= 80 else "same"
        elif cond == "conf_ungated":
            d = J[(gid, q, "conf", 0)][name]["direction"]
        pe = dir_to_pevil(d, rnd)
        out[i] = (1 - pe, pe)
    return out

results = {}
if os.path.exists(PROGRESS):
    results = json.load(open(PROGRESS))
model = load_model()
t0 = time.time()
n = 0
for model_name, J in (("8b", J8), ("70b", J70)):
    for gid in GAME_IDS:
        g = games[gid]
        self0 = g["idx_of"][g["self"]] - 1
        for cp in g["checkpoints"]:
            for cond in CONDS:
                key = f"{model_name}|{cond}|{gid}|{cp['quest_end']}"
                if key in results:
                    continue
                priors = build_priors(J, g, cp, cond)
                post = posterior(model, cp["state_vector"], self0, priors)
                if cond == "graphonly":
                    ref = proj_go[f"{gid}|{cp['quest_end']}"]
                elif cond == "conf_ungated":
                    ref = proj_cu[f"{model_name}|B0|conf_ungated|{gid}|{cp['quest_end']}"]
                else:
                    ref = proj_cond[key]
                ref = {int(k): v for k, v in ref.items()}
                maxdev = max(abs(post[i] - ref[i]) for i in range(1, 7))
                results[key] = maxdev
                n += 1
                json.dump(results, open(PROGRESS, "w"))
                print(f"done {key} maxdev={maxdev:.3e} (total {len(results)}, {time.time()-t0:.0f}s)", flush=True)
allmax = max(results.values())
print(f"calls this run={n} total compared={len(results)}")
print(f"OVERALL max deviation: {allmax:.3e}")
print("MATCH" if allmax < 1e-9 else ("CLOSE" if allmax < 1e-4 else "MISMATCH"), flush=True)
