#!/usr/bin/env python3
"""Stage-1 parsing, condition construction, and confirmatory analysis.

Implements PREREGISTRATION.md exactly:
- parsing: GRAIL's transform (replace ' with ", json.loads); missing player
  or non-matching direction value -> "same" (the code's default); unparseable
  response -> all-"same", logged. Confidence: integer in [0,100] else 0.
- conditions -> priors via the code's direction->prior schedule; posterior
  Brier/accuracy; paired gains; game-clustered bootstrap (2,000 resamples,
  seed 20261208); size interaction.

Usage (from the repository root; inputs in data/, outputs in results/):
  python3 analysis.py parse   -> parsed judgments + condition tasks
  python3 analysis.py score   -> results/results_summary.json, from the
                                 posteriors in data/cond_posteriors.json
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
PLAYERS = [f"player-{i}" for i in range(1, 7)]
DIRS = ("increase", "decrease", "same")
CONF_CUT = 80
BOOT_SEED = 20261208
N_BOOT = 2000


def parse_response(text, arm):
    """Returns (directions {player: dir}, confidences {player: int} or None,
    status) where status in {"ok", "parse_failure"}."""
    try:
        obj = json.loads(text.replace("'", '"'))
        if not isinstance(obj, dict):
            raise ValueError("not a dict")
    except Exception:
        return ({p: "same" for p in PLAYERS}, {p: 0 for p in PLAYERS} if arm == "conf" else None,
                "parse_failure")
    lowered = {str(k).lower(): v for k, v in obj.items()}
    directions, confidences = {}, {}
    for p in PLAYERS:
        v = lowered.get(p)
        if arm == "dir":
            directions[p] = v if v in DIRS else "same"
        else:
            d, c = "same", 0
            if isinstance(v, dict):
                dv = v.get("direction")
                if dv in DIRS:
                    d = dv
                cv = v.get("confidence")
                if isinstance(cv, (int, float)) and not isinstance(cv, bool) and 0 <= cv <= 100:
                    c = int(cv)
            directions[p] = d
            confidences[p] = c
    return directions, (confidences if arm == "conf" else None), "ok"


def direction_to_prior(direction, round_num):
    """ACLAgent.get_llm_vibes_agreement mapping -> (p_good, p_evil)."""
    if direction == "increase":
        return (0.25, 0.75) if round_num >= 3 else (0.4, 0.6)
    if direction == "decrease":
        return (0.75, 0.25) if round_num >= 3 else (0.6, 0.4)
    return (0.5, 0.5)


def load_judgments(model):
    path = os.path.join(DATA, f"judgments_{model}.jsonl")
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r["job_id"]] = r
    return recs


def parse_all(model, games):
    recs = load_judgments(model)
    parsed = {}  # (game_id, quest_end, arm, run) -> {player: dir}, conf map
    diagnostics = Counter()
    for (job_id, r) in recs.items():
        directions, confidences, status = parse_response(r["raw_response"], r["arm"])
        diagnostics[f"{r['arm']}_{status}"] += 1
        parsed[(r["game_id"], r["quest_end"], r["arm"], r["run"])] = {
            "directions": directions, "confidences": confidences, "status": status}
    # expected jobs
    expected = set()
    for g in games:
        for cp in g["checkpoints"]:
            for arm in ("dir", "conf"):
                for run in range(5):
                    expected.add((g["game_id"], cp["quest_end"], arm, run))
    missing = expected - set(parsed)
    for m in missing:
        diagnostics["missing_run"] += 1
    return parsed, dict(diagnostics), missing


def modal_direction(dir_runs):
    """dir_runs: list of directions (completed runs only) for one player.
    Returns (used_direction, kept_bool) under the agreement gate."""
    if len(dir_runs) < 4:
        return "same", False
    counts = Counter(dir_runs)
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "same", False  # tie for largest count -> no unique mode
    mode, cnt = top[0]
    if cnt >= 4 and mode != "same":
        return mode, True
    if cnt >= 4 and mode == "same":
        return "same", False
    return "same", False


def build_conditions(model, games, parsed):
    """Returns tasks for graph prediction (conditions ungated/agree/conf),
    plus per-checkpoint diagnostics (keep rates, arm agreement)."""
    tasks = []
    diag = {"agree_kept": 0, "agree_total": 0, "conf_kept": 0, "conf_total": 0,
            "arm_agree_run1": 0, "arm_total": 0, "arm_agree_modal": 0}
    cond_dirs = {}  # (cond, game_id, quest_end) -> {player: direction used}
    for g in games:
        name_by_idx = {v: k for k, v in g["idx_of"].items()}
        for cp in g["checkpoints"]:
            q, rnd = cp["quest_end"], cp["round"]
            key = (g["game_id"], q)
            dir_runs = []       # per player: list over runs
            runs_by_player = {p: [] for p in PLAYERS}
            conf_run1 = None
            for run in range(5):
                rec = parsed.get((g["game_id"], q, "dir", run))
                if rec is not None:
                    for p in PLAYERS:
                        runs_by_player[p].append(rec["directions"][p])
                crec = parsed.get((g["game_id"], q, "conf", run))
                if run == 0:
                    conf_run1 = crec
            ungated, agreed, confed = {}, {}, {}
            for p in PLAYERS:
                # ungated: run 1 of dir arm
                r1 = parsed.get((g["game_id"], q, "dir", 0))
                ungated[p] = r1["directions"][p] if r1 else "same"
                # agreement gate
                d_used, kept = modal_direction(runs_by_player[p])
                agreed[p] = d_used
                diag["agree_total"] += 1
                diag["agree_kept"] += int(kept)
                # confidence gate: conf arm run 1
                diag["conf_total"] += 1
                if conf_run1 is not None and conf_run1["confidences"][p] >= CONF_CUT:
                    confed[p] = conf_run1["directions"][p]
                    diag["conf_kept"] += int(confed[p] != "same")
                else:
                    confed[p] = "same"
                # arm agreement diagnostics
                diag["arm_total"] += 1
                if conf_run1 is not None and r1 is not None:
                    diag["arm_agree_run1"] += int(conf_run1["directions"][p] == r1["directions"][p])
                # modal of conf arm vs modal of dir arm (ungated modal: most common, ties->same)
                conf_runs = [parsed[(g["game_id"], q, "conf", run)]["directions"][p]
                             for run in range(5) if (g["game_id"], q, "conf", run) in parsed]
                dm, _ = modal_direction(runs_by_player[p]) if False else (None, None)
                def plain_mode(vals):
                    if not vals:
                        return "same"
                    c = Counter(vals)
                    top = c.most_common()
                    if len(top) > 1 and top[0][1] == top[1][1]:
                        return "same"
                    return top[0][0]
                diag["arm_agree_modal"] += int(plain_mode(conf_runs) == plain_mode(runs_by_player[p]))
            for cond, dmap in (("ungated", ungated), ("agree", agreed), ("conf", confed)):
                cond_dirs[(cond, g["game_id"], q)] = dmap
                priors = {}
                for idx in range(1, 7):
                    pname = name_by_idx[idx]
                    priors[str(idx)] = list(direction_to_prior(dmap[pname], rnd))
                tasks.append({"key": f"{model}|{cond}|{g['game_id']}|{q}",
                              "state_vector": cp["state_vector"],
                              "self_index0": g["idx_of"][g["self"]] - 1,
                              "priors": priors})
    return tasks, diag, cond_dirs


def brier_acc(post, g, players_idx):
    """post: {str(idx): p_evil}; returns (mean brier, mean acc) over players_idx."""
    bs, ac = [], []
    name_by_idx = {v: k for k, v in g["idx_of"].items()}
    for idx in players_idx:
        y = 1.0 if g["faction"][name_by_idx[idx]] == "evil" else 0.0
        p = post[str(idx)]
        bs.append((p - y) ** 2)
        ac.append(int((p > 0.5) == (y == 1.0)))
    return float(np.mean(bs)), float(np.mean(ac))


def score(games, graph_only, cond_post):
    """cond_post: {f"{model}|{cond}|{game}|{q}": posterior}. graph_only:
    {f"{game}|{q}": posterior}. Returns per-model per-condition per-game
    primary-checkpoint and all-checkpoint Brier/accuracy."""
    models = sorted({k.split("|")[0] for k in cond_post})
    out = {}
    for model in models:
        out[model] = {}
        for cond in ("graphonly", "ungated", "agree", "conf"):
            per_game_primary = {}
            per_cp = []  # (game_id, brier, acc) all checkpoints, non-self
            per_cp_all6 = []
            for g in games:
                self_idx = g["idx_of"][g["self"]]
                nonself = [i for i in range(1, 7) if i != self_idx]
                primary_q = g["n_quests"] - 1
                for cp in g["checkpoints"]:
                    q = cp["quest_end"]
                    if cond == "graphonly":
                        post = graph_only[f"{g['game_id']}|{q}"]
                    else:
                        post = cond_post[f"{model}|{cond}|{g['game_id']}|{q}"]
                    b, a = brier_acc(post, g, nonself)
                    per_cp.append((g["game_id"], b, a))
                    b6, _ = brier_acc(post, g, list(range(1, 7)))
                    per_cp_all6.append((g["game_id"], b6))
                    if q == primary_q:
                        per_game_primary[g["game_id"]] = b
            out[model][cond] = {"primary_by_game": per_game_primary,
                                "all_cp": per_cp, "all_cp_brier_all6": per_cp_all6}
    return out


def boot_ci(game_values, stat_fn, rng):
    """game_values: {game_id: value}; stat over resampled game sets."""
    gids = list(game_values)
    vals = []
    for _ in range(N_BOOT):
        sample = [gids[i] for i in rng.integers(0, len(gids), len(gids))]
        vals.append(stat_fn([game_values[g] for g in sample]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    games = json.load(open(os.path.join(DATA, "games_parsed.json")))
    cmd = sys.argv[1]
    if cmd == "parse":
        all_tasks, report = [], {}
        for model in ("8b", "70b"):
            parsed, diag, missing = parse_all(model, games)
            json.dump({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in parsed.items()},
                      open(os.path.join(RESULTS, f"parsed_judgments_{model}.json"), "w"))
            tasks, cdiag, _ = build_conditions(model, games, parsed)
            all_tasks.extend(tasks)
            report[model] = {"parse_diagnostics": diag, "condition_diagnostics": cdiag,
                             "n_missing": len(missing)}
            print(model, json.dumps(report[model], indent=1))
        json.dump(all_tasks, open(os.path.join(RESULTS, "graph_tasks_conditions.json"), "w"))
        print("condition tasks:", len(all_tasks))
    elif cmd == "score":
        graph_only = json.load(open(os.path.join(DATA, "graph_only_posteriors.json")))
        cond_post = json.load(open(os.path.join(DATA, "cond_posteriors.json")))
        res = score(games, graph_only, cond_post)
        rng = np.random.default_rng(BOOT_SEED)
        summary = {}
        for model, bycond in res.items():
            summary[model] = {}
            for cond, d in bycond.items():
                pb = d["primary_by_game"]
                allb = [b for _, b, _ in d["all_cp"]]
                alla = [a for _, _, a in d["all_cp"]]
                lo, hi = boot_ci(pb, lambda xs: float(np.mean(xs)), rng)
                summary[model][cond] = {
                    "primary_brier": float(np.mean(list(pb.values()))),
                    "primary_brier_ci95": [lo, hi],
                    "all_cp_brier": float(np.mean(allb)),
                    "all_cp_accuracy": float(np.mean(alla)),
                    "all_cp_brier_all6": float(np.mean([b for _, b in d["all_cp_brier_all6"]])),
                }
            # paired gains at primary checkpoint
            gains = {}
            for gated in ("agree", "conf"):
                for ref in ("ungated", "graphonly"):
                    diff = {gid: bycond[gated]["primary_by_game"][gid] - bycond[ref]["primary_by_game"][gid]
                            for gid in bycond[gated]["primary_by_game"]}
                    lo, hi = boot_ci(diff, lambda xs: float(np.mean(xs)), rng)
                    gains[f"{gated}_minus_{ref}"] = {"mean": float(np.mean(list(diff.values()))),
                                                     "ci95": [lo, hi]}
            summary[model]["paired_gains_primary"] = gains
        # size interaction: gain = ungated - gated; interaction = gain70 - gain8
        inter = {}
        for gated in ("agree", "conf"):
            g8 = {gid: res["8b"]["ungated"]["primary_by_game"][gid] - res["8b"][gated]["primary_by_game"][gid]
                  for gid in res["8b"]["ungated"]["primary_by_game"]}
            g70 = {gid: res["70b"]["ungated"]["primary_by_game"][gid] - res["70b"][gated]["primary_by_game"][gid]
                   for gid in res["70b"]["ungated"]["primary_by_game"]}
            gids = list(g8)
            boots = []
            for _ in range(N_BOOT):
                sample = [gids[i] for i in rng.integers(0, len(gids), len(gids))]
                boots.append(np.mean([g70[g] for g in sample]) - np.mean([g8[g] for g in sample]))
            inter[gated] = {"gain_8b": float(np.mean(list(g8.values()))),
                            "gain_70b": float(np.mean(list(g70.values()))),
                            "interaction_70b_minus_8b": float(np.mean(list(g70.values())) - np.mean(list(g8.values()))),
                            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        summary["size_interaction"] = inter
        json.dump(summary, open(os.path.join(RESULTS, "results_summary.json"), "w"), indent=1)
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
