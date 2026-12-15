#!/usr/bin/env python3
"""Revision-round secondary analyses — implements SECONDARY_ANALYSIS.md.

Reuses the confirmatory judgment files only (no new model calls). Parsing,
gates and failure handling come from analysis.py (PREREGISTRATION.md). New pieces:
- conf_ungated condition (confidence-arm run 1, all directions applied)
- beta grid B0 (code schedule) / B1 (half shift) / B2 (flat beta=0.05)
- ONE shared bootstrap index matrix (seed 20261208) for every interval
- same-prompt retest disagreement + cross-prompt change verification

Subcommands (from the repository root; inputs in data/, outputs in results/):
  python3 secondary_analysis.py tasks   -> graph task files for the new propagations
  python3 secondary_analysis.py score   -> results/secondary_summary.json
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

PLAYERS = A.PLAYERS
MODELS = ("8b", "70b")
CONDS = ("ungated", "agree", "conf", "conf_ungated")
BETAS = ("B0", "B1", "B2")
N_BOOT = 2000
BOOT_SEED = 20261208


def prior_for(direction, round_num, beta):
    """Returns (p_good, p_evil). B0 = analysis.direction_to_prior (code)."""
    if beta == "B0":
        return A.direction_to_prior(direction, round_num)
    if direction == "same":
        return (0.5, 0.5)
    if beta == "B1":  # shift halved: beta 0.05 (r<3) / 0.125 (r>=3)
        pe = 0.55 if round_num < 3 else 0.625
    elif beta == "B2":  # flat beta = 0.05
        pe = 0.55
    else:
        raise ValueError(beta)
    return (1 - pe, pe) if direction == "increase" else (pe, 1 - pe)


def build_cond_dirs(model, games, parsed):
    """{(cond, game_id, quest_end): {player: direction}} for the 4 prior
    conditions, plus diagnostics. Mirrors analysis.build_conditions and adds
    conf_ungated (conf-arm run 1 directions, no confidence cut)."""
    cond_dirs = {}
    diag = {"confung_applied": 0, "confung_total": 0}
    for g in games:
        for cp in g["checkpoints"]:
            q, rnd = cp["quest_end"], cp["round"]
            runs_by_player = {p: [] for p in PLAYERS}
            for run in range(5):
                rec = parsed.get((g["game_id"], q, "dir", run))
                if rec is not None:
                    for p in PLAYERS:
                        runs_by_player[p].append(rec["directions"][p])
            r1 = parsed.get((g["game_id"], q, "dir", 0))
            conf_r1 = parsed.get((g["game_id"], q, "conf", 0))
            ungated, agreed, confed, confung = {}, {}, {}, {}
            for p in PLAYERS:
                ungated[p] = r1["directions"][p] if r1 else "same"
                d_used, _ = A.modal_direction(runs_by_player[p])
                agreed[p] = d_used
                if conf_r1 is not None and conf_r1["confidences"][p] >= A.CONF_CUT:
                    confed[p] = conf_r1["directions"][p]
                else:
                    confed[p] = "same"
                confung[p] = conf_r1["directions"][p] if conf_r1 else "same"
                diag["confung_total"] += 1
                diag["confung_applied"] += int(confung[p] != "same")
            for cond, dmap in (("ungated", ungated), ("agree", agreed),
                               ("conf", confed), ("conf_ungated", confung)):
                cond_dirs[(cond, g["game_id"], q)] = dmap
    return cond_dirs, diag


def make_tasks(games, cond_dirs_by_model):
    """Graph tasks for new propagations: conf_ungated at B0; all 4 prior
    conditions at B1 and B2. Keys: model|beta|cond|game|q."""
    tasks = {b: [] for b in BETAS}
    for model in MODELS:
        cond_dirs = cond_dirs_by_model[model]
        for g in games:
            name_by_idx = {v: k for k, v in g["idx_of"].items()}
            for cp in g["checkpoints"]:
                q, rnd = cp["quest_end"], cp["round"]
                for beta in BETAS:
                    for cond in CONDS:
                        if beta == "B0" and cond != "conf_ungated":
                            continue  # B0 posteriors already exist (Stage 1)
                        dmap = cond_dirs[(cond, g["game_id"], q)]
                        priors = {}
                        for idx in range(1, 7):
                            pname = name_by_idx[idx]
                            priors[str(idx)] = list(prior_for(dmap[pname], rnd, beta))
                        tasks[beta].append({
                            "key": f"{model}|{beta}|{cond}|{g['game_id']}|{q}",
                            "state_vector": cp["state_vector"],
                            "self_index0": g["idx_of"][g["self"]] - 1,
                            "priors": priors})
    return tasks


def retest_stats(model, games, parsed):
    """Item 2b: cross-prompt change (run 1) + same-prompt retest disagreement."""
    cross_changed = 0
    total = 0
    pair_dis = []       # per player-checkpoint mean pairwise disagreement
    r1r2_dis = 0
    for g in games:
        for cp in g["checkpoints"]:
            q = cp["quest_end"]
            for p in PLAYERS:
                dirs = []
                for run in range(5):
                    rec = parsed.get((g["game_id"], q, "dir", run))
                    dirs.append(rec["directions"][p] if rec else "same")
                conf_r1 = parsed.get((g["game_id"], q, "conf", 0))
                total += 1
                if conf_r1 is not None and conf_r1["directions"][p] != dirs[0]:
                    cross_changed += 1
                pairs = [(dirs[i], dirs[j]) for i in range(5) for j in range(i + 1, 5)]
                pair_dis.append(np.mean([a != b for a, b in pairs]))
                r1r2_dis += int(dirs[0] != dirs[1])
    return {"n_player_checkpoints": total,
            "cross_prompt_change_run1": cross_changed / total,
            "cross_prompt_changed_n": cross_changed,
            "retest_pairwise_mean": float(np.mean(pair_dis)),
            "retest_run1_vs_run2": r1r2_dis / total}


def shared_idx(n_games=20):
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, n_games, size=(N_BOOT, n_games))


def boot_mean_ci(values_by_game, games_order, idx):
    """values_by_game: {game_id: float}; returns (mean, lo, hi) using idx."""
    v = np.array([values_by_game[g] for g in games_order])
    boots = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    games = json.load(open(os.path.join(DATA, "games_parsed.json")))
    games_order = [g["game_id"] for g in games]
    cmd = sys.argv[1]
    parsed_by_model, cond_dirs_by_model = {}, {}
    for model in MODELS:
        parsed, diag, missing = A.parse_all(model, games)
        parsed_by_model[model] = parsed
        cd, cdiag = build_cond_dirs(model, games, parsed)
        cond_dirs_by_model[model] = cd
        print(model, "parse diag:", diag, "confung diag:", cdiag)
    if cmd == "tasks":
        tasks = make_tasks(games, cond_dirs_by_model)
        for beta in BETAS:
            path = os.path.join(RESULTS, f"graph_tasks_secondary_{beta}.json")
            json.dump(tasks[beta], open(path, "w"))
            print(beta, "tasks:", len(tasks[beta]), "->", path)
        return
    if cmd == "score":
        idx = shared_idx()
        # posteriors: graph-only + B0 (Stage 1) + secondary files
        graph_only = json.load(open(os.path.join(DATA, "graph_only_posteriors.json")))
        post = {}  # (model, beta, cond) -> {f"{game}|{q}": posterior}
        b0 = json.load(open(os.path.join(DATA, "cond_posteriors.json")))
        for model in MODELS:
            for cond in ("ungated", "agree", "conf"):
                post[(model, "B0", cond)] = {k.split("|", 2)[2]: v for k, v in b0.items()
                                             if k.startswith(f"{model}|{cond}|")}
        for beta in BETAS:
            sec = json.load(open(os.path.join(DATA, f"cond_posteriors_secondary_{beta}.json")))
            for k, v in sec.items():
                m, b, cond, rest = k.split("|", 3)
                post.setdefault((m, b, cond), {})[rest] = v
        # score everything with analysis.score by building per-(beta) cond dicts
        out = {"retest": {}, "models": {}}
        for model in MODELS:
            out["retest"][model] = retest_stats(model, games, parsed_by_model[model])
        # per-game primary Brier arrays per (model, beta, cond incl graphonly)
        primary = {}   # (model, beta, cond) -> {game_id: brier}
        allcp = {}     # (model, beta, cond) -> (mean brier, mean acc)
        for beta in BETAS:
            for model in MODELS:
                for cond in ("graphonly",) + CONDS:
                    per_game_primary, per_cp = {}, []
                    for g in games:
                        self_idx = g["idx_of"][g["self"]]
                        nonself = [i for i in range(1, 7) if i != self_idx]
                        primary_q = g["n_quests"] - 1
                        for cp in g["checkpoints"]:
                            q = cp["quest_end"]
                            if cond == "graphonly":
                                p = graph_only[f"{g['game_id']}|{q}"]
                            else:
                                p = post[(model, beta, cond)][f"{g['game_id']}|{q}"]
                            b, a = A.brier_acc(p, g, nonself)
                            per_cp.append((b, a))
                            if q == primary_q:
                                per_game_primary[g["game_id"]] = b
                    primary[(model, beta, cond)] = per_game_primary
                    allcp[(model, beta, cond)] = (float(np.mean([b for b, _ in per_cp])),
                                                  float(np.mean([a for _, a in per_cp])))
        def ci(vals):
            m, lo, hi = boot_mean_ci(vals, games_order, idx)
            return {"mean": m, "ci95": [lo, hi]}
        def diff_ci(a_vals, b_vals):
            d = {g: a_vals[g] - b_vals[g] for g in games_order}
            return ci(d)
        for model in MODELS:
            mo = {}
            for beta in BETAS:
                bo = {"brier": {}, "contrasts": {}}
                for cond in ("graphonly",) + CONDS:
                    bo["brier"][cond] = ci(primary[(model, beta, cond)])
                    bo.setdefault("all_cp", {})[cond] = {"brier": allcp[(model, beta, cond)][0],
                                                         "accuracy": allcp[(model, beta, cond)][1]}
                P = lambda c: primary[(model, beta, c)]  # noqa: E731
                bo["contrasts"]["ungated_minus_graphonly"] = diff_ci(P("ungated"), P("graphonly"))
                bo["contrasts"]["agree_minus_ungated"] = diff_ci(P("agree"), P("ungated"))
                bo["contrasts"]["conf_minus_ungated"] = diff_ci(P("conf"), P("ungated"))
                bo["contrasts"]["confung_minus_ungated"] = diff_ci(P("conf_ungated"), P("ungated"))
                bo["contrasts"]["confung_minus_conf"] = diff_ci(P("conf_ungated"), P("conf"))
                bo["contrasts"]["agree_minus_graphonly"] = diff_ci(P("agree"), P("graphonly"))
                bo["contrasts"]["conf_minus_graphonly"] = diff_ci(P("conf"), P("graphonly"))
                mo[beta] = bo
            out["models"][model] = mo
        # size interactions at B0 (gain = ungated - gated; interaction = gain70 - gain8)
        inter = {}
        for gated in ("agree", "conf"):
            g8 = np.array([primary[("8b", "B0", "ungated")][g] - primary[("8b", "B0", gated)][g]
                           for g in games_order])
            g70 = np.array([primary[("70b", "B0", "ungated")][g] - primary[("70b", "B0", gated)][g]
                            for g in games_order])
            boots = g70[idx].mean(axis=1) - g8[idx].mean(axis=1)
            inter[gated] = {"gain_8b": float(g8.mean()), "gain_70b": float(g70.mean()),
                            "interaction": float(g70.mean() - g8.mean()),
                            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        out["size_interaction_B0"] = inter
        json.dump(out, open(os.path.join(RESULTS, "secondary_summary.json"), "w"), indent=1)
        print(json.dumps(out, indent=1))
        return
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
