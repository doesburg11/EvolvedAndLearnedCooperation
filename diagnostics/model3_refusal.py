"""Why are about 45% of games refused in Model 3 (two_timescale_extended.py)?

Diagnostic only: it does not change the model file. It wraps the model's
functions (no extra random draws in the descriptive runs) and runs four arms
over seeds 42 and 0-9, repeated play (80 rounds), 120 generations:

  base                as in the model
  no_refusal_penalty  being refused no longer lowers the refused agent's reputation
  eps0                exploration rate fixed at 0 for every agent (no random moves)
  mut03               mutation_std 0.03 instead of 0.1 (all traits)

Reported per seed: refused share and in-play cooperation (mean of the last 20
generations), and for base the per-generation description of who is refused.

Run from the repository root:
  python diagnostics/model3_refusal.py
Writes output/diagnostics/model3_refusal.json.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

N, ROUNDS = 100, 80
SEEDS = [42] + list(range(10))
ARMS = ["base", "no_refusal_penalty", "eps0", "mut03"]
LAST = 20  # generations averaged at the end


def _run(task):
    seed, arm = task
    import two_timescale_extended as m  # fresh process per task

    orig_rng = np.random.default_rng
    np.random.default_rng = lambda *a, **k: orig_rng(seed)  # replace the hard-coded 42

    if arm == "eps0":
        orig_agent = m.Agent

        def agent_eps0(**kw):
            kw["exploration_rate"] = 0.0
            return orig_agent(**kw)

        m.Agent = agent_eps0

    flag = {"refusal": False}
    orig_update = m._update_reputation

    def update_rep(aid, cooperated):
        if flag["refusal"] and arm == "no_refusal_penalty":
            return
        orig_update(aid, cooperated)

    m._update_reputation = update_rep

    st: dict = {}
    orig_interact = m._interact_pair

    def interact(agents, i, j, b, c, rng):
        if agents is not st.get("agents"):  # new generation
            st.update(agents=agents, calls=0, refused=np.zeros(N, bool),
                      first_round=np.full(N, -1), rep_at_first=np.full(N, np.nan),
                      events=0, events_floor=0,
                      play=np.zeros(N), coop=np.zeros(N),
                      play_pre=np.zeros(N), coop_pre=np.zeros(N),
                      by_round=np.zeros(ROUNDS))
        rnd = st["calls"] // (2 * N)
        st["calls"] += 1
        pre = (not st["refused"][i], not st["refused"][j])
        acc_i = agents[i].will_interact(j)
        acc_j = agents[j].will_interact(i)
        if not (acc_i and acc_j):
            st["by_round"][rnd] += 1
            for ok, target in ((acc_i, j), (acc_j, i)):
                if ok:
                    continue
                rep = m._get_reputation(target)
                st["events"] += 1
                st["events_floor"] += rep <= -0.999
                if not st["refused"][target]:
                    st["refused"][target] = True
                    st["first_round"][target] = rnd
                    st["rep_at_first"][target] = rep
            flag["refusal"] = True
        ai, aj = orig_interact(agents, i, j, b, c, rng)
        flag["refusal"] = False
        if ai is not None:
            for k, a, p in ((i, ai, pre[0]), (j, aj, pre[1])):
                st["play"][k] += 1
                st["coop"][k] += a == m.COOPERATE
                if p:
                    st["play_pre"][k] += 1
                    st["coop_pre"][k] += a == m.COOPERATE
        return ai, aj

    m._interact_pair = interact
    gens = []
    nb = m.make_ring_neighbors(N)

    def on_gen(g, _coop):  # after play, before reproduction and reputation reset
        a = st["agents"]
        r = st["refused"]
        rep = m._reputation.copy()
        thr = np.array([x.rejection_threshold for x in a])
        eps = np.array([x.exploration_rate for x in a])
        pay = np.array([x.payoff for x in a])
        shut = np.array([all(not a[n].will_interact(k) for n in nb[k]) for k in range(N)])

        def ratio(num, den, mask):
            return float(num[mask].sum() / den[mask].sum()) if den[mask].sum() else None

        gens.append(dict(
            gen=g,
            n_agents_refused=int(r.sum()),
            n_shut_out_by_both_neighbours_at_end=int(shut.sum()),
            n_at_reputation_floor_at_end=int((rep <= -0.999).sum()),
            share_refusal_events_on_floor=st["events_floor"] / st["events"] if st["events"] else None,
            median_round_first_refused=float(np.median(st["first_round"][r])) if r.any() else None,
            median_rep_at_first_refusal=float(np.nanmedian(st["rep_at_first"][r])) if r.any() else None,
            coop_refused_before_first_refusal=ratio(st["coop_pre"], st["play_pre"], r),
            coop_never_refused=ratio(st["coop"], st["play"], ~r),
            eps_refused=float(eps[r].mean()) if r.any() else None,
            eps_never_refused=float(eps[~r].mean()) if (~r).any() else None,
            payoff_refused=float(pay[r].mean()) if r.any() else None,
            payoff_never_refused=float(pay[~r].mean()) if (~r).any() else None,
            threshold_quantiles=[float(x) for x in np.quantile(thr, [0, .1, .5, .9, 1])],
            refused_share_by_round=(st["by_round"] / (2 * N)).round(4).tolist(),
        ))

    h = m.run_simulation(lifetime_rounds=ROUNDS, generation_callback=on_gen,
                         mutation_std=0.03 if arm == "mut03" else 0.1)
    out = dict(seed=seed, arm=arm,
               refused_share=h["refused_share"], play_cooperation=h["play_cooperation"],
               mean_payoff=h["mean_payoff"], mean_exploration_rate=h["mean_exploration_rate"],
               mean_rejection_threshold=h["mean_rejection_threshold"])
    if arm == "base":
        out["generations"] = gens
    return out


def _mean_last(x):
    return float(np.nanmean(np.array(x[-LAST:], dtype=float)))


def main():
    tasks = [(s, a) for a in ARMS for s in SEEDS]
    with mp.get_context("fork").Pool(min(len(tasks), os.cpu_count() or 1), maxtasksperchild=1) as pool:
        runs = pool.map(_run, tasks, chunksize=1)  # one task per worker: patches never leak
    summary = {}
    for arm in ARMS:
        rs = [r for r in runs if r["arm"] == arm]
        ref = [_mean_last(r["refused_share"]) for r in rs]
        summary[arm] = dict(
            refused_last20_mean=float(np.mean(ref)), refused_last20_min=min(ref), refused_last20_max=max(ref),
            play_coop_last20_mean=float(np.mean([_mean_last(r["play_cooperation"]) for r in rs])),
            payoff_last20_mean=float(np.mean([_mean_last(r["mean_payoff"]) for r in rs])),
            exploration_last20_mean=float(np.mean([_mean_last(r["mean_exploration_rate"]) for r in rs])),
            threshold_last20_mean=float(np.mean([_mean_last(r["mean_rejection_threshold"]) for r in rs])),
        )
    base = [r for r in runs if r["arm"] == "base"]
    keys = ["n_agents_refused", "n_shut_out_by_both_neighbours_at_end", "n_at_reputation_floor_at_end",
            "share_refusal_events_on_floor", "median_round_first_refused", "median_rep_at_first_refusal",
            "coop_refused_before_first_refusal", "coop_never_refused", "eps_refused", "eps_never_refused",
            "payoff_refused", "payoff_never_refused"]
    summary["base_who_is_refused_last20"] = {
        k: float(np.mean([np.mean([g[k] for g in r["generations"][-LAST:] if g[k] is not None]) for r in base]))
        for k in keys}
    summary["base_gen0_refused_share_mean"] = float(np.mean([r["refused_share"][0] for r in base]))
    by_round = np.mean([np.mean([g["refused_share_by_round"] for g in r["generations"][-LAST:]], axis=0)
                        for r in base], axis=0)
    summary["base_refused_share_by_round_last20"] = by_round.round(3).tolist()
    os.makedirs(os.path.join(ROOT, "output", "diagnostics"), exist_ok=True)
    path = os.path.join(ROOT, "output", "diagnostics", "model3_refusal.json")
    with open(path, "w") as f:
        json.dump(dict(summary=summary, runs=runs), f, allow_nan=False, default=lambda x: None)
    print(json.dumps({k: v for k, v in summary.items() if k != "base_refused_share_by_round_last20"}, indent=1))
    print("refused share by round (base, last 20 gens):", by_round[::8].round(3).tolist())
    print("wrote", path)


if __name__ == "__main__":
    main()
