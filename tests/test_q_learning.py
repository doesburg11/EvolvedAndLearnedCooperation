"""Checks for two_timescale_q_learning: payoff accounting and the cooperation metric."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import two_timescale_q_learning as m  # noqa: E402



def _forced(prefers_coop: bool, partner: int) -> m.Agent:
    a = m.Agent(exploration_rate=0.0, learning_rate=0.1, discount_factor=0.9,
                initial_q_bias=0.0)
    a.set_q(partner, m.COOPERATE, 10.0 if prefers_coop else -10.0)
    a.set_q(partner, m.DEFECT, 0.0)
    return a


def test_payoffs_are_donation_game_counted_once():
    params = m.Params(benefit=3.0, cost=1.0)
    rng = np.random.default_rng(0)
    cases = {
        (True, True): (2.0, 2.0),
        (True, False): (-1.0, 3.0),
        (False, True): (3.0, -1.0),
        (False, False): (0.0, 0.0),
    }
    for (ci, cj), (pi, pj) in cases.items():
        agents = [_forced(ci, 1), _forced(cj, 0)]
        act_i, act_j = m._interact_pair(agents, 0, 1, params, rng)
        assert (act_i == m.COOPERATE) == ci and (act_j == m.COOPERATE) == cj
        assert agents[0].payoff == pi
        assert agents[1].payoff == pj


def test_total_payoff_matches_cooperative_acts():
    # Over a whole run, total payoff must equal (b - c) x number of cooperative acts.
    params = m.Params(num_agents=10, num_generations=1, lifetime_rounds=3)
    acts = []
    hist = m.run_simulation(
        params, round_callback=lambda g, r, ev: acts.extend(ev)
    )
    n_coop = sum((a == m.COOPERATE) + (b == m.COOPERATE) for _, _, a, b in acts)
    total = hist["mean_payoff"][0] * params.num_agents
    assert abs(total - (params.benefit - params.cost) * n_coop) < 1e-9


def test_cooperation_metric_is_share_of_cooperate(monkeypatch):
    # If every agent always cooperates, the metric must be 1 (it was 0 when the
    # action codes were averaged, since COOPERATE is coded 0).
    monkeypatch.setattr(m.Agent, "select_action", lambda self, j, rng: m.COOPERATE)
    params = m.Params(num_agents=10, num_generations=1, lifetime_rounds=2)
    assert m.run_simulation(params)["mean_cooperation"][0] == 1.0
    monkeypatch.setattr(m.Agent, "select_action", lambda self, j, rng: m.DEFECT)
    assert m.run_simulation(params)["mean_cooperation"][0] == 0.0


def test_play_cooperation_counts_lifetime_acts(monkeypatch):
    monkeypatch.setattr(m.Agent, "select_action", lambda self, j, rng: m.COOPERATE)
    params = m.Params(num_agents=10, num_generations=1, lifetime_rounds=2)
    h = m.run_simulation(params)
    assert h["play_cooperation"][0] == 1.0
    # 4 acts per agent per round, each worth b - c = 2 in total payoff
    assert h["mean_payoff"][0] == 2.0 * 4 * params.lifetime_rounds


def test_play_cooperation_matches_events_each_generation():
    # Mixed actions over several generations: the metric must equal the share of
    # COOPERATE acts in that generation's callback events (and reset each generation).
    params = m.Params(num_agents=12, num_generations=3, lifetime_rounds=4)
    per_gen = {}

    def cb(g, r, events):
        c, t = per_gen.get(g, (0, 0))
        for _, _, a, b in events:
            c += (a == m.COOPERATE) + (b == m.COOPERATE)
            t += 2
        per_gen[g] = (c, t)

    h = m.run_simulation(params, round_callback=cb)
    for g in range(params.num_generations):
        c, t = per_gen[g]
        assert 0 < c < t  # genuinely mixed
        assert h["play_cooperation"][g] == c / t
