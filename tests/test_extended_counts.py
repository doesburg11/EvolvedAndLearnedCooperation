"""Checks for two_timescale_extended: refusal and in-play cooperation counts."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import two_timescale_extended as m  # noqa: E402


def _run(**kw):
    events: dict[int, list] = {}

    def on_round(gen, _round, round_events):
        events.setdefault(gen, []).extend(round_events)

    hist = m.run_simulation(num_agents=12, num_generations=4,
                            lifetime_rounds=6, round_callback=on_round, **kw)
    return hist, events


def test_counts_match_played_games_reported_to_viewer():
    hist, events = _run()
    scheduled = 12 * 2 * 6  # each agent meets both ring neighbours each round
    for gen, ev in events.items():
        played = len(ev)
        assert abs(hist["refused_share"][gen] - (scheduled - played) / scheduled) < 1e-12
        coop = sum((a == m.COOPERATE) + (b == m.COOPERATE) for _, _, a, b in ev)
        if played:
            assert abs(hist["play_cooperation"][gen] - coop / (2 * played)) < 1e-12


def test_viewer_callback_does_not_change_the_run():
    # Same seed with and without a viewer callback: identical history.
    with_cb, _ = _run()
    without = m.run_simulation(num_agents=12, num_generations=4, lifetime_rounds=6)
    assert with_cb == without


# Values produced by the code before the counts were added (commit e0639a9),
# so that a change in random draws or game logic shows up here.
GOLDEN = {
    1: ([0.75, 0.4583333333333333, 0.5833333333333334, 0.8333333333333334],
        [1.5, 4.166666666666667, 3.5, 6.333333333333333]),
    6: ([0.7916666666666666, 0.3333333333333333, 0.4583333333333333, 0.5],
        [1.8333333333333333, 9.0, 22.166666666666668, 10.0]),
}


def test_results_unchanged_from_before_the_counts():
    for rounds, (coop, payoff) in GOLDEN.items():
        h = m.run_simulation(num_agents=12, num_generations=4, lifetime_rounds=rounds)
        assert h["mean_cooperation"] == coop
        assert h["mean_payoff"] == payoff
