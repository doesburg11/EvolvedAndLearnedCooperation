"""Model 1 must report encounter actions in the viewer's coding (COOPERATE = 0)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import live_viewer  # noqa: E402
import two_timescale_reciprocity as m1  # noqa: E402


def test_events_use_viewer_action_codes():
    params = m1.Params(population_size=12, generations=2, lifetime_rounds=5)
    per_gen = {}

    def cb(g, r, events):
        c, t = per_gen.get(g, (0, 0))
        for _, _, a, b in events:
            assert a in (live_viewer.COOPERATE, m1.DEFECT)
            assert b in (live_viewer.COOPERATE, m1.DEFECT)
            c += (a == live_viewer.COOPERATE) + (b == live_viewer.COOPERATE)
            t += 2
        per_gen[g] = (c, t)

    h = m1.run_simulation(params, round_callback=cb)
    # The model's own in-play cooperation share must match the events read
    # with the viewer's coding.
    for g, (c, t) in per_gen.items():
        assert h["mean_cooperation"][g] == c / t
