# Results

Detailed results for this repository. Method and summaries: [README.md](README.md).

## 2026-12-20: Why are about 45% of games refused in Model 3?

**Question.** In repeated play, Model 3 (`two_timescale_extended.py`, reputation + refusal + forgiveness) refuses
44.9% of scheduled neighbour games in the final generation (seed 42), although the evolved rejection threshold is
lenient (mean −0.69). Why?

**Method.** Diagnostic only; the model file is unchanged. `diagnostics/model3_refusal.py` wraps the model's functions
(the descriptive base runs make no extra random draws: seed 42 reproduces 0.449 refused and 0.817 cooperation in play)
and runs four arms over 11 seeds (42 and 0–9), 100 agents on a ring, 80 rounds, 120 generations:

| Arm | Change |
|---|---|
| base | none |
| no_refusal_penalty | being refused no longer lowers the refused agent's reputation |
| eps0 | exploration rate fixed at 0 for every agent (no random moves) |
| mut03 | mutation_std 0.03 instead of 0.1 (all traits) |

Each intervention changes one thing (eps0 removes exploration together with its mutation). Not pre-registered:
a diagnosis, not a test of a claim. Commit: the one that adds this section; raw output
`output/diagnostics/model3_refusal.json`.

**Results** (mean of the last 20 generations, then over 11 seeds):

| Arm | Refused share (range over seeds) | Cooperation in games played | Payoff per lifetime |
|---|---|---|---|
| base | 0.41 (0.38–0.46) | 0.82 | 313 |
| no_refusal_penalty | 0.41 (0.33–0.45) | 0.81 | 309 |
| eps0 | **0.04** (0.01–0.08) | **0.99** | **608** |
| mut03 | 0.15 (0.10–0.22) | 0.88 | 483 |

Who is refused (base, last 20 generations, means over seeds): about 39 of 100 agents are refused at least once per
lifetime; 32 are refused by both neighbours at the end of the lifetime, so they no longer play at all. Agents are first
refused around round 20 of 80, at a median reputation of −0.53. Before their first refusal they cooperate in 62% of
their acts (never-refused agents: 89% over the lifetime); their exploration rate is 0.12 against 0.03; they earn 124
against 435. The refused share rises through the lifetime: 3% in round 0, 35% by round 24, 57% by round 72.
96% of directed refusal events target an agent already at the reputation floor (−1).

**Reading.**

- The refusals are associated mainly with **exploration that mutation keeps reintroducing**. With exploration fixed at
  0, refusal falls from 0.41 to 0.04 and payoff nearly doubles; with smaller mutation steps it falls to 0.15. One
  plausible pathway: exploring agents defect at random, each defection lowers reputation by 0.1, and a streak of
  defections can take it below a neighbour's threshold (agents are first refused around round 20 of 80; the delay
  from exploration to refusal was not measured directly). Refused agents earn about a quarter of the payoff, yet
  mutation (std 0.1, clipped at 0) gives many offspring a positive exploration rate again every generation.
- **There is no way back.** Reputation rises only through cooperation in games played; being refused can only lower
  it. An agent refused by both ring neighbours therefore cannot raise its reputation again within that lifetime. The
  extra −0.1 per refusal drives refused agents to −1, but removing it leaves the mean refused share almost unchanged
  (0.406 against 0.407; seed ranges 0.38–0.46 and 0.33–0.45). One reading is that a reputation frozen below the
  threshold excludes just as well; the intervention also changes earlier trajectories and selection, so it does not
  isolate this.
- **A lenient mean threshold does not mean little refusal.** Reputation is a clipped accumulator (±0.1 per game,
  bounded at −1 and 1) over up to 320 scheduled games per lifetime, so a streak of defections can cross even a low
  threshold although the agent cooperates in most of its acts (refused agents: 62% before their first refusal).
  Thresholds are also spread widely (median −0.66; 10% of agents above −0.23). Which thresholds do the refusing was
  not recorded.
- **Generation 0** (98% refused, mean over seeds) has a separate cause: initial thresholds are drawn from −0.5 to 0.5,
  so about half the agents refuse a partner at the starting reputation 0, and each refusal lowers the partner's
  reputation further.

**Limits.** 11 seeds, one parameter setting. The explanation is consistent with the interventions, but the pathway
(defection → threshold → exclusion for the rest of the lifetime) was described, not isolated step by step. Model 3 is a demonstration model, not graded at a cooperation level.
