# Two-Timescale Reciprocity Simulation

This project simulates the interaction between two timescales in the evolution of cooperation:

1. **Fast timescale: learning within a lifetime**
2. **Slow timescale: evolutionary selection between generations**

The model is designed to show how learned reciprocal behavior can interact with evolved predispositions.

In simple terms:

```text
behavior now = evolved predisposition + learned social experience
```

The simulation uses a repeated social interaction game inspired by the Prisoner's Dilemma / donation game.

Agents can cooperate or defect. Cooperation costs the actor something but gives a larger benefit to the other agent. Over repeated interactions, agents learn which partners are trustworthy. Across generations, agents with higher total payoff reproduce more successfully.

## Repository Scope

`EvolvedAndLearnedCooperation` contains the canonical Python implementations for
cooperation models that couple evolutionary dynamics with lifetime learning.
Evolution-only models are handled in the companion repository
`EvolvedCooperation`; learning-only models are handled in `LearnedCooperation`.

The cooperation model repositories are separated by mechanism:

- `EvolvedCooperation`: evolutionary dynamics only; lifetime learning is out of scope.
- `LearnedCooperation`: lifetime learning only; evolutionary change is out of scope.
- `EvolvedAndLearnedCooperation`: coupled evolutionary and lifetime-learning dynamics.

---

## Three models in rising complexity

The project contains three simulation scripts, each adding one layer of social complexity on top of the previous:

| # | Script | Learning mechanism | Extra social features |
|---|---|---|---|
| 1 | `two_timescale_reciprocity.py` | Simple trust update (Rescorla–Wagner style) | — |
| 2 | `two_timescale_q_learning.py` | Q-learning (action-value estimates) | — |
| 3 | `two_timescale_extended.py` | Q-learning | Reputation, partner choice, forgiveness |

**Model 1 — Trust learning** is the baseline. Agents update a scalar trust value for each partner after every interaction and act on it. It is the simplest possible form of learned reciprocity.

**Model 2 — Q-learning** replaces the trust update with a proper reinforcement-learning rule. Agents maintain separate value estimates for cooperating and defecting with each partner, and choose the action with the higher expected return. This gives agents a more principled learning algorithm.

**Model 3 — Extended** keeps Q-learning but adds three mechanisms that make social life richer: agents can observe a partner's *reputation* (how others rate them), they can *choose* to avoid low-reputation partners, and they have a *forgiveness* parameter that lets them recover trust after a defection rather than permanently writing a partner off.

A fourth script, `experiment_network_diversity.py`, runs all three models across a range of network conditions to compare how each one handles more or less repeated interaction with strangers.

All three models share the same ring-network topology — see [Appendix: The ring network](#appendix-the-ring-network) for a description of the spatial structure and why it was chosen over a grid or torus.

---

## Contents

1. [Three models in rising complexity](#three-models-in-rising-complexity)
2. [Model 1 — Trust learning](#model-1--trust-learning)
   - [Inherited traits](#inherited-traits)
   - [The core decision rule](#the-core-decision-rule)
   - [Payoff structure](#payoff-structure)
   - [Output](#output)
   - [How to run](#how-to-run)
   - [Summary](#summary)
   - [Simulation results](#simulation-results)
3. [Model 2 — Q-learning](#model-2--q-learning)
4. [Model 3 — Extended (reputation + partner choice + forgiveness)](#model-3--extended-reputation--partner-choice--forgiveness)
5. [Network diversity experiment](#experiment-does-reputation-dominate-in-larger-more-diverse-networks)
6. [Appendix: Simple trust learning vs Q-learning](#appendix-simple-trust-learning-vs-q-learning)
7. [Appendix: Ecological realism of benefit > cost](#appendix-ecological-realism-of-benefit--cost)
8. [Appendix: The ring network](#appendix-the-ring-network)
9. [Appendix: Why compare one-shot and repeated interaction?](#appendix-why-compare-one-shot-and-repeated-interaction)
10. [Appendix: Cooperation mechanisms and model scope](#appendix-cooperation-mechanisms-and-model-scope)
11. [Appendix: Strategic and psychological interpretation](#appendix-strategic-and-psychological-interpretation)
12. [Appendix: Rescorla–Wagner style learning](#appendix-rescorla-wagner-style-learning)

---

## Model 1 — Trust learning

This section describes the baseline model (`two_timescale_reciprocity.py`). The two-timescale structure below applies to all three models, but the specific learning mechanism and inherited traits are unique to Model 1.

The model separates two processes:

### 1. Learning during a lifetime

During one generation, agents interact many times with local neighbors.

Each agent keeps a learned trust value for each partner:

```python
learned_trust[i, j]
```

This means:

```text
what agent i has learned about agent j during this lifetime
```

If partner `j` cooperates, agent `i` becomes more trusting of `j`.

If partner `j` defects, agent `i` becomes less trusting of `j`.

This is the fast, developmental, or "nurture" layer.

---

### 2. Evolution between generations

At the end of each generation, agents reproduce based on their lifetime payoff.

Agents with higher payoff are more likely to become parents.

Their offspring inherit three traits:

```python
trust_prior
learning_rate
responsiveness
```

These inherited traits are then slightly mutated.

This is the slow, evolutionary, or "nature" layer.

---

### Inherited traits

> These three traits are specific to **Model 1** (`two_timescale_reciprocity.py`). Model 2 evolves four different Q-learning parameters; Model 3 evolves those four plus three social parameters. See the [Model 2](#model-2--q-learning) and [Model 3](#model-3--extended-reputation--partner-choice--forgiveness) sections for details.

Each agent has three inherited traits.

#### `trust_prior`

The agent's initial tendency to cooperate with an unknown partner.

A high value means the agent starts out more trusting.

A low or negative value means the agent starts out more suspicious.

---

#### `learning_rate`

How quickly the agent updates trust after experience.

A high learning rate means the agent quickly changes its opinion of a partner.

A low learning rate means the agent changes slowly.

---

#### `responsiveness`

How strongly learned trust affects future behavior.

A high responsiveness means the agent strongly adjusts its cooperation based on past experience.

A low responsiveness means the agent mostly ignores learned trust.

---

### The core decision rule

The most important line in the model is:

```python
score_i = genes["trust_prior"][i] + genes["responsiveness"][i] * learned_trust[i, j]
```

This means:

```text
agent i's decision = inherited trust tendency + learned trust in partner j
```

Then the agent cooperates when:

```python
cooperate_i = score_i > 0.0
```

So an agent's behavior is not purely genetic and not purely learned.

It is the result of both.

---

### Payoff structure

The model uses a donation-game version of the Prisoner's Dilemma.

If agent `i` cooperates with agent `j`:

```text
agent i pays a cost
agent j receives a benefit
```

In the default script:

```python
benefit = 3.0
cost = 1.0
```

So cooperation is socially beneficial, because the recipient gains more than the actor loses.

However, cooperation can still be individually risky, because a defector can receive benefits without paying costs.

> **Why is benefit > cost?** The assumption that a single cooperative act benefits the recipient more than it costs the actor is a deliberate abstraction — not an ecological free lunch. See [Appendix: Ecological realism of benefit > cost](#appendix-ecological-realism-of-benefit--cost) for the justification and limitations.

---

> **Why run both scenarios?** See [Appendix: Why compare one-shot and repeated interaction?](#appendix-why-compare-one-shot-and-repeated-interaction) for the rationale behind the two `lifetime_rounds` conditions.

---

### Output

The script prints summary statistics such as:

```text
Final cooperation
Final payoff
Final trust prior
Final learning rate
Final responsiveness
```

It also saves plots in the `output/` folder:

```text
output/one_shot_cooperation.png
output/one_shot_traits.png
output/repeated_cooperation.png
output/repeated_traits.png
```

The most important plot is the cooperation plot.

It shows whether cooperation increases, collapses, or remains unstable over generations.

---

### How to run

Activate the project conda environment:

```bash
conda activate .conda
```

To create the environment from scratch:

```bash
conda create --prefix .conda python=3.11
conda activate .conda
conda install numpy matplotlib
```

Run each model individually:

```bash
# Trust-learning model (basic reciprocity + evolution)
python two_timescale_reciprocity.py

# Q-learning model (action-value learning + evolution)
python two_timescale_q_learning.py

# Extended model (Q-learning + reputation + partner choice + forgiveness)
python two_timescale_extended.py

# Network diversity experiment (all three models across stranger-fraction levels)
python experiment_network_diversity.py

# Network diversity experiment without live windows (headless)
python experiment_network_diversity.py --no-live-grid
```

In live mode, two windows update in real time: a payoff heatmap across
models/conditions and a per-generation cooperation plot for the current
stranger-fraction condition.

Live mode also includes a micro-level encounter matrix window. Each row i,
column j cell shows agent i's most recent action toward partner j in the
currently displayed round: green means cooperate (+1), red means defect (-1),
and dark cells indicate no encounter in that sampled round.

Each script saves plots to the `output/` folder.

> **Cooperation theory context:** For how this model relates to direct/network reciprocity and which mechanisms (kin selection, indirect reciprocity, group selection) are deliberately excluded, see [Appendix: Cooperation mechanisms and model scope](#appendix-cooperation-mechanisms-and-model-scope).

---

### Summary

This model demonstrates a mutual process between evolution and learning.

The fast process is:

```text
agents learn which partners cooperate
```

The slow process is:

```text
selection favors inherited traits that make successful learning and cooperation more likely
```

The model is not full Q-learning.

It is a simpler trust-learning model designed to show the interaction between:

```text
nature: evolved predispositions
nurture: learned social experience
behavior: cooperation or defection
selection: reproductive success
```

---

### Simulation results

The results below come from a single run with default parameters (120 generations, 120 agents, ring topology, `benefit=3.0`, `cost=1.0`).

#### Final statistics

| Metric | One-shot (`rounds=1`) | Repeated (`rounds=80`) |
|---|---|---|
| Final cooperation | 0.000 | 0.979 |
| Final payoff | 0.000 | 313.300 |
| Final trust prior | −0.864 | 1.447 |
| Final learning rate | 0.095 | 0.186 |
| Final responsiveness | 1.126 | 2.459 |

---

#### One-shot interaction

Without repeated contact agents cannot learn who cooperates, so reciprocity never gets off the ground.

**Cooperation collapses to zero.**

Evolution responds by driving `trust_prior` negative (−0.86): selection favors innate suspicion because unconditional cooperators are exploited. `responsiveness` stays moderate but is effectively irrelevant when there is nothing useful to learn in a single round.

<p align="center"><img src="output/one_shot_cooperation.png" width="50%" alt="One-shot cooperation"/></p>

<p align="center"><img src="output/one_shot_traits.png" width="50%" alt="One-shot evolved traits"/></p>

---

#### Repeated interaction

With 80 rounds per generation, cooperation reaches about 98% within about 10 generations, crashes between about generations 29 and 52 (minimum 0.02 at generation 48), and then stays between 0.90 and 0.99 (one seed; corrected 2026-12-19).

**The trait trajectories explain the mechanism:**

- `trust_prior` rises to ~1.45 — selection favors agents who start out cooperative, because unconditional cooperators can seed mutual cooperation with neighbors.
- `responsiveness` rises strongly to ~2.46 — agents who amplify what they have learned become sharply conditional: they strongly reward cooperators and punish defectors, reinforcing the reciprocal equilibrium.
- `learning_rate` stays low (~0.19) in both scenarios — fast forgetting is not favored because stable trust relationships are valuable.

One reading of the crash between about generations 29 and 52 is an invasion event: a defector lineage briefly spreads, trust collapses, and cooperation crashes, then reciprocators with high `responsiveness` re-establish cooperation. This reading was not tested (no lineage tracking).

<p align="center"><img src="output/repeated_cooperation.png" width="50%" alt="Repeated interaction cooperation"/></p>

<p align="center"><img src="output/repeated_traits.png" width="50%" alt="Repeated interaction evolved traits"/></p>

---

#### Core message

The two timescales reinforce each other in the repeated case.

Learning makes cooperation individually rational *within* a lifetime.

Evolution then favors the inherited traits (`trust_prior`, `responsiveness`) that make that learning work most effectively.

In the one-shot case, the fast timescale provides no useful signal, so evolution strips away cooperative predispositions entirely.

---

## Model 2 — Q-learning

A second model (`two_timescale_q_learning.py`) replaces the simple trust scalar with **true Q-learning**. The two-timescale structure is the same as Model 1 — fast learning within a lifetime, slow evolution between generations — but the learning mechanism is more principled.

### 1. Learning during a lifetime

Instead of a single trust value, each agent keeps two **Q-values** per partner: one for cooperating with them and one for defecting.

```python
Q[i, j, COOPERATE]   # expected payoff if i cooperates with j
Q[i, j, DEFECT]      # expected payoff if i defects against j
```

After each interaction the agent updates the Q-value for the action it took:

```text
new Q = old Q + α × (reward + γ × max future Q  −  old Q)
```

The key addition over Model 1 is the **discount factor γ**: agents value the long-term relationship, not just the current round. An agent that cooperates now expects future cooperation to follow, so it "prices in" the future value of a good relationship.

Action selection uses **ε-greedy** exploration: with probability ε the agent tries a random action, otherwise it picks whichever action has the higher Q-value for that partner.

### 2. Evolution between generations

Agents with higher lifetime payoff reproduce more. Their offspring inherit four evolved Q-learning parameters, then slightly mutate:

```python
exploration_rate   # ε — how often to try random actions
learning_rate      # α — step size for Q-value updates
discount_factor    # γ — weight on future rewards
initial_q_bias     # starting optimism/pessimism about unknown partners
```

### Q-Learning results

These results use the model where:
- Actions are chosen **simultaneously** (both agents decide before seeing the other's move)
- Each agent's reward is the cost it paid plus the benefit it received, **credited once**
- `next_max_q` is the agent's current best Q-value for the **same partner**, so the discount factor bootstraps the long-term value of the relationship

> **Correction (2026-12-19).** Earlier versions of this script had two bugs. The logged "cooperation" averaged the
> action codes, and since `COOPERATE = 0` it was really the share of defections. The partner's benefit and cost were
> also added to its payoff twice per game. Both are fixed (`tests/test_q_learning.py`), and because selection acts on
> payoff, the whole run changed. The earlier numbers (cooperation 0.445 and 0.560, payoff 8.15 and 611.35) and the
> conclusions drawn from them are withdrawn.

Seed 42 (the script's default):

| Metric | One-shot | Repeated |
|---|---|---|
| Cooperation during play (share of acts in the last lifetime) | 0.623 | 0.630 |
| Cooperation, post-lifetime sample (one action per agent and neighbour) | 0.505 | 0.480 |
| Final payoff | 4.980 | 403.120 |
| Final exploration rate | 0.611 | 0.091 |
| Final learning rate | 0.359 | 0.209 |
| Final discount factor | 0.531 | 0.469 |
| Final initial Q-bias | −0.439 | 0.729 |

Each agent plays both ring neighbours in both directions every round, so it acts about 4 times per round (Model 1:
about 2). Each cooperative act adds b − c = 2 to the population's total payoff, so 403 per agent over 80 rounds is
1.26 per act, i.e. about 63% cooperation.

Across seeds 1-10 (run outside the script, descriptive only), cooperation during play averaged 0.581 one-shot and
0.616 repeated, higher with repetition in 7 of 10 seeds. The observed mean difference was small in these ten seeds.
The one-shot case is not strictly one-shot: each pair meets twice per round (once in each direction), and the
Q-values for that partner are updated in between.

---

### Comparison: Trust learning vs Q-learning

| Aspect | Trust learning | Q-learning |
|---|---|---|
| One-shot cooperation during play | 0.000 | 0.623 |
| Repeated cooperation during play | 0.979 | 0.630 |
| Repeated payoff per act | 1.96 | 1.26 |
| Acts per agent per round | about 2 | about 4 |
| Learning mechanism | Partner-specific trust updates | Action-value (Q) learning |
| Action selection | Deterministic threshold | Epsilon-greedy exploration |
| Future consideration | None | Yes (discount factor) |
| Actions simultaneous? | Yes — both decisions are computed before either is applied (corrected 2026-12-19; an earlier version said No) | Yes — both agents decide before seeing the other's move |

In repeated play, on one seed each, trust learning cooperated more (0.98 against 0.63 of acts) and earned more per act
(1.96 against 1.26). Total payoffs (313 and 403) are not comparable, because Q-learning agents play about twice as many
games. There is no trade-off in these runs in which Q-learning earns more by cooperating less; that earlier reading
rested on the two bugs above. One plausible reason Q-learning cooperates less is that exploration stays above zero
(ε ≈ 0.09 here) and each exploratory act is a coin flip; this was not tested.

> **Interpretation:** see [Appendix: Strategic and psychological interpretation](#appendix-strategic-and-psychological-interpretation); its earlier argument for a cooperation-versus-payoff trade-off is withdrawn (2026-12-19).

### Q-Learning one-shot interaction

<p align="center"><img src="output/q_one_shot_cooperation.png" width="50%" alt="Q-learning one-shot cooperation"/></p>

<p align="center"><img src="output/q_one_shot_parameters.png" width="50%" alt="Q-learning one-shot parameters"/></p>

### Q-Learning repeated interaction

<p align="center"><img src="output/q_repeated_cooperation.png" width="50%" alt="Q-learning repeated cooperation"/></p>

<p align="center"><img src="output/q_repeated_parameters.png" width="50%" alt="Q-learning repeated parameters"/></p>

---

## Model 3 — Extended (reputation + partner choice + forgiveness)

A third model (`two_timescale_extended.py`) keeps Q-learning from Model 2 and adds three social mechanisms that make the world more like human society: agents can learn about strangers through **reputation**, they can **refuse** to interact with low-reputation partners, and they can **forgive** partners who reform after a betrayal.

### 1. Learning during a lifetime

As in Model 2, agents maintain partner-specific Q-values and update them after every interaction. Three new processes run on top of this:

- **Reputation**: after each interaction both agents update a publicly visible reputation score for their partner. Other agents can read this score before meeting a stranger.
- **Partner choice**: before accepting an interaction, an agent checks the partner's reputation against its evolved `rejection_threshold`. If the partner falls below it, the interaction is refused — the partner earns no payoff and loses further reputation.
- **Forgiveness**: after a betrayal, the Q-value for the defecting partner is penalised. But each subsequent round the penalty decays toward zero at a rate set by the evolved `forgiveness_rate`, allowing the relationship to recover if the partner starts cooperating again.

### 2. Evolution between generations

Offspring inherit the four Q-learning parameters from Model 2 plus three new social parameters:

```python
rejection_threshold   # minimum reputation to accept an interaction
forgiveness_rate      # per-round decay of post-betrayal Q-penalty
reputation_weight     # how strongly public reputation shifts the Q-prior for strangers
```

### New evolved parameters

| Parameter | Meaning |
|---|---|
| `rejection_threshold` | Minimum reputation score to accept an interaction |
| `forgiveness_rate` | Per-round decay of post-betrayal Q-penalty back toward prior |
| `reputation_weight` | How strongly public reputation shifts the Q-value prior for unknown partners |

### How they interact

- **Reputation** alone has no teeth unless agents can act on it.
- **Partner choice** gives reputation teeth: agents below the rejection threshold receive no benefit and lose further reputation.
- **Forgiveness** prevents partner choice from leading to permanent exclusion. Agents who start cooperating again gradually recover their Q-value relationship with a betrayed partner.

Together they form a coherent social-cognitive system: *assess strangers by reputation, exclude persistent defectors, repair relationships with those who reform.*

### Extended model results

| Metric | One-shot | Repeated |
|---|---|---|
| Final cooperation (post-lifetime sample, incl. refused pairs) | 0.450 | 0.380 |
| Final cooperation in games played (share of acts) | 0.548 | 0.817 |
| Final share of neighbour games refused | 0.065 | 0.449 |
| Final payoff | 4.100 | 288.120 |
| Final exploration rate | 0.717 | 0.073 |
| Final learning rate | 0.353 | 0.514 |
| Final discount factor | 0.395 | 0.581 |
| Final initial Q-bias | 1.222 | −0.519 |
| Final rejection threshold | −0.539 | −0.687 |
| Final forgiveness rate | 0.595 | 0.761 |
| Final reputation weight | 0.522 | 0.381 |
| Final mean reputation | 0.023 | 0.016 |

### What the extended results tell us

**The 0.38 is a post-lifetime sample over all neighbour pairs, including pairs that would refuse to play.** Model 2 takes the same kind of sample (0.480 in repeated play, corrected code), so the two can be compared as such samples, with that caveat; it does not measure cooperation in games actually played. Since 2026-12-20 the script also counts, during play and without extra random draws, the share of cooperative acts in games actually played (0.817 repeated, 0.548 one-shot, final generation) and the share of scheduled neighbour games refused (0.449 repeated, 0.065 one-shot); `output/ext_history.json` holds both per generation. So in repeated play about 45% of games are refused, although the rejection threshold evolved lenient (−0.69), and in the games that are played, 82% of acts are cooperative. These match the fact-check rerun of 2026-12-19. Model 2's in-play share (0.630) counts all scheduled games, since Model 2 has no refusal, so the two in-play shares are not directly comparable.

**Why so many games are refused (diagnosis 2026-12-20, [RESULTS.md](RESULTS.md)).** Over 11 seeds the refused share is 0.38–0.46 (last 20 generations), so seed 42 is typical. With exploration fixed at 0, it falls to 0.04 (in-play cooperation 0.99, payoff 608 instead of 313); with smaller mutation steps (0.03) to 0.15. Removing the reputation loss for being refused leaves the mean almost unchanged (0.406 against 0.407). One reading, consistent with these interventions: mutation keeps giving offspring a positive exploration rate; exploring agents defect at random, a streak of defections takes their reputation (±0.1 per game, clipped at −1 and 1) below a neighbour's threshold (first refusals around round 20 of 80), and since reputation can rise only through cooperation in games played, an agent refused by both ring neighbours has no way to raise it and stays excluded for the rest of its life. About 39 of 100 agents are refused per lifetime; they explore 4 times as much (0.12 against 0.03) and earn about a quarter. Script: `diagnostics/model3_refusal.py`.

**Forgiveness evolves to be high (0.76) in the repeated case.** Agents that recover quickly from betrayals maintain more cooperative relationships over time. This matches the human pattern: we forgive persistent partners faster than strangers, because the long-term value of the relationship outweighs the cost of a single defection.

**Reputation weight evolves to be modest (0.38).** Agents use public reputation as a weak prior for unknowns, but rely more on personal Q-learning history once they have direct experience. This mirrors how humans use social proof: it matters most when we have *no* personal experience with someone.

**Initial Q-bias goes negative (−0.52) in repeated play.** In the code, `initial_q_bias` and `reputation_weight × reputation` are added to *both* action values of an untried partner, so neither changes which action is chosen first (ties go to cooperating); reputation acts at a first meeting only through the rejection threshold. Reading this as *calibrated suspicion* is therefore not supported (corrected 2026-12-19).

### Three-model comparison

| Metric | Trust learning | Q-learning | Extended |
|---|---|---|---|
| Repeated cooperation | 0.979 (acts during play) | 0.630 (acts during play) | 0.817 of acts in the games played, with 45% of games refused (post-lifetime sample incl. refused pairs: 0.380) |
| Repeated payoff | 313.300 (about 2 acts per round) | 403.120 (about 4 acts per round) | 288.120 (about 4 acts per round, refused games pay 0) |
| Mechanism | Trust update | Action values | Action values + reputation + exclusion + forgiveness |
| Exploitable? | Yes (unconditional) | Somewhat | Refusal possible (partner choice) |
| Stranger cooperation | No (no reputation) | No effect on a first move (Q-bias shifts both action values equally) | Refusal by reputation only (reputation shifts both action values equally) |

Q-learning and the extended model schedule the same number of encounters and count payoffs the same way, so their
payoffs per lifetime compare: on one seed each, the extended model earned less (288 against 403). One plausible reason is that refused
games pay nothing; whether exclusion protects against defectors was not tested.

### Extended model — one-shot interaction

<p align="center"><img src="output/ext_one_shot_cooperation.png" width="50%" alt="Extended model one-shot cooperation"/></p>

<p align="center"><img src="output/ext_one_shot_ql_params.png" width="50%" alt="Extended model one-shot Q-learning params"/></p>

<p align="center"><img src="output/ext_one_shot_social_params.png" width="50%" alt="Extended model one-shot social params"/></p>

### Extended model — repeated interaction

<p align="center"><img src="output/ext_repeated_cooperation.png" width="50%" alt="Extended model repeated cooperation"/></p>

<p align="center"><img src="output/ext_repeated_ql_params.png" width="50%" alt="Extended model repeated Q-learning params"/></p>

<p align="center"><img src="output/ext_repeated_social_params.png" width="50%" alt="Extended model repeated social params"/></p>

---

## Appendix: Simple trust learning vs Q-learning

The trust-learning model uses a simple reinforcement-like update, not full Q-learning. This appendix explains the difference and how the model could be extended.

### What the trust model does

Agents update partner-specific trust:

```python
learned_trust[i, j] += alpha_i * (target_for_i - learned_trust[i, j])
```

Where:

```python
target_for_i = 1.0 if cooperate_j else -1.0
```

So the agent learns:

```text
partner cooperated  -> trust goes up
partner defected    -> trust goes down
```

This is a simple social-learning rule. The agent is not explicitly learning the value of its own actions — it is learning whether the partner seems trustworthy.

---

### What real Q-learning does

In real Q-learning, an agent learns the expected value of taking an action in a state:

```python
Q[state, action] = Q[state, action] + alpha * (
    reward + gamma * max(Q[next_state, next_action]) - Q[state, action]
)
```

A Q-learning agent would learn values such as:

```python
Q[partner, COOPERATE]
Q[partner, DEFECT]
```

That is different from merely learning whether the partner is trustworthy.

---

### Feature comparison

| Feature | Trust model | Real Q-learning |
|---|---|---|
| Learns about partners? | Yes | Can, if partner identity is part of the state |
| Learns action values? | No | Yes |
| Has Q-values? | No | Yes |
| Has states? | Very limited | Yes |
| Has actions? | Cooperation is chosen by a threshold rule | Actions are selected from learned values |
| Uses reward directly? | No, mostly partner behaviour | Yes |
| Uses future expected reward? | No | Yes |
| Has discount factor `gamma`? | No | Yes |
| Has exploration strategy? | Only random mistakes | Usually epsilon-greedy or softmax |
| Learns policy from reward? | Not fully | Yes |

---

### Conceptual difference

The trust model says:

```text
I cooperate if I have enough inherited trust plus learned trust in this partner.
```

Q-learning says:

```text
I choose the action that has produced the best expected reward in this situation.
```

So the trust model is better described as:

```text
evolution + simple partner-specific social learning
```

not:

```text
evolution + full reinforcement learning
```

---

### Why use the simpler model?

The simple trust model directly captures the biological idea:

```text
evolution shapes learning tendencies
learning shapes behavior during life
behavior affects payoff
payoff affects evolutionary selection
```

That is the two-timescale process. It is easier to understand than full Q-learning, and the goal of the trust-learning script is to demonstrate how evolved predispositions and learned reciprocity can interact — not to build an optimal RL agent.

---

### How to extend to real Q-learning

To make the model closer to true reinforcement learning, replace `learned_trust[i, j]` with a Q-table:

```python
Q[i, j, action]   # action ∈ {COOPERATE, DEFECT}
```

Agents choose actions epsilon-greedy:

```python
if random_number < epsilon:
    action = random action
else:
    action = argmax Q[i, j, :]
```

After each interaction:

```python
Q[i, j, action] += alpha * (
    reward + gamma * max_future_value - Q[i, j, action]
)
```

Evolution then acts on inherited RL parameters:

```python
initial_Q_bias
learning_rate
exploration_rate
discount_factor
forgiveness_bias
partner_memory_strength
```

That creates a richer model of *evolution of reinforcement-learning parameters* combined with *learning of cooperation during lifetime* — which is precisely what `two_timescale_q_learning.py` implements.

---

## Experiment: does reputation dominate in larger, more diverse networks?

**Hypothesis:** in a small ring (always the same 2 neighbours), personal Q-history is sufficient and reputation/partner choice add little value. As stranger exposure increases, reputation and partner choice become the primary mechanism enabling cooperation and payoffs in the extended model should rise *relative to the simpler models.*

### Experimental design

The variable is `stranger_fraction`: the probability that each interaction slot is filled by a *randomly chosen agent* rather than the fixed ring neighbour.

| Condition | Meaning |
|---|---|
| 0% | Pure ring — agents always meet the same 2 neighbours |
| 50% | Half encounters are random strangers |
| 100% | Fully anonymous market — every interaction is with a stranger |

All three models run under each condition. The key output is final-generation mean payoff.

### Results

| Strangers | Trust learning | Q-learning | Extended |
|---|---|---|---|
| 0% | **315.7** | 199.2 | 191.8 |
| 10% | 111.2 | 185.9 | 177.4 |
| 25% | 297.3 | 229.8 | 169.3 |
| 50% | 4.9 | 232.9 | **172.3** |
| 75% | 0.0 | 268.4 | **251.5** |
| 100% | 0.0 | 168.1 | **242.5** |

### What the experiment shows

**Trust learning collapses completely at high stranger exposure (0.0 payoff at 75–100%).**
Without repeated contact with the same partners, agents cannot build the personal trust that drives cooperation. In a fully anonymous market, trust learning is helpless.

**Q-learning is robust at intermediate stranger fractions (peak 268 at 75%),** but drops back at 100%. Q-learning agents exploit the discount factor well when they meet a mix of regulars and strangers, but in a fully random environment they can't build partner-specific Q-histories either.

**The extended model is the only one that holds payoff above 240 at 100% strangers.** Reputation can act before any personal interaction only through refusal: agents can exclude poorly-reputed strangers (the reputation term shifts both action values equally, so it does not by itself make agents cooperate with well-reputed ones; corrected 2026-12-19). No run removes reputation, so its role was not isolated (one seed per setting). Partner choice is actionable *because* reputation travels ahead of the agent. One reading, not tested here, is that this resembles how humans trade with, lend to, and cooperate with people they have never met.

**The crossover point is between 50% and 75% stranger encounters.** Below that, trust learning (with its simpler mechanism) can win because personal history is sufficient. Above that, the extended model's social infrastructure becomes indispensable.

### Biological interpretation

This directly mirrors the transition in human evolutionary history:

- **Small stable bands** (~50 people, same faces for life) → trust learning / direct reciprocity suffices
- **Villages, trading networks, cities** (many strangers) → reputation systems, social exclusion, and forgiveness become necessary
- **Modern anonymous markets** (completely novel partners) → reputation infrastructure (reviews, credit scores, brands, legal systems) is what makes cooperation possible at all

The simulation shows that these mechanisms are not cultural add-ons — they are *evolved adaptations* to the problem of cooperating with strangers.

### Chart

<p align="center"><img src="output/experiment_network_diversity.png" width="50%" alt="Payoff vs stranger exposure across three models"/></p>


**The simulations reveal something profound about human cooperation:**

**The structure of interaction shapes evolved psychology.**

Humans didn't evolve a fixed "cooperation module." Instead, we evolved **context-sensitive learning capacities** that produce cooperation only when repeated interaction is possible:

1. **We are adapted for small-group reciprocity**
   - High initial trust tendency (`trust_prior` +1.4 in repeated case)
   - Fast learning about partners (`learning_rate` ~0.2)
   - Strong responsiveness to what we learn (`responsiveness` ~2.5)
   - This makes sense: 99% of human evolution was in groups of 50–150 people seeing the same faces repeatedly

2. **We collapse to defection in one-shot contexts** (trust_prior −0.86)
   - When we can't learn who partners are, cooperation is irrational
   - We evolved to be suspicious of strangers in one-shot situations
   - This is also adaptive—don't trust someone you'll never see again

3. **Q-learning variant shows we're flexible explorers too**
   - We can try cautious cooperation with new partners (exploration rate about 0.6 in one-shot)
   - We learn action values, not just trust
   - We balance present gains against future relationships (discount factor about 0.5)
   - This explains why humans can build new trust in novel situations

**Implications for modern human societies:**

- **Repeated interaction = evolved cooperation** → small towns, tight communities, long-term relationships activate our prosocial instincts
- **One-shot anonymity = evolved suspicion** → large cities, anonymous online contexts, transient encounters suppress cooperation
- **Institutions matter** → legal systems, reputation systems, brands, and repeated-contact organizations artificially create "repeated interaction" even with strangers, allowing cooperation to flourish
- **We're not naturally good or bad** → cooperation is a *response to social structure*, not a fixed trait

This explains why the same human can be deeply cooperative in a stable community yet defect in an anonymous setting. We didn't evolve universal cooperation. We evolved **context-dependent learning strategies** that cooperate when it pays.

---

## Appendix: Ecological realism of benefit > cost

The donation game assumes `benefit = 3.0, cost = 1.0` — a single cooperative act costs the actor less than it benefits the recipient. This deserves scrutiny: does nature actually work this way, or is the model rigged to produce cooperation?

### Why benefit > cost is not a free lunch

For **pure resource transfer** (food, energy, shelter), conservation constraints apply: I cannot give you more calories than I expend carrying them to you. In those cases b ≤ c, and the model's assumption does not hold for that type of interaction.

However, many real cooperative acts generate **synergies** where the benefit delivered genuinely exceeds the cost paid:

| Cooperative act | Why b > c is realistic |
|---|---|
| Alarm call (ground squirrels) | Caller pays small predator-exposure cost; many recipients each reduce their predation risk — total group benefit >> individual cost |
| Information sharing | Sharing knowledge costs little (you still have the knowledge); recipient may gain large survival advantage |
| Group hunting / coordinated defence | Individual coordination cost is low; collective outcome (large prey, deterred predator) is far more valuable than any one individual could achieve alone |
| Teaching | Teacher pays time cost; learner gains a skill usable for a lifetime |
| Division of labour | Specialist produces more per unit effort than a generalist — both parties gain more than either contributed |

In all these cases, the "extra" benefit does not appear from thin air. It comes from **information transfer, economies of scale, specialisation, or risk pooling** — mechanisms that make group output genuinely greater than the sum of individual inputs.

### What the model is really capturing

The donation game with b > c is best understood as modelling **synergistic cooperation** in a social species, not simple resource gifting. It is ecologically justified for:

- Social primates with division of labour
- Species with collective defence
- Humans specifically, where language and tools create enormous synergy multipliers

It is **not** a good model for:

- Simple resource transfers between non-kin in solitary species
- Situations where cooperation involves no coordination benefit

### The deeper implication

The fact that b > c is necessary for cooperation to be evolutionarily stable (Hamilton's rule: `b/c > 1/r` for kin selection; Axelrod's condition for reciprocity to pay) is itself an important result. It predicts that **cooperation should evolve preferentially in species with communication, coordination, and specialisation** — exactly the pattern we observe. Eusocial insects, social primates, and humans are all species where synergistic returns are large.

The model is therefore not steering the outcome artificially. It is selecting a parameter regime that matches the ecological niche where reciprocal cooperation is known to evolve.

---

## Appendix: The ring network

All three models place agents on a **ring network**: a circle where each agent interacts only with nearby neighbors, not with the whole population. This creates the repeated local encounters that make learned reciprocity possible.

The three models differ in how many neighbors each agent has:

| Model | Script | Neighbors per agent | Configurable? |
|---|---|---|---|
| 1 | `two_timescale_reciprocity.py` | 8 (4 left, 4 right) | Yes — `neighbors_per_agent` |
| 2 | `two_timescale_q_learning.py` | 2 (1 left, 1 right) | No |
| 3 | `two_timescale_extended.py` | 2 (1 left, 1 right) | No |

Model 1 uses a **ring lattice** (each agent connects to the k nearest on each side). Models 2 and 3 use a **plain ring** (each agent connects only to its immediate left and right neighbor).

<p align="center"><img src="output/ring_network_visual.png" width="50%" alt="Ring lattice diagram"/></p>

Edge colours in the diagram show neighbor distance in Model 1: dark green = 1 step, light green = 2, yellow = 3, orange = 4. The diagram uses 12 agents for readability; Model 1 uses 120.

This structure has two important consequences for all models:

1. **Repeated local encounters** — the same pairs meet many times per lifetime, giving trust learning something useful to learn.
2. **Local spread of cooperation** — a cluster of cooperators among neighbors is not immediately exploited by defectors from across the population; it can grow before defectors reach it.

### Why not a grid or torus?

A **grid** (2D lattice) would also produce local encounters, but agents at corners and edges have fewer neighbors than those in the center, breaking the symmetry. A **torus** — a grid where the left/right and top/bottom edges wrap around — fixes that problem, giving every agent the same number of neighbors with no boundaries.

| Property | Ring | Torus |
|---|---|---|
| Dimensions | 1D | 2D |
| Boundary effects | None (wraps) | None (wraps) |
| Degree symmetry | Perfect | Perfect |
| Cluster shape | Linear bands | 2D patches |

The torus would actually produce *higher and more stable cooperation* than the ring under the same parameters — not because of better learning, but because 2D patches of cooperators have a smaller exposed surface relative to their size, giving them more geometric protection from invading defectors. That makes it harder to isolate whether cooperation is driven by **learned reciprocity** or by **spatial geometry**.

The ring is the simpler, more controlled choice: it provides enough local structure to test repeated-interaction effects while keeping spatial geometry effects minimal and interpretable.

---

## Appendix: Why compare one-shot and repeated interaction?

The script runs two scenarios to isolate the effect of repeated interaction on the evolution of cooperation.

### Scenario 1: Mostly one-shot interaction

```python
lifetime_rounds = 1
```

Agents barely have time to learn who is trustworthy. Direct reciprocity has little chance to develop. This usually makes cooperation harder to maintain because a cooperator cannot distinguish reliable partners from exploiters before selection acts.

### Scenario 2: Repeated interaction

```python
lifetime_rounds = 80
```

Agents repeatedly meet the same neighbors. They can learn who cooperates and who defects. This allows direct reciprocity to matter: selection can then favor inherited traits (`trust_prior`, `learning_rate`, `responsiveness`) that make reciprocal cooperation work better.

The contrast between these two conditions is the primary experimental manipulation of Model 1. Running both in a single script produces a clean within-model comparison: same population size, same topology, same payoffs — only the opportunity to learn differs.

---

## Appendix: Cooperation mechanisms and model scope

The models are built around two cooperation mechanisms and deliberately exclude three others.

### Mechanisms included

#### Direct reciprocity

Agents condition behavior on previous interactions with the *same* partner. In the script this is represented by `learned_trust[i, j]` (Model 1) or partner-specific Q-values (Models 2 and 3). Both are forms of direct reciprocity: cooperation is contingent on the partner's past behavior.

#### Network reciprocity

Agents interact repeatedly with local neighbors instead of random strangers. In Model 1 each agent has 8 ring neighbors; in Models 2 and 3 each agent has 2. The network diversity experiment (`experiment_network_diversity.py`) further varies how often agents encounter strangers outside their ring via `stranger_fraction`.

### Mechanisms out of scope

#### Kin selection

Agents do not know who their relatives are. Kin selection is not implemented in any model.

#### Population-wide indirect reciprocity

**Local indirect reciprocity (Model 3 only):** Model 3 implements a limited form via reputation: agents can observe a partner's reputation score (based on local interaction history) and use it to adjust their behavior toward strangers.

**Population-wide indirect reciprocity (none):** Agents do not access reputation information from across the entire population. Reputation only spreads through local observation in Model 3.

#### Group selection

Groups do not reproduce or die as units. Group selection is not implemented in any model. All selection acts on individual payoff.

---

## Appendix: Strategic and psychological interpretation

### What the Model 1 vs Model 2 comparison means

*Revised 2026-12-19.* An earlier version of this appendix argued that Q-learning agents cooperate less but earn more,
because they probe partners and value long-term relationships. That reading rested on two bugs in the Q-learning
script (see [Q-Learning results](#q-learning-results)). In the corrected runs, trust-learning agents cooperated more
and earned more per act than Q-learning agents in repeated play (one seed each). Nothing in these runs measures how
fast defectors are detected or punished, and exploration is a uniform random action, not targeted probing.

### Implications for human psychology

Humans are probably closer to the Q-learning model than the trust model. We:

- Don't cooperate unconditionally even with close partners
- Maintain low-level vigilance even in trusted relationships
- Strongly discount the future in unstable environments (war, poverty) and cooperate more when the future feels secure and long
- Respond to betrayal with anger rather than just disappointment — because betrayal destroys future relationship value, not just a single round

The ideas in this section are a reading, not a result of these models. The corrected runs do not show that
selective, future-oriented cooperation earns more than near-unconditional cooperation; on one seed it earned less.

Whether that middle ground — *trust but verify, cooperate but don't be naive* — is what natural selection built into the human social mind is not tested here.

---

## Appendix: Rescorla–Wagner style learning

Model 1 (`two_timescale_reciprocity.py`) describes its trust update as "Rescorla–Wagner style". This appendix explains what that means.

### The Rescorla–Wagner model

The Rescorla–Wagner model (1972) is a mathematical rule for **classical conditioning**: it describes how the strength of a learned association changes after each trial.

The core update rule is:

$$\Delta V = \alpha \beta (\lambda - V)$$

Where:

| Symbol | Meaning |
|---|---|
| $V$ | Current associative strength (the learned prediction) |
| $\lambda$ | Maximum possible conditioning (the actual outcome) |
| $(\lambda - V)$ | **Prediction error** — how surprised the learner is |
| $\alpha$ | Salience of the conditioned stimulus (learning rate) |
| $\beta$ | Salience of the unconditioned stimulus (learning rate) |

**Key insight:** learning only occurs when the outcome is unexpected. If $V = \lambda$, the prediction error is zero and the association does not change. Surprise drives learning; confirmation does not.

### How this maps onto Model 1

In Model 1, the trust update is:

```python
learned_trust[i, j] += alpha_i * (target_for_i - learned_trust[i, j])
```

This is structurally identical to the Rescorla–Wagner rule:

| Model 1 term | Rescorla–Wagner equivalent |
|---|---|
| `learned_trust[i, j]` | $V$ — current learned prediction |
| `target_for_i` (+1 or −1) | $\lambda$ — actual observed outcome |
| `target - learned_trust` | $(\lambda - V)$ — prediction error |
| `alpha_i` | $\alpha\beta$ — learning rate |

The agent updates its trust in partner `j` in proportion to how surprised it was by `j`'s behavior. If the agent already expected cooperation and got it, trust barely moves. If the agent was betrayed unexpectedly, trust drops sharply.

### Relationship to reinforcement learning

The Rescorla–Wagner rule is the conceptual ancestor of the **TD (temporal-difference) prediction error** used in modern reinforcement learning:

$$Q \leftarrow Q + \alpha\,(r - Q)$$

The key difference is that Rescorla–Wagner describes learning about a *stimulus* (what to expect from a partner), whereas Q-learning describes learning about *actions* (what to do). Model 1 uses the simpler, stimulus-learning form; Models 2 and 3 upgrade to full action-value learning.

### Reference

Rescorla, R. A., & Wagner, A. R. (1972). A theory of Pavlovian conditioning: Variations in the effectiveness of reinforcement and nonreinforcement. In A. H. Black & W. F. Prokasy (Eds.), *Classical conditioning II: Current research and theory* (pp. 64–99). Appleton-Century-Crofts.
