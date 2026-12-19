"""
Two-timescale reciprocity simulation with true Q-learning.

Agents learn partner-specific Q-values for cooperation vs defection.
Evolution acts on Q-learning parameters: exploration rate, learning rate,
discount factor, and initial Q-bias.

This is a more sophisticated model than the simple trust-learning version.
Agents explicitly learn the expected value of each action with each partner.
"""

import argparse

import dataclasses
import numpy as np
import matplotlib.pyplot as plt
from typing import NamedTuple

from live_viewer import SimulationViewer


COOPERATE = 0
DEFECT = 1


class Params(NamedTuple):
    """Simulation parameters."""

    num_agents: int = 100
    num_generations: int = 120
    lifetime_rounds: int = 80
    benefit: float = 3.0
    cost: float = 1.0
    mutation_std: float = 0.1


@dataclasses.dataclass
class Agent:
    """An agent with Q-learning parameters and Q-table."""

    # Evolved traits (inherited, mutated each generation)
    exploration_rate: float  # epsilon for epsilon-greedy
    learning_rate: float  # alpha, Q-learning step size
    discount_factor: float  # gamma, future reward weight
    initial_q_bias: float  # initial optimism/pessimism for Q-values

    # Learned during lifetime
    # Q[partner_id, action] = expected value of action with partner
    Q: dict = dataclasses.field(default_factory=dict)

    # Lifetime stats
    payoff: float = 0.0

    def get_q(self, partner_id: int, action: int) -> float:
        """Get Q-value, initializing if needed."""
        if (partner_id, action) not in self.Q:
            self.Q[(partner_id, action)] = self.initial_q_bias
        return self.Q[(partner_id, action)]

    def set_q(self, partner_id: int, action: int, value: float) -> None:
        """Set Q-value."""
        self.Q[(partner_id, action)] = value

    def select_action(
        self, partner_id: int, rng: np.random.Generator
    ) -> int:
        """
        Epsilon-greedy action selection.
        With prob epsilon: random action.
        With prob 1-epsilon: greedy (best Q-value).
        """
        if rng.random() < self.exploration_rate:
            return int(rng.integers(0, 2))  # random action

        q_coop = self.get_q(partner_id, COOPERATE)
        q_defect = self.get_q(partner_id, DEFECT)
        return COOPERATE if q_coop >= q_defect else DEFECT

    def learn(
        self, partner_id: int, action: int, reward: float, next_max_q: float
    ) -> None:
        """
        Q-learning update.
        Q[s,a] += alpha * (r + gamma * max_Q[s'] - Q[s,a])
        """
        current_q = self.get_q(partner_id, action)
        new_q = (
            current_q
            + self.learning_rate
            * (reward + self.discount_factor * next_max_q - current_q)
        )
        self.set_q(partner_id, action, new_q)

    def reset_for_generation(self) -> None:
        """Clear lifetime state for next generation."""
        self.Q.clear()
        self.payoff = 0.0


def make_ring_neighbors(num_agents: int) -> list[list[int]]:
    """Create a ring topology: each agent has left and right neighbors."""
    neighbors = []
    for i in range(num_agents):
        left = (i - 1) % num_agents
        right = (i + 1) % num_agents
        neighbors.append([left, right])
    return neighbors


def run_simulation(
    params: Params,
    generation_callback=None,
    round_callback=None,
) -> dict[str, list[float]]:
    """Run a two-timescale Q-learning simulation."""
    rng = np.random.default_rng(seed=42)

    # Initialize population
    agents = [
        Agent(
            exploration_rate=rng.uniform(0.1, 0.5),
            learning_rate=rng.uniform(0.1, 0.5),
            discount_factor=rng.uniform(0.5, 0.95),
            initial_q_bias=rng.normal(0, 1),
        )
        for _ in range(params.num_agents)
    ]

    neighbors = make_ring_neighbors(params.num_agents)

    history = {
        "mean_cooperation": [],
        "play_cooperation": [],
        "mean_payoff": [],
        "mean_exploration_rate": [],
        "mean_learning_rate": [],
        "mean_discount_factor": [],
        "mean_initial_q_bias": [],
    }

    # Run generations
    for generation in range(params.num_generations):
        # Lifetime interactions
        coop_acts = 0
        total_acts = 0
        for round_idx in range(params.lifetime_rounds):
            round_events: list[tuple[int, int, int, int]] = []
            for i in range(params.num_agents):
                for j in neighbors[i]:
                    # Both directions of interaction
                    act_i, act_j = _interact_pair(agents, i, j, params, rng)
                    round_events.append((i, j, act_i, act_j))
                    coop_acts += (act_i == COOPERATE) + (act_j == COOPERATE)
                    total_acts += 2
            if round_callback is not None:
                round_callback(generation, round_idx, round_events)

        # Record statistics: share of COOPERATE actions in a post-lifetime
        # sample over all (agent, neighbour) pairs. COOPERATE is coded 0, so
        # the comparison is needed (averaging the codes gives the defect share).
        cooperation = np.mean(
            [
                agents[i].select_action(j, rng) == COOPERATE
                for i in range(params.num_agents)
                for j in neighbors[i]
            ]
        )
        history["mean_cooperation"].append(cooperation)
        # Share of COOPERATE actions actually played during the lifetime
        # (uses no random draws, so the run itself is unchanged).
        history["play_cooperation"].append(coop_acts / total_acts)
        if generation_callback is not None:
            generation_callback(generation, float(cooperation))
        history["mean_payoff"].append(
            np.mean([a.payoff for a in agents])
        )
        history["mean_exploration_rate"].append(
            np.mean([a.exploration_rate for a in agents])
        )
        history["mean_learning_rate"].append(
            np.mean([a.learning_rate for a in agents])
        )
        history["mean_discount_factor"].append(
            np.mean([a.discount_factor for a in agents])
        )
        history["mean_initial_q_bias"].append(
            np.mean([a.initial_q_bias for a in agents])
        )

        # Reproduction based on payoff (shift to ensure non-negative)
        payoffs = np.array([a.payoff for a in agents])
        # Shift payoffs so minimum is 0.1 (ensure all positive for weighting)
        shifted_payoffs = payoffs - payoffs.min() + 0.1
        weights = shifted_payoffs / shifted_payoffs.sum()

        parent_indices = rng.choice(
            params.num_agents, size=params.num_agents, p=weights
        )
        new_agents = []
        for parent_idx in parent_indices:
            parent = agents[parent_idx]
            child = Agent(
                exploration_rate=parent.exploration_rate
                + rng.normal(0, params.mutation_std),
                learning_rate=parent.learning_rate
                + rng.normal(0, params.mutation_std),
                discount_factor=parent.discount_factor
                + rng.normal(0, params.mutation_std),
                initial_q_bias=parent.initial_q_bias
                + rng.normal(0, params.mutation_std),
            )
            # Clamp parameters to valid ranges
            child.exploration_rate = np.clip(child.exploration_rate, 0.0, 1.0)
            child.learning_rate = np.clip(child.learning_rate, 0.01, 1.0)
            child.discount_factor = np.clip(child.discount_factor, 0.0, 1.0)
            new_agents.append(child)

        agents = new_agents

        # Reset for next generation
        for a in agents:
            a.reset_for_generation()

    return history


def _interact_pair(
    agents: list[Agent],
    i: int,
    j: int,
    params: Params,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """
    Single simultaneous interaction between agents i and j.

    Both agents choose their actions before observing the other's choice,
    so rewards include what each received from the other. next_max_q is
    the agent's current best Q-value for this same partner, giving the
    discount factor a real role in bootstrapping future relationship value.
    """
    agent_i = agents[i]
    agent_j = agents[j]

    # Simultaneous action selection
    action_i = agent_i.select_action(j, rng)
    action_j = agent_j.select_action(i, rng)

    # Donation game: each agent's reward is what it paid plus what it
    # received from the other. Each payoff is credited once, below.
    reward_i = 0.0
    if action_i == COOPERATE:
        reward_i -= params.cost
    if action_j == COOPERATE:
        reward_i += params.benefit

    reward_j = 0.0
    if action_j == COOPERATE:
        reward_j -= params.cost
    if action_i == COOPERATE:
        reward_j += params.benefit

    agent_i.payoff += reward_i
    agent_j.payoff += reward_j

    # next_max_q: best Q-value agent currently holds for this same partner.
    # This bootstraps the long-term value of the relationship, making the
    # discount factor (gamma) genuinely functional.
    next_max_q_i = max(
        agent_i.get_q(j, COOPERATE), agent_i.get_q(j, DEFECT)
    )
    next_max_q_j = max(
        agent_j.get_q(i, COOPERATE), agent_j.get_q(i, DEFECT)
    )

    agent_i.learn(j, action_i, reward_i, next_max_q_i)
    agent_j.learn(i, action_j, reward_j, next_max_q_j)
    return action_i, action_j


def plot_history(
    history: dict[str, list[float]],
    title: str,
    save_prefix: str | None = None,
) -> None:
    """Plot cooperation and traits over time."""
    fig1 = plt.figure(figsize=(10, 6))
    plt.plot(
        history["play_cooperation"],
        label="During play (share of acts)",
        linewidth=2,
    )
    plt.plot(
        history["mean_cooperation"],
        label="Post-lifetime sample",
        linewidth=1.5,
        alpha=0.7,
    )
    plt.ylim(-0.02, 1.02)
    plt.xlabel("Generation", fontsize=12)
    plt.ylabel("Share of cooperative actions", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        fig1.savefig(f"output/{save_prefix}_cooperation.png", dpi=150)

    fig2 = plt.figure(figsize=(10, 6))
    plt.plot(
        history["mean_exploration_rate"],
        label="Exploration rate (ε)",
        linewidth=2,
    )
    plt.plot(
        history["mean_learning_rate"],
        label="Learning rate (α)",
        linewidth=2,
    )
    plt.plot(
        history["mean_discount_factor"],
        label="Discount factor (γ)",
        linewidth=2,
    )
    plt.plot(
        history["mean_initial_q_bias"],
        label="Initial Q-bias",
        linewidth=2,
    )
    plt.xlabel("Generation", fontsize=12)
    plt.ylabel("Mean parameter value", fontsize=12)
    plt.title(title + " — evolved Q-learning parameters", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        fig2.savefig(f"output/{save_prefix}_parameters.png", dpi=150)


def summarize(history: dict[str, list[float]], label: str) -> None:
    """Print final statistics."""
    print(f"\n{label}")
    print("-" * len(label))
    print(f"Final cooperation:       {history['mean_cooperation'][-1]:.3f}"
          "  (post-lifetime sample)")
    print(f"Final play cooperation:  {history['play_cooperation'][-1]:.3f}"
          "  (share of acts during the lifetime)")
    print(f"Final payoff:            {history['mean_payoff'][-1]:.3f}")
    print(
        f"Final exploration rate:  {history['mean_exploration_rate'][-1]:.3f}"
    )
    print(
        f"Final learning rate:     {history['mean_learning_rate'][-1]:.3f}"
    )
    print(
        f"Final discount factor:   {history['mean_discount_factor'][-1]:.3f}"
    )
    print(
        f"Final initial Q-bias:    {history['mean_initial_q_bias'][-1]:.3f}"
    )


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(
        description="Run Q-learning two-timescale simulation"
    )
    parser.add_argument(
        "--no-live-grid",
        action="store_true",
        help="Disable live cooperation and encounter-matrix windows",
    )
    args = parser.parse_args()
    live = not args.no_live_grid

    os.makedirs("output", exist_ok=True)

    # Case 1: one-shot interaction
    one_shot_params = Params(lifetime_rounds=1)
    os_viewer = (
        SimulationViewer(
            one_shot_params.num_agents,
            one_shot_params.num_generations,
            one_shot_params.lifetime_rounds,
            title="One-shot interaction (Q-learning)",
        )
        if live else None
    )
    one_shot = run_simulation(
        one_shot_params,
        generation_callback=os_viewer.update_generation if os_viewer else None,
        round_callback=os_viewer.update_encounter_round if os_viewer else None,
    )
    summarize(one_shot, "One-shot interaction (Q-learning)")

    # Case 2: repeated interaction
    repeated_params = Params(lifetime_rounds=80)
    rep_viewer = (
        SimulationViewer(
            repeated_params.num_agents,
            repeated_params.num_generations,
            repeated_params.lifetime_rounds,
            title="Repeated interaction (Q-learning)",
        )
        if live else None
    )
    repeated = run_simulation(
        repeated_params,
        generation_callback=rep_viewer.update_generation if rep_viewer else None,
        round_callback=rep_viewer.update_encounter_round if rep_viewer else None,
    )
    summarize(repeated, "Repeated interaction (Q-learning)")

    plot_history(
        one_shot, "One-shot interaction (Q-learning)", save_prefix="q_one_shot"
    )
    plot_history(
        repeated,
        "Repeated interaction (Q-learning)",
        save_prefix="q_repeated",
    )

    if live:
        print("\nLive viewer: close plot windows to finish.")
        plt.ioff()
    plt.show()
