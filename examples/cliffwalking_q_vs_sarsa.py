"""Train tabular CliffWalking policies, then evaluate them while frozen."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np

from rlshiftlab import ActionSlip, ObservationNoise, Suite

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.5
GAMMA = 1.0
EPSILON = 0.1
TRAIN_EPISODES = 500


def environment_id() -> str:
    """Use the original CliffWalking ID when installed, otherwise its successor."""
    return "CliffWalking-v0" if "CliffWalking-v0" in gym.registry else "CliffWalking-v1"


def make_env(env_id: str) -> gym.Env:
    """Construct deterministic CliffWalking with a 200-step episode cap."""
    kwargs: dict[str, object] = {"max_episode_steps": 200}
    if env_id == "CliffWalking-v1":
        kwargs["is_slippery"] = False
    return gym.make(env_id, **kwargs)


def epsilon_greedy(q_values: np.ndarray, state: int, rng: np.random.Generator) -> int:
    """Choose an exploratory action, breaking greedy ties by lowest index."""
    if rng.random() < EPSILON:
        return int(rng.integers(q_values.shape[1]))
    return int(np.argmax(q_values[state]))


def train_q_learning(env_id: str) -> np.ndarray:
    """Train one Q-learning table; only true termination removes bootstrapping."""
    env = make_env(env_id)
    rng = np.random.default_rng(0)
    q_values = np.zeros((env.observation_space.n, env.action_space.n), dtype=float)
    try:
        for episode in range(TRAIN_EPISODES):
            state, _ = env.reset(seed=episode)
            while True:
                action = epsilon_greedy(q_values, int(state), rng)
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_value = 0.0 if terminated else GAMMA * float(np.max(q_values[int(next_state)]))
                q_values[int(state), action] += ALPHA * (
                    float(reward) + next_value - q_values[int(state), action]
                )
                if terminated or truncated:
                    break
                state = next_state
    finally:
        env.close()
    return q_values


def train_sarsa(env_id: str) -> np.ndarray:
    """Train one SARSA table; time-limit truncation keeps a next-state value."""
    env = make_env(env_id)
    rng = np.random.default_rng(0)
    q_values = np.zeros((env.observation_space.n, env.action_space.n), dtype=float)
    try:
        for episode in range(TRAIN_EPISODES):
            state, _ = env.reset(seed=episode)
            action = epsilon_greedy(q_values, int(state), rng)
            while True:
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_action = (
                    None if terminated else epsilon_greedy(q_values, int(next_state), rng)
                )
                next_value = (
                    0.0 if next_action is None else GAMMA * q_values[int(next_state), next_action]
                )
                q_values[int(state), action] += ALPHA * (
                    float(reward) + next_value - q_values[int(state), action]
                )
                if terminated or truncated:
                    break
                state, action = next_state, next_action
    finally:
        env.close()
    return q_values


def greedy_policy(q_values: np.ndarray) -> Callable[[int], int]:
    """Return a frozen greedy policy for a trained table."""
    def choose(observation: int) -> int:
        return int(np.argmax(q_values[int(observation)]))

    return choose


def main() -> None:
    """Train, evaluate, and write the degradation artifacts at the repository root."""
    started = perf_counter()
    env_id = environment_id()
    print(f"CliffWalking environment: {env_id}")
    q_learning = train_q_learning(env_id)
    sarsa = train_sarsa(env_id)

    suite = Suite(
        env_fn=lambda: make_env(env_id),
        shifts=[
            ActionSlip(levels=[0.05, 0.1, 0.2, 0.3]),
            ObservationNoise(levels=[0.05, 0.1, 0.2, 0.3]),
        ],
        n_episodes=200,
        seed=0,
        success_fn=lambda episode: episode.terminated,
    )
    results = suite.evaluate(
        {"Q-learning": greedy_policy(q_learning), "SARSA": greedy_policy(sarsa)}
    )

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    results.to_csv(ROOT / "results.csv")
    results.plot(docs / "cliffwalking_degradation.png")
    results.to_html(ROOT / "report.html")
    print(results.summary())
    print(f"Total wall time: {perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()
