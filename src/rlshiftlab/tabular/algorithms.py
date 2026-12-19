"""Tabular Q-learning and SARSA training algorithms with frozen policy export."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from rlshiftlab.tabular.history import TrainingHistory


def _select_action(
    q_row: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Choose action with epsilon-greedy exploration, breaking ties randomly."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q_row)))
    max_val = np.max(q_row)
    best_actions = np.where(q_row == max_val)[0]
    if len(best_actions) == 1:
        return int(best_actions[0])
    return int(rng.choice(best_actions))


def train_q_learning(
    env: gym.Env,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.1,
    epsilon_decay: float = 1.0,
    epsilon_min: float = 0.01,
    seed: int = 0,
    max_steps: int = 100,
) -> tuple[np.ndarray, TrainingHistory]:
    """Train a tabular Q-learning agent (off-policy TD control).

    Args:
        env: Gymnasium environment with Discrete observation and action spaces.
        episodes: Number of training episodes.
        alpha: Learning rate in (0, 1].
        gamma: Discount factor in [0, 1].
        epsilon: Initial exploration rate in [0, 1].
        epsilon_decay: Multiplicative decay factor for epsilon per episode.
        epsilon_min: Lower bound for epsilon after decay.
        seed: Random seed for training reproducibility.
        max_steps: Maximum step limit per episode.

    Returns:
        (q_table, history) containing the learned state-action values and training logs.
    """
    if not isinstance(env.observation_space, gym.spaces.Discrete):
        raise TypeError(f"Expected Discrete observation space, got {env.observation_space!r}")
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise TypeError(f"Expected Discrete action space, got {env.action_space!r}")
    if episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")

    rng = np.random.default_rng(seed)
    n_states = int(env.observation_space.n)
    n_actions = int(env.action_space.n)
    q_table = np.zeros((n_states, n_actions), dtype=np.float64)

    returns = np.zeros(episodes, dtype=np.float64)
    lengths = np.zeros(episodes, dtype=np.int64)
    td_errors = np.zeros(episodes, dtype=np.float64)

    current_eps = float(epsilon)

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000_000)))
        state = int(obs)
        ep_return = 0.0
        ep_steps = 0
        ep_td_sum = 0.0

        for _ in range(max_steps):
            action = _select_action(q_table[state], current_eps, rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = int(next_obs)
            reward_f = float(reward)

            # Off-policy TD target: use max Q over next state actions
            if terminated:
                next_val = 0.0
            else:
                next_val = gamma * float(np.max(q_table[next_state]))

            target = reward_f + next_val
            td_error = target - q_table[state, action]
            q_table[state, action] += alpha * td_error

            ep_return += reward_f
            ep_steps += 1
            ep_td_sum += abs(td_error)

            if terminated or truncated:
                break
            state = next_state

        returns[ep] = ep_return
        lengths[ep] = ep_steps
        td_errors[ep] = ep_td_sum / max(1, ep_steps)
        current_eps = max(epsilon_min, current_eps * epsilon_decay)

    params: dict[str, Any] = {
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_init": epsilon,
        "epsilon_decay": epsilon_decay,
        "epsilon_min": epsilon_min,
        "seed": seed,
        "max_steps": max_steps,
    }
    history = TrainingHistory("Q-learning", returns, lengths, td_errors, params)
    return q_table, history


def train_sarsa(
    env: gym.Env,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 0.9,
    epsilon: float = 0.1,
    epsilon_decay: float = 1.0,
    epsilon_min: float = 0.01,
    seed: int = 0,
    max_steps: int = 100,
) -> tuple[np.ndarray, TrainingHistory]:
    """Train a tabular SARSA agent (on-policy TD control).

    Args:
        env: Gymnasium environment with Discrete observation and action spaces.
        episodes: Number of training episodes.
        alpha: Learning rate in (0, 1].
        gamma: Discount factor in [0, 1].
        epsilon: Initial exploration rate in [0, 1].
        epsilon_decay: Multiplicative decay factor for epsilon per episode.
        epsilon_min: Lower bound for epsilon after decay.
        seed: Random seed for training reproducibility.
        max_steps: Maximum step limit per episode.

    Returns:
        (q_table, history) containing the learned state-action values and training logs.
    """
    if not isinstance(env.observation_space, gym.spaces.Discrete):
        raise TypeError(f"Expected Discrete observation space, got {env.observation_space!r}")
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise TypeError(f"Expected Discrete action space, got {env.action_space!r}")
    if episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")

    rng = np.random.default_rng(seed)
    n_states = int(env.observation_space.n)
    n_actions = int(env.action_space.n)
    q_table = np.zeros((n_states, n_actions), dtype=np.float64)

    returns = np.zeros(episodes, dtype=np.float64)
    lengths = np.zeros(episodes, dtype=np.int64)
    td_errors = np.zeros(episodes, dtype=np.float64)

    current_eps = float(epsilon)

    for ep in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000_000)))
        state = int(obs)
        action = _select_action(q_table[state], current_eps, rng)

        ep_return = 0.0
        ep_steps = 0
        ep_td_sum = 0.0

        for _ in range(max_steps):
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = int(next_obs)
            reward_f = float(reward)

            # On-policy TD target: use chosen next_action
            if terminated:
                next_val = 0.0
                next_action = None
            else:
                next_action = _select_action(q_table[next_state], current_eps, rng)
                next_val = gamma * float(q_table[next_state, next_action])

            target = reward_f + next_val
            td_error = target - q_table[state, action]
            q_table[state, action] += alpha * td_error

            ep_return += reward_f
            ep_steps += 1
            ep_td_sum += abs(td_error)

            if terminated or truncated:
                break
            state = next_state
            if next_action is not None:
                action = next_action

        returns[ep] = ep_return
        lengths[ep] = ep_steps
        td_errors[ep] = ep_td_sum / max(1, ep_steps)
        current_eps = max(epsilon_min, current_eps * epsilon_decay)

    params: dict[str, Any] = {
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_init": epsilon,
        "epsilon_decay": epsilon_decay,
        "epsilon_min": epsilon_min,
        "seed": seed,
        "max_steps": max_steps,
    }
    history = TrainingHistory("SARSA", returns, lengths, td_errors, params)
    return q_table, history


def frozen_policy(q_table: np.ndarray) -> Callable[[int], int]:
    """Return a frozen greedy policy backed by an immutable copy of the Q-table.

    RLShiftLab policies are deterministic callables from observation to action.
    """
    frozen = np.array(q_table, copy=True, dtype=np.float64)
    frozen.flags.writeable = False

    def choose(observation: int) -> int:
        obs = int(observation)
        row = frozen[obs]
        return int(np.argmax(row))

    return choose
