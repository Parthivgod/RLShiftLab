"""Tests for tabular Q-learning, SARSA, and TrainingHistory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rlshiftlab.envs.gridworld import GridWorldEnv
from rlshiftlab.tabular.algorithms import (
    frozen_policy,
    train_q_learning,
    train_sarsa,
)
from rlshiftlab.tabular.history import TrainingHistory


def test_train_q_learning_basic() -> None:
    env = GridWorldEnv(max_episode_steps=50)
    q_table, history = train_q_learning(
        env,
        episodes=30,
        alpha=0.5,
        gamma=0.9,
        epsilon=0.1,
        seed=42,
    )
    assert q_table.shape == (25, 4)
    assert isinstance(history, TrainingHistory)
    assert history.algorithm == "Q-learning"
    assert history.episodes == 30
    assert len(history.returns) == 30
    assert len(history.lengths) == 30
    assert len(history.td_errors) == 30


def test_train_sarsa_basic() -> None:
    env = GridWorldEnv(max_episode_steps=50)
    q_table, history = train_sarsa(
        env,
        episodes=30,
        alpha=0.5,
        gamma=0.9,
        epsilon=0.1,
        seed=42,
    )
    assert q_table.shape == (25, 4)
    assert isinstance(history, TrainingHistory)
    assert history.algorithm == "SARSA"
    assert history.episodes == 30


def test_reproducibility() -> None:
    env1 = GridWorldEnv(max_episode_steps=30)
    env2 = GridWorldEnv(max_episode_steps=30)

    q1, h1 = train_q_learning(env1, episodes=20, seed=123)
    q2, h2 = train_q_learning(env2, episodes=20, seed=123)

    np.testing.assert_allclose(q1, q2)
    np.testing.assert_allclose(h1.returns, h2.returns)


def test_invalid_parameters() -> None:
    env = GridWorldEnv()
    with pytest.raises(ValueError, match="positive integer"):
        train_q_learning(env, episodes=0)
    with pytest.raises(ValueError, match="alpha"):
        train_q_learning(env, alpha=0.0)
    with pytest.raises(ValueError, match="gamma"):
        train_q_learning(env, gamma=1.5)
    with pytest.raises(ValueError, match="epsilon"):
        train_q_learning(env, epsilon=-0.1)


def test_frozen_policy_immutability() -> None:
    q_table = np.zeros((25, 4))
    q_table[20, 0] = 5.0  # UP is best action at S20
    policy = frozen_policy(q_table)

    action = policy(20)
    assert action == 0

    # Changing original q_table should NOT affect frozen policy
    q_table[20, 0] = 0.0
    q_table[20, 3] = 10.0
    assert policy(20) == 0


def test_history_summary_and_export(tmp_path: Path) -> None:
    history = TrainingHistory(
        algorithm="TestAlg",
        returns=[1.0, 2.0, 3.0, 4.0, 5.0],
        lengths=[10, 8, 7, 5, 4],
        td_errors=[0.5, 0.4, 0.3, 0.2, 0.1],
    )
    summary = history.summary()
    assert "TestAlg" in summary
    assert "5 episodes" in summary

    csv_file = tmp_path / "history.csv"
    history.to_csv(csv_file)
    assert csv_file.exists()
    content = csv_file.read_text(encoding="utf-8")
    assert "episode,return,length,mean_td_error" in content
    assert "5,5.0,4,0.1" in content

    plot_file = tmp_path / "curve.png"
    fig = history.plot(filepath=plot_file, window=2)
    assert plot_file.exists()
    assert fig is not None
