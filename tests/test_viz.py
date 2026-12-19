"""Tests for visualization functions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rlshiftlab.envs.gridworld import GridWorldEnv
from rlshiftlab.tabular.history import TrainingHistory
from rlshiftlab.viz.grid import (
    plot_grid_policy,
    plot_q_values,
    plot_training_curves,
)


def test_plot_grid_policy(tmp_path: Path) -> None:
    env = GridWorldEnv()
    q_table = np.random.default_rng(0).random((25, 4))
    save_path = tmp_path / "policy.png"

    fig = plot_grid_policy(env, q_table, filepath=save_path)
    assert save_path.exists()
    assert isinstance(fig, plt.Figure)


def test_plot_q_values(tmp_path: Path) -> None:
    env = GridWorldEnv()
    q_table = np.random.default_rng(0).random((25, 4))
    save_path = tmp_path / "q_values.png"

    fig = plot_q_values(env, q_table, filepath=save_path)
    assert save_path.exists()
    assert isinstance(fig, plt.Figure)


def test_plot_training_curves(tmp_path: Path) -> None:
    h1 = TrainingHistory("Q-learning", returns=np.arange(15), lengths=np.arange(15), td_errors=np.zeros(15))
    h2 = TrainingHistory("SARSA", returns=np.arange(15) * 0.9, lengths=np.arange(15), td_errors=np.zeros(15))
    save_path = tmp_path / "curves.png"

    fig = plot_training_curves({"Q": h1, "SARSA": h2}, filepath=save_path, window=3)
    assert save_path.exists()
    assert isinstance(fig, plt.Figure)
