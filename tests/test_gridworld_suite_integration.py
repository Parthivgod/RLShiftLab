"""Integration test running trained GridWorld policies through RLShiftLab Suite."""

from __future__ import annotations

from pathlib import Path

from rlshiftlab import ActionSlip, ObservationNoise, Suite, Transition
from rlshiftlab.envs.gridworld import GridWorldEnv
from rlshiftlab.tabular.algorithms import (
    frozen_policy,
    train_q_learning,
    train_sarsa,
)


def test_gridworld_suite_evaluation(tmp_path: Path) -> None:
    env = GridWorldEnv(max_episode_steps=30)
    q_table, _ = train_q_learning(env, episodes=40, seed=0)
    s_table, _ = train_sarsa(env, episodes=40, seed=1)

    q_pol = frozen_policy(q_table)
    s_pol = frozen_policy(s_table)

    def count_obstacles(t: Transition) -> float:
        return float(t.info.get("hit_obstacle", False))

    suite = Suite(
        env_fn=lambda: GridWorldEnv(max_episode_steps=30),
        shifts=[
            ActionSlip(levels=[0.1, 0.2]),
            ObservationNoise(levels=[0.1]),
        ],
        n_episodes=10,
        seed=42,
        success_fn=lambda ep: ep.terminated,
        step_metrics={"obstacle_hits": count_obstacles},
    )

    results = suite.evaluate({"Q-learning": q_pol, "SARSA": s_pol})
    summary = results.summary()
    assert "Q-learning" in summary
    assert "SARSA" in summary
    assert any(row["metric"] == "obstacle_hits" for row in results.metric_rows)

    # Export CSV, HTML, and plot
    csv_file = tmp_path / "results.csv"
    metrics_file = tmp_path / "metrics.csv"
    plot_file = tmp_path / "plot.png"
    html_file = tmp_path / "report.html"

    results.to_csv(csv_file)
    assert csv_file.exists()
    results.to_metrics_csv(metrics_file)
    assert metrics_file.exists()
    results.plot(plot_file)
    assert plot_file.exists()
    results.to_html(html_file)
    assert html_file.exists()

    # Paired comparison
    comp = results.compare("Q-learning", "SARSA", metric="return")
    assert comp.meta["left"] == "Q-learning"
    assert comp.meta["right"] == "SARSA"
    comp_csv = tmp_path / "comp.csv"
    comp.to_csv(comp_csv)
    assert comp_csv.exists()
