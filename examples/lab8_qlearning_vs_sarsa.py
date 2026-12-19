"""Complete Lab 8 Experiment: Q-Learning vs SARSA in 5x5 GridWorld with RLShiftLab."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from rlshiftlab import (
    ActionSlip,
    GridWorldEnv,
    Suite,
    Transition,
    frozen_policy,
    plot_grid_policy,
    plot_q_values,
    plot_training_curves,
    train_q_learning,
    train_sarsa,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "artifacts" / "lab8"


def main() -> None:
    started = perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== RL Lab 8: Q-Learning vs SARSA in 5x5 GridWorld ===")

    # 1. Initialize 5x5 GridWorld matching Lab 8 specifications
    env = GridWorldEnv(
        rows=5,
        cols=5,
        start_state=20,  # S20 (bottom-left)
        goal_state=4,    # S4 (top-right)
        obstacles=[6, 11, 13, 17],
        step_reward=-1.0,
        obstacle_reward=-10.0,
        wall_reward=-10.0,
        goal_reward=10.0,
        max_episode_steps=100,
    )
    print("\nInitial Grid World Layout:")
    print(env.render_ascii())

    # 2. Train Q-Learning (off-policy TD control)
    print("\nTraining Q-Learning agent (500 episodes)...")
    q_table, q_hist = train_q_learning(
        env=env,
        episodes=500,
        alpha=0.5,
        gamma=0.9,
        epsilon=0.1,
        seed=42,
    )
    print(q_hist.summary())

    # 3. Train SARSA (on-policy TD control)
    print("\nTraining SARSA agent (500 episodes)...")
    s_table, s_hist = train_sarsa(
        env=env,
        episodes=500,
        alpha=0.5,
        gamma=0.9,
        epsilon=0.1,
        seed=42,
    )
    print(s_hist.summary())

    # 4. Generate Lab 8 Visualizations for Submission
    print("\nGenerating Lab 8 Visualizations...")
    plot_training_curves(
        {"Q-learning": q_hist, "SARSA": s_hist},
        window=15,
        title="Lab 8: Training Convergence Comparison",
        filepath=OUTPUT_DIR / "training_curves.png",
    )

    plot_grid_policy(
        env=env,
        q_table=q_table,
        title="Q-Learning Optimal Policy (Hugs Obstacles)",
        filepath=OUTPUT_DIR / "q_policy.png",
    )

    plot_grid_policy(
        env=env,
        q_table=s_table,
        title="SARSA Optimal Policy (Safer Detour)",
        filepath=OUTPUT_DIR / "sarsa_policy.png",
    )

    plot_q_values(
        env=env,
        q_table=q_table,
        title="Q-Learning State Values V(s)",
        filepath=OUTPUT_DIR / "q_values.png",
    )

    plot_q_values(
        env=env,
        q_table=s_table,
        title="SARSA State Values V(s)",
        filepath=OUTPUT_DIR / "sarsa_values.png",
    )

    # 5. RLShiftLab Robustness Evaluation
    print("\nRunning RLShiftLab Robustness Evaluation under Action Slips...")
    q_policy = frozen_policy(q_table)
    sarsa_policy = frozen_policy(s_table)

    def count_obstacles(transition: Transition) -> float:
        return float(transition.info.get("hit_obstacle", False))

    suite = Suite(
        env_fn=lambda: GridWorldEnv(
            rows=5,
            cols=5,
            start_state=20,
            goal_state=4,
            obstacles=[6, 11, 13, 17],
            max_episode_steps=100,
        ),
        shifts=[
            ActionSlip(levels=[0.05, 0.1, 0.2, 0.3]),
        ],
        n_episodes=100,
        seed=123,
        success_fn=lambda ep: ep.terminated,
        step_metrics={"obstacle_hits": count_obstacles},
    )

    results = suite.evaluate({"Q-learning": q_policy, "SARSA": sarsa_policy})
    print("\nRobustness Evaluation Summary:")
    print(results.summary())

    results.to_csv(OUTPUT_DIR / "robustness_results.csv")
    results.plot(OUTPUT_DIR / "robustness_degradation.png")
    results.to_html(OUTPUT_DIR / "lab8_report.html")

    contrast = results.compare("Q-learning", "SARSA", metric="return")
    contrast.to_csv(OUTPUT_DIR / "comparison_return.csv")
    contrast.plot(OUTPUT_DIR / "comparison_return.png")

    print(f"\nAll artifacts generated in: {OUTPUT_DIR}")
    print(f"Total execution time: {perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
