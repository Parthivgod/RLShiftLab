"""Evaluate two frozen CartPole heuristics under observation noise and action slip."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np

from rlshiftlab import ActionSlip, ObservationNoise, Suite


def angle_velocity(observation: np.ndarray) -> int:
    """Push in the direction of pole angle plus half its angular velocity."""
    return int(observation[2] + 0.5 * observation[3] > 0)


def angle_only(observation: np.ndarray) -> int:
    """Push in the direction of the observed pole angle."""
    return int(observation[2] > 0)


def main() -> None:
    """Run the complete CartPole example and save its three artifacts."""
    output_dir = Path(__file__).resolve().parents[1] / "artifacts" / "cartpole"
    output_dir.mkdir(parents=True, exist_ok=True)

    suite = Suite(
        env_fn=lambda: gym.make("CartPole-v1"),
        shifts=[
            ObservationNoise([0.01, 0.05, 0.1, 0.2]),
            ActionSlip([0.05, 0.1, 0.2]),
        ],
        n_episodes=100,
        seed=0,
        success_fn=lambda episode: episode.truncated,
    )
    started = perf_counter()
    results = suite.evaluate(
        {"angle+velocity": angle_velocity, "angle-only": angle_only}
    )
    nominal = next(
        row
        for row in results.rows
        if row["policy"] == "angle+velocity" and row["shift"] == "nominal"
    )
    if nominal["mean_return"] < 195:
        raise RuntimeError(
            "angle+velocity nominal mean return is below the expected threshold of 195: "
            f"{nominal['mean_return']:.3f}"
        )

    csv_path = output_dir / "results.csv"
    image_path = output_dir / "degradation.png"
    html_path = output_dir / "report.html"
    results.to_csv(csv_path)
    results.plot(image_path)
    results.to_html(html_path)

    print(results.summary())
    print(f"angle+velocity nominal mean return: {nominal['mean_return']:.3f}")
    print(f"Runtime: {perf_counter() - started:.2f} seconds")
    print(f"CSV: {csv_path}")
    print(f"Plot: {image_path}")
    print(f"HTML: {html_path}")


if __name__ == "__main__":
    main()
