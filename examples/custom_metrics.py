"""Tiny frozen-policy example for per-step and final-episode metric callbacks.

This is an API demonstration on a hand-built toy environment, not a research
benchmark or evidence about trained reinforcement learning policies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces

from rlshiftlab import ActionSlip, Suite


class ToySignalEnv(gym.Env):
    """Three-step discrete environment that reports an event in step info."""

    def __init__(self) -> None:
        self.observation_space = spaces.Discrete(3)
        self.action_space = spaces.Discrete(2)
        self.state = 0
        self.steps = 0
        self.events = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        super().reset(seed=seed)
        self.state = int(seed or 0) % 3
        self.steps = 0
        self.events = 0
        return self.state, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, int]]:
        if self.steps >= 3:
            raise RuntimeError("episode has already ended")
        unsafe_event = int(action == 1 and self.state == 0)
        self.events += unsafe_event
        reward = float(action == self.state % 2)
        self.steps += 1
        self.state = (self.state + 1) % 3
        info = {"unsafe_event": unsafe_event, "events_total": self.events}
        return self.state, reward, self.steps == 3, False, info


def main(output_dir: Path | None = None) -> Path:
    """Evaluate two fixed actions and write separate v0.2 audit artifacts."""
    destination = output_dir or Path(__file__).resolve().parents[1] / "artifacts" / "v0.2" / "custom_metrics"
    destination.mkdir(parents=True, exist_ok=True)

    suite = Suite(
        env_fn=ToySignalEnv,
        shifts=[ActionSlip([0.2, 0.5])],
        n_episodes=20,
        seed=202,
        success_fn=lambda episode: episode.episode_return >= 2,
        step_metrics={"unsafe_events": lambda transition: transition.info["unsafe_event"]},
        episode_metrics={
            "events_from_final_info": lambda episode: episode.final_info["events_total"]
        },
    )
    # These callable policies are frozen constants; the example trains nothing.
    results = suite.evaluate(
        {"always-zero": lambda observation: 0, "always-one": lambda observation: 1}
    )
    return_difference = results.compare("always-zero", "always-one")
    event_difference = results.compare("always-zero", "always-one", metric="unsafe_events")

    results.to_csv(destination / "results.csv")
    results.to_metrics_csv(destination / "metrics.csv")
    results.to_episode_csv(destination / "episodes.csv")
    results.plot(destination / "degradation.png")
    return_difference.to_csv(destination / "return_comparison.csv")
    return_difference.plot(destination / "return_comparison.png")
    event_difference.to_csv(destination / "event_comparison.csv")
    results.to_html(destination / "report.html", comparisons=[return_difference, event_difference])

    print("Toy frozen-policy metric callback example (not a research benchmark)")
    print(results.summary())
    print(return_difference.summary())
    print(event_difference.summary())
    print(f"Artifacts: {destination}")
    return destination


if __name__ == "__main__":
    main()
