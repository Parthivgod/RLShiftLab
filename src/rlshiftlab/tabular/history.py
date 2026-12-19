"""Training history tracking and visualization for tabular RL algorithms."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


class TrainingHistory:
    """Holds per-episode statistics from a tabular training run."""

    def __init__(
        self,
        algorithm: str,
        returns: Sequence[float] | np.ndarray,
        lengths: Sequence[int] | np.ndarray,
        td_errors: Sequence[float] | np.ndarray,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.algorithm = str(algorithm)
        self.returns = np.asarray(returns, dtype=np.float64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.td_errors = np.asarray(td_errors, dtype=np.float64)
        self.params = dict(params or {})
        self.episodes = len(self.returns)

    def summary(self) -> str:
        """Return a formatted string summarizing training performance."""
        if self.episodes == 0:
            return f"[{self.algorithm}] Empty training history."
        recent_count = max(1, int(self.episodes * 0.1))
        initial_return = float(np.mean(self.returns[:recent_count]))
        final_return = float(np.mean(self.returns[-recent_count:]))
        initial_length = float(np.mean(self.lengths[:recent_count]))
        final_length = float(np.mean(self.lengths[-recent_count:]))

        lines = [
            f"=== {self.algorithm} Training Summary ({self.episodes} episodes) ===",
            f"  Initial 10% Return: {initial_return:.2f} (mean length: {initial_length:.1f})",
            f"  Final 10% Return:   {final_return:.2f} (mean length: {final_length:.1f})",
            f"  Best Return:        {float(np.max(self.returns)):.2f}",
            f"  Worst Return:       {float(np.min(self.returns)):.2f}",
            f"  Total Steps:        {int(np.sum(self.lengths))}",
        ]
        return "\n".join(lines)

    def to_csv(self, filepath: str | Path) -> None:
        """Export per-episode training log to CSV."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "return", "length", "mean_td_error"])
            for ep in range(self.episodes):
                writer.writerow(
                    [
                        ep + 1,
                        float(self.returns[ep]),
                        int(self.lengths[ep]),
                        float(self.td_errors[ep]),
                    ]
                )

    def plot(
        self,
        filepath: str | Path | None = None,
        window: int = 10,
    ) -> Any:
        """Plot episodic return and length learning curves."""
        import matplotlib.pyplot as plt

        fig, (ax_ret, ax_len) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

        episodes = np.arange(1, self.episodes + 1)
        # 1. Episode Returns
        ax_ret.plot(episodes, self.returns, alpha=0.25, color="steelblue", label="Raw return")
        if self.episodes >= window:
            kernel = np.ones(window) / window
            smoothed = np.convolve(self.returns, kernel, mode="valid")
            ax_ret.plot(
                np.arange(window, self.episodes + 1),
                smoothed,
                color="navy",
                linewidth=2.0,
                label=f"Rolling mean (w={window})",
            )
        ax_ret.set_title(f"{self.algorithm} Episode Return")
        ax_ret.set_xlabel("Episode")
        ax_ret.set_ylabel("Total Return")
        ax_ret.grid(True, linestyle="--", alpha=0.5)
        ax_ret.legend()

        # 2. Episode Lengths
        ax_len.plot(episodes, self.lengths, alpha=0.25, color="coral", label="Raw steps")
        if self.episodes >= window:
            kernel = np.ones(window) / window
            smoothed = np.convolve(self.lengths, kernel, mode="valid")
            ax_len.plot(
                np.arange(window, self.episodes + 1),
                smoothed,
                color="firebrick",
                linewidth=2.0,
                label=f"Rolling mean (w={window})",
            )
        ax_len.set_title(f"{self.algorithm} Episode Length")
        ax_len.set_xlabel("Episode")
        ax_len.set_ylabel("Steps")
        ax_len.grid(True, linestyle="--", alpha=0.5)
        ax_len.legend()

        if filepath is not None:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=150)
            plt.close(fig)

        return fig
