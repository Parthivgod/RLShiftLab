"""Grid and training visualizations for tabular RL and GridWorld environments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from rlshiftlab.envs.gridworld import GridWorldEnv
    from rlshiftlab.tabular.history import TrainingHistory

ACTION_ARROW_VECTORS: dict[int, tuple[float, float]] = {
    0: (0.0, -0.3),  # UP
    1: (0.0, 0.3),   # DOWN
    2: (-0.3, 0.0),  # LEFT
    3: (0.3, 0.0),   # RIGHT
}

ACTION_UNICODE: dict[int, str] = {
    0: "↑",
    1: "↓",
    2: "←",
    3: "→",
}


def plot_grid_policy(
    env: GridWorldEnv,
    q_table: np.ndarray,
    title: str = "GridWorld Policy",
    filepath: str | Path | None = None,
) -> plt.Figure:
    """Plot the learned policy on the GridWorld with obstacle, start, and goal markings."""
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    rows, cols = env.rows, env.cols

    # Draw grid cells
    for r in range(rows):
        for c in range(cols):
            state = env.to_state(r, c)
            # Coordinates for drawing
            x, y = c, r

            # Determine cell color & label
            if state in env.obstacles:
                color = "#ffcccc"
                label = "X\n(Obstacle)"
                text_color = "darkred"
            elif state == env.goal_state:
                color = "#c8e6c9"
                label = "G\n(Goal)"
                text_color = "darkgreen"
            elif state == env.start_state:
                color = "#bbdefb"
                label = "S\n(Start)"
                text_color = "darkblue"
            else:
                color = "#f5f5f5"
                label = ""
                text_color = "black"

            rect = plt.Rectangle(
                (x - 0.5, y - 0.5),
                1.0,
                1.0,
                facecolor=color,
                edgecolor="#888888",
                linewidth=1.5,
            )
            ax.add_patch(rect)

            # State ID in corner
            ax.text(
                x - 0.42,
                y - 0.35,
                f"S{state}",
                fontsize=8,
                color="#555555",
                ha="left",
                va="top",
            )

            # Obstacle / Goal / Start text
            if label:
                ax.text(
                    x,
                    y,
                    label,
                    fontsize=11,
                    weight="bold",
                    color=text_color,
                    ha="center",
                    va="center",
                )
            else:
                # Greedy action arrow
                best_action = int(np.argmax(q_table[state]))
                arrow_str = ACTION_UNICODE.get(best_action, "?")
                ax.text(
                    x,
                    y,
                    arrow_str,
                    fontsize=20,
                    weight="bold",
                    color="#1976d2",
                    ha="center",
                    va="center",
                )

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)  # Invert y-axis so row 0 is at top
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([f"Col {c}" for c in range(cols)])
    ax.set_yticklabels([f"Row {r}" for r in range(rows)])
    ax.set_title(title, fontsize=13, weight="bold", pad=12)

    if filepath is not None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_q_values(
    env: GridWorldEnv,
    q_table: np.ndarray,
    title: str = "State Values V(s) = max_a Q(s, a)",
    filepath: str | Path | None = None,
) -> plt.Figure:
    """Plot state-value heatmap for the 5x5 grid."""
    v_values = np.max(q_table, axis=1).reshape((env.rows, env.cols))

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(v_values, cmap="YlGnBu", origin="upper")
    plt.colorbar(im, ax=ax, label="Value")

    for r in range(env.rows):
        for c in range(env.cols):
            s = env.to_state(r, c)
            if s in env.obstacles:
                text = f"S{s}\n[X]\n-10.0"
                color = "red"
            elif s == env.goal_state:
                text = f"S{s}\n[G]\n{v_values[r, c]:.1f}"
                color = "green"
            else:
                text = f"S{s}\n{v_values[r, c]:.1f}"
                color = "black" if v_values[r, c] < (np.max(v_values) * 0.7) else "white"

            ax.text(c, r, text, ha="center", va="center", fontsize=9, color=color, weight="bold")

    ax.set_xticks(range(env.cols))
    ax.set_yticks(range(env.rows))
    ax.set_xticklabels([f"Col {c}" for c in range(env.cols)])
    ax.set_yticklabels([f"Row {r}" for r in range(env.rows)])
    ax.set_title(title, fontsize=13, weight="bold", pad=12)

    if filepath is not None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_training_curves(
    histories: Mapping[str, TrainingHistory] | Sequence[TrainingHistory],
    window: int = 10,
    title: str = "Training Convergence Comparison",
    filepath: str | Path | None = None,
) -> plt.Figure:
    """Plot side-by-side training comparisons (Returns and Episode Lengths)."""
    if isinstance(histories, Mapping):
        history_items = list(histories.items())
    else:
        history_items = [(h.algorithm, h) for h in histories]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    fig, (ax_ret, ax_len) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    for idx, (label, hist) in enumerate(history_items):
        color = colors[idx % len(colors)]
        episodes = np.arange(1, hist.episodes + 1)

        # Plot faint raw returns
        ax_ret.plot(episodes, hist.returns, alpha=0.18, color=color)
        if hist.episodes >= window:
            kernel = np.ones(window) / window
            smoothed_ret = np.convolve(hist.returns, kernel, mode="valid")
            ax_ret.plot(
                np.arange(window, hist.episodes + 1),
                smoothed_ret,
                label=f"{label} (w={window})",
                color=color,
                linewidth=2.2,
            )
        else:
            ax_ret.plot(episodes, hist.returns, label=label, color=color, linewidth=2.0)

        # Plot faint raw lengths
        ax_len.plot(episodes, hist.lengths, alpha=0.18, color=color)
        if hist.episodes >= window:
            kernel = np.ones(window) / window
            smoothed_len = np.convolve(hist.lengths, kernel, mode="valid")
            ax_len.plot(
                np.arange(window, hist.episodes + 1),
                smoothed_len,
                label=f"{label} (w={window})",
                color=color,
                linewidth=2.2,
            )
        else:
            ax_len.plot(episodes, hist.lengths, label=label, color=color, linewidth=2.0)

    ax_ret.set_title("Episodic Cumulative Return", fontsize=11, weight="bold")
    ax_ret.set_xlabel("Episode")
    ax_ret.set_ylabel("Total Return")
    ax_ret.grid(True, linestyle="--", alpha=0.5)
    ax_ret.legend()

    ax_len.set_title("Episode Length (Steps to Goal)", fontsize=11, weight="bold")
    ax_len.set_xlabel("Episode")
    ax_len.set_ylabel("Steps")
    ax_len.grid(True, linestyle="--", alpha=0.5)
    ax_len.legend()

    fig.suptitle(title, fontsize=13, weight="bold")

    if filepath is not None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    return fig
