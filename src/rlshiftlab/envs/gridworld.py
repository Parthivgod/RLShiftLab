"""Gymnasium-compliant 5x5 GridWorld environment for RL Lab 8."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3

ACTION_NAMES: dict[int, str] = {
    ACTION_UP: "UP",
    ACTION_DOWN: "DOWN",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
}

ACTION_SYMBOLS: dict[int, str] = {
    ACTION_UP: "^",
    ACTION_DOWN: "v",
    ACTION_LEFT: "<",
    ACTION_RIGHT: ">",
}

# Default obstacles matching Lab 8:
# Row 1 Col 1 -> S6
# Row 2 Col 1 -> S11
# Row 2 Col 3 -> S13
# Row 3 Col 2 -> S17
DEFAULT_OBSTACLES: frozenset[int] = frozenset({6, 11, 13, 17})


class GridWorldEnv(gym.Env):
    """A 5x5 (or N x M) navigation grid with obstacles, boundary walls, and goals.

    Conforms to Gymnasium 0.29+ Env interface with Discrete observation and
    action spaces.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["ansi", "human"]}

    def __init__(
        self,
        rows: int = 5,
        cols: int = 5,
        start_state: int = 20,
        goal_state: int = 4,
        obstacles: Sequence[int] | set[int] | frozenset[int] | None = None,
        step_reward: float = -1.0,
        obstacle_reward: float = -10.0,
        wall_reward: float = -10.0,
        goal_reward: float = 10.0,
        obstacle_bounce: bool = True,
        max_episode_steps: int = 100,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if rows < 2 or cols < 2:
            raise ValueError(f"rows and cols must be >= 2, got {rows}x{cols}")
        n_states = rows * cols
        if not (0 <= start_state < n_states):
            raise ValueError(f"start_state {start_state} must be in [0, {n_states})")
        if not (0 <= goal_state < n_states):
            raise ValueError(f"goal_state {goal_state} must be in [0, {n_states})")
        if start_state == goal_state:
            raise ValueError("start_state and goal_state must be distinct")

        self.rows = rows
        self.cols = cols
        self.n_states = n_states
        self.start_state = int(start_state)
        self.goal_state = int(goal_state)

        if obstacles is None:
            self.obstacles = frozenset(DEFAULT_OBSTACLES)
        else:
            self.obstacles = frozenset(int(s) for s in obstacles)

        if self.start_state in self.obstacles:
            raise ValueError(f"start_state {self.start_state} cannot be an obstacle")
        if self.goal_state in self.obstacles:
            raise ValueError(f"goal_state {self.goal_state} cannot be an obstacle")

        self.step_reward = float(step_reward)
        self.obstacle_reward = float(obstacle_reward)
        self.wall_reward = float(wall_reward)
        self.goal_reward = float(goal_reward)
        self.obstacle_bounce = bool(obstacle_bounce)
        self.max_episode_steps = int(max_episode_steps)
        self.render_mode = render_mode

        self.observation_space = gym.spaces.Discrete(self.n_states)
        self.action_space = gym.spaces.Discrete(4)

        self._state = self.start_state
        self._step_count = 0
        self._np_random: np.random.Generator = np.random.default_rng()

    def to_state(self, row: int, col: int) -> int:
        """Convert 2D (row, col) coordinates to 1D state index."""
        return row * self.cols + col

    def to_coord(self, state: int) -> tuple[int, int]:
        """Convert 1D state index to 2D (row, col) coordinates."""
        return divmod(state, self.cols)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Reset the environment to the start state."""
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        self._state = self.start_state
        self._step_count = 0

        info = {
            "row": self.to_coord(self._state)[0],
            "col": self.to_coord(self._state)[1],
            "hit_wall": False,
            "hit_obstacle": False,
            "reached_goal": False,
        }
        return self._state, info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Execute one action transition."""
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; must be in [0, 3]")

        self._step_count += 1
        r, c = self.to_coord(self._state)

        # Compute candidate target coordinate
        if action == ACTION_UP:
            nr, nc = r - 1, c
        elif action == ACTION_DOWN:
            nr, nc = r + 1, c
        elif action == ACTION_LEFT:
            nr, nc = r, c - 1
        elif action == ACTION_RIGHT:
            nr, nc = r, c + 1
        else:
            nr, nc = r, c

        hit_wall = False
        hit_obstacle = False
        reached_goal = False
        terminated = False

        # 1. Boundary wall check: outside bounds
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            hit_wall = True
            next_state = self._state  # remains in the same state
            reward = self.wall_reward
        else:
            candidate_state = self.to_state(nr, nc)
            # 2. Obstacle check
            if candidate_state in self.obstacles:
                hit_obstacle = True
                reward = self.obstacle_reward
                next_state = self._state if self.obstacle_bounce else candidate_state
            # 3. Goal check
            elif candidate_state == self.goal_state:
                reached_goal = True
                next_state = candidate_state
                reward = self.goal_reward
                terminated = True
            # 4. Standard move
            else:
                next_state = candidate_state
                reward = self.step_reward

        self._state = next_state
        truncated = self._step_count >= self.max_episode_steps and not terminated

        info = {
            "row": self.to_coord(self._state)[0],
            "col": self.to_coord(self._state)[1],
            "hit_wall": hit_wall,
            "hit_obstacle": hit_obstacle,
            "reached_goal": reached_goal,
            "step_count": self._step_count,
        }

        if self.render_mode == "human":
            print(self.render_ascii())

        return self._state, reward, terminated, truncated, info

    def render_ascii(self) -> str:
        """Render grid as a formatted ASCII string."""
        lines = []
        for r in range(self.rows):
            row_chars = []
            for c in range(self.cols):
                s = self.to_state(r, c)
                if s == self._state:
                    if s == self.start_state:
                        row_chars.append("A(S)")
                    elif s == self.goal_state:
                        row_chars.append("A(G)")
                    else:
                        row_chars.append(" A ")
                elif s == self.goal_state:
                    row_chars.append(" G ")
                elif s == self.start_state:
                    row_chars.append(" S ")
                elif s in self.obstacles:
                    row_chars.append(" X ")
                else:
                    row_chars.append(f"{s:2d} ")
            lines.append(" ".join(row_chars))
        return "\n".join(lines)

    def render(self) -> str | None:
        """Gymnasium render entry point."""
        if self.render_mode == "ansi":
            return self.render_ascii()
        if self.render_mode == "human":
            print(self.render_ascii())
            return None
        return None
