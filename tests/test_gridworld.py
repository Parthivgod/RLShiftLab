"""Tests for rlshiftlab.envs.GridWorldEnv."""

from __future__ import annotations

import gymnasium as gym
import pytest

from rlshiftlab.envs.gridworld import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    DEFAULT_OBSTACLES,
    GridWorldEnv,
)


def test_default_initialization() -> None:
    env = GridWorldEnv()
    assert env.rows == 5
    assert env.cols == 5
    assert env.n_states == 25
    assert env.start_state == 20
    assert env.goal_state == 4
    assert env.obstacles == DEFAULT_OBSTACLES
    assert isinstance(env.observation_space, gym.spaces.Discrete)
    assert env.observation_space.n == 25
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 4


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="rows and cols must be >= 2"):
        GridWorldEnv(rows=1, cols=5)
    with pytest.raises(ValueError, match="start_state"):
        GridWorldEnv(start_state=30)
    with pytest.raises(ValueError, match="goal_state"):
        GridWorldEnv(goal_state=-1)
    with pytest.raises(ValueError, match="distinct"):
        GridWorldEnv(start_state=4, goal_state=4)
    with pytest.raises(ValueError, match="cannot be an obstacle"):
        GridWorldEnv(start_state=6, obstacles=[6, 11])
    with pytest.raises(ValueError, match="cannot be an obstacle"):
        GridWorldEnv(goal_state=11, obstacles=[6, 11])


def test_coordinate_conversion() -> None:
    env = GridWorldEnv(rows=5, cols=5)
    assert env.to_state(0, 0) == 0
    assert env.to_state(4, 4) == 24
    assert env.to_state(1, 1) == 6
    assert env.to_coord(0) == (0, 0)
    assert env.to_coord(24) == (4, 4)
    assert env.to_coord(6) == (1, 1)


def test_boundary_wall_collision() -> None:
    # At start state S20 (row 4, col 0): moving DOWN or LEFT hits boundary wall
    env = GridWorldEnv(start_state=20, wall_reward=-10.0)
    obs, _ = env.reset(seed=42)
    assert obs == 20

    # Move LEFT into wall
    next_obs, reward, terminated, _truncated, info = env.step(ACTION_LEFT)
    assert next_obs == 20
    assert reward == -10.0
    assert info["hit_wall"] is True
    assert not terminated

    # Move DOWN into wall
    next_obs, reward, terminated, _truncated, info = env.step(ACTION_DOWN)
    assert next_obs == 20
    assert reward == -10.0
    assert info["hit_wall"] is True

    # Move UP to S15 (valid move inside grid)
    next_obs, reward, terminated, _truncated, info = env.step(ACTION_UP)
    assert next_obs == 15
    assert reward == -1.0
    assert not terminated


def test_obstacle_collision_with_bounce() -> None:
    # State 1 (row 0, col 1): moving DOWN moves toward S6 (row 1, col 1, obstacle)
    env = GridWorldEnv(start_state=1, obstacle_reward=-10.0, obstacle_bounce=True)
    obs, _ = env.reset(seed=0)
    assert obs == 1

    next_obs, reward, terminated, _truncated, info = env.step(ACTION_DOWN)
    assert next_obs == 1  # bounces back to previous state
    assert reward == -10.0
    assert info["hit_obstacle"] is True
    assert not terminated


def test_goal_termination() -> None:
    # State 3 (row 0, col 3): moving RIGHT reaches Goal S4 (row 0, col 4)
    env = GridWorldEnv(start_state=3, goal_state=4, goal_reward=10.0)
    env.reset(seed=0)

    next_obs, reward, terminated, truncated, info = env.step(ACTION_RIGHT)
    assert next_obs == 4
    assert reward == 10.0
    assert terminated is True
    assert not truncated
    assert info["reached_goal"] is True


def test_step_penalty_and_truncation() -> None:
    # Max steps = 2
    env = GridWorldEnv(start_state=0, max_episode_steps=2, step_reward=-1.0)
    env.reset(seed=0)

    # Step 1: move RIGHT to S1
    s1, r1, term1, trunc1, _ = env.step(ACTION_RIGHT)
    assert s1 == 1
    assert r1 == -1.0
    assert not term1
    assert not trunc1

    # Step 2: move RIGHT to S2
    s2, r2, term2, trunc2, _ = env.step(ACTION_RIGHT)
    assert s2 == 2
    assert r2 == -1.0
    assert not term2
    assert trunc2 is True


def test_ascii_render() -> None:
    env = GridWorldEnv(render_mode="ansi")
    env.reset(seed=0)
    text = env.render()
    assert isinstance(text, str)
    assert "A(S)" in text
    assert " G " in text
    assert " X " in text
