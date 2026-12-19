"""Observation and action shifts for frozen-policy evaluation."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np


def _level(value: float, name: str, probability: bool = False) -> float:
    try:
        level = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} level must be a finite number greater than 0") from exc
    if not np.isfinite(level) or level <= 0:
        raise ValueError(f"{name} level must be a finite number greater than 0")
    if probability and level > 1:
        raise ValueError(f"{name} probability level must be at most 1")
    return level


def _levels(values: Sequence[float], name: str, probability: bool = False) -> list[float]:
    levels = sorted({_level(value, name, probability) for value in values})
    if not levels:
        raise ValueError(f"{name} requires at least one level")
    return levels


def _check_action_space(space: gym.Space[Any], name: str) -> None:
    if isinstance(space, gym.spaces.Discrete):
        return
    if isinstance(space, gym.spaces.Box) and (
        np.all(np.isfinite(space.low)) and np.all(np.isfinite(space.high))
    ):
        return
    raise TypeError(f"{name} does not support action space {space!r}; expected Discrete or finite Box")


def _generator(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])


class _ShiftWrapper(gym.Wrapper):
    """Base wrapper with one reproducible random stream per seeded episode."""

    def __init__(self, env: gym.Env, level: float, name: str) -> None:
        super().__init__(env)
        self.level = level
        self._name = name
        self._rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self._rng = _generator(seed, self._name)
        return self.env.reset(seed=seed, options=options)


class _ObservationNoiseWrapper(_ShiftWrapper):
    def _corrupt(self, observation: Any) -> Any:
        space = self.observation_space
        if isinstance(space, gym.spaces.Box):
            noise = self._rng.normal(0.0, self.level, size=space.shape)
            return (np.asarray(observation) + noise).astype(space.dtype)
        if isinstance(space, gym.spaces.Discrete):
            replace = self._rng.random() < self.level
            candidate = int(space.start + self._rng.integers(space.n))
            return candidate if replace else observation
        raise AssertionError("observation space was validated by ObservationNoise.wrap")

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        observation, info = super().reset(seed=seed, options=options)
        return self._corrupt(observation), info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._corrupt(observation), reward, terminated, truncated, info


class _ActionSlipWrapper(_ShiftWrapper):
    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        space = self.action_space
        slip = self._rng.random() < self.level
        if isinstance(space, gym.spaces.Discrete):
            candidate = int(space.start + self._rng.integers(space.n))
        elif isinstance(space, gym.spaces.Box):
            candidate = self._rng.uniform(space.low, space.high).astype(space.dtype)
        else:
            raise TypeError(f"{self._name} does not support action space {space!r}")
        return self.env.step(candidate if slip else action)


class _StickyActionsWrapper(_ShiftWrapper):
    def __init__(self, env: gym.Env, level: float, name: str) -> None:
        super().__init__(env, level, name)
        self._previous_action: Any = None
        self._has_previous = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self._previous_action = None
        self._has_previous = False
        return super().reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        sticky = self._rng.random() < self.level
        executed = self._previous_action if sticky and self._has_previous else action
        if isinstance(self.action_space, gym.spaces.Box):
            # Keep a separate copy because environments can mutate action arrays.
            self._previous_action = np.array(executed, copy=True)
            executed = np.array(executed, copy=True)
        else:
            self._previous_action = executed
        self._has_previous = True
        return self.env.step(executed)


class ObservationNoise:
    """Add Box noise or randomly replace Discrete observations."""

    name = "observation_noise"

    def __init__(self, levels: Sequence[float]) -> None:
        self.levels = _levels(levels, self.name)

    def wrap(self, env: gym.Env, level: float) -> gym.Wrapper:
        """Wrap an environment at a positive observation-noise level."""
        space = env.observation_space
        if not isinstance(space, (gym.spaces.Box, gym.spaces.Discrete)):
            raise TypeError(f"{self.name} does not support observation space {space!r}; expected Box or Discrete")
        validated = _level(level, self.name, isinstance(space, gym.spaces.Discrete))
        return _ObservationNoiseWrapper(env, validated, self.name)


class ActionSlip:
    """Randomly replace actions with samples from the action space."""

    name = "action_slip"

    def __init__(self, levels: Sequence[float]) -> None:
        self.levels = _levels(levels, self.name, probability=True)

    def wrap(self, env: gym.Env, level: float) -> gym.Wrapper:
        """Wrap an environment at a positive action-slip probability."""
        _check_action_space(env.action_space, self.name)
        return _ActionSlipWrapper(env, _level(level, self.name, probability=True), self.name)


class StickyActions:
    """Repeat the previous executed action with a given probability."""

    name = "sticky_actions"

    def __init__(self, levels: Sequence[float]) -> None:
        self.levels = _levels(levels, self.name, probability=True)

    def wrap(self, env: gym.Env, level: float) -> gym.Wrapper:
        """Wrap an environment at a positive sticky-action probability."""
        _check_action_space(env.action_space, self.name)
        return _StickyActionsWrapper(env, _level(level, self.name, probability=True), self.name)


__all__ = ["ActionSlip", "ObservationNoise", "StickyActions"]
