"""Episode and transition records for frozen-policy evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EpisodeResult:
    """The return, stopping state, and optional metrics of one episode."""

    episode_return: float
    length: int
    terminated: bool
    truncated: bool
    metrics: dict[str, float] = field(default_factory=dict)
    final_info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Transition:
    """One policy-visible step supplied to a custom metric callback."""

    observation: Any
    requested_action: Any
    next_observation: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]
    step_index: int
    episode_seed: int


@dataclass
class EpisodeRecord:
    """An auditable episode keyed by condition and evaluation seed."""

    policy: str
    member: str | None
    shift: str
    level: float
    episode_index: int
    episode_seed: int
    episode: EpisodeResult
    success: bool | None = None


__all__ = ["EpisodeRecord", "EpisodeResult", "Transition"]
