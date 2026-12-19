"""Stable CSV schemas for v0.2 evaluation and audit exports."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any

from rlshiftlab.records import EpisodeRecord
from rlshiftlab.results import CSV_COLUMNS

METRIC_COLUMNS = (
    "policy", "metric", "shift", "level", "n_episodes", "mean", "ci_low", "ci_high",
    "drop", "drop_ci_low", "drop_ci_high",
)

GROUP_COLUMNS = (
    "group", "shift", "level", "n_members", "n_episodes_per_member", "total_episodes",
    "mean_return", "return_ci_low", "return_ci_high", "member_std", "member_min",
    "member_max", "drop", "drop_ci_low", "drop_ci_high", "mean_length",
    "success_rate", "success_ci_low", "success_ci_high",
)

GROUP_METRIC_COLUMNS = (
    "group", "metric", "shift", "level", "n_members", "n_episodes_per_member",
    "total_episodes", "mean", "ci_low", "ci_high", "member_std", "member_min",
    "member_max", "drop", "drop_ci_low", "drop_ci_high",
)

MEMBER_COLUMNS = ("group", "member", *CSV_COLUMNS[1:])

EPISODE_COLUMNS = (
    "policy", "member", "shift", "level", "episode_index", "episode_seed",
    "episode_return", "length", "terminated", "truncated", "success",
)

COMPARISON_COLUMNS = (
    "left", "right", "shift", "level", "metric", "n_episodes", "n_members_left",
    "n_members_right", "method", "mean_diff", "ci_low", "ci_high",
)


def write_rows(
    path: str | PathLike[str], rows: Sequence[dict[str, Any]], columns: Sequence[str]
) -> None:
    """Write one deterministic UTF-8 CSV with a fixed field order."""
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: (
                        "" if row.get(column) is None else repr(row[column])
                        if isinstance(row[column], float)
                        else row[column]
                    )
                    for column in columns
                }
            )


def episode_columns(meta: dict[str, Any]) -> tuple[str, ...]:
    """Append custom metric names in their configured order."""
    names = [*meta.get("step_metrics", ()), *meta.get("episode_metrics", ())]
    return (*EPISODE_COLUMNS, *(f"metric:{name}" for name in names))


def episode_rows(records: Sequence[EpisodeRecord], meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert episode records to scalar audit rows without Gym info or observations."""
    names = [*meta.get("step_metrics", ()), *meta.get("episode_metrics", ())]
    rows = []
    for record in records:
        episode = record.episode
        row = {
            "policy": record.policy,
            "member": record.member,
            "shift": record.shift,
            "level": record.level,
            "episode_index": record.episode_index,
            "episode_seed": record.episode_seed,
            "episode_return": episode.episode_return,
            "length": episode.length,
            "terminated": episode.terminated,
            "truncated": episode.truncated,
            "success": record.success,
        }
        row.update({f"metric:{name}": episode.metrics[name] for name in names})
        rows.append(row)
    return rows


__all__ = [
    "COMPARISON_COLUMNS", "EPISODE_COLUMNS", "GROUP_COLUMNS", "GROUP_METRIC_COLUMNS",
    "MEMBER_COLUMNS", "METRIC_COLUMNS", "episode_columns", "episode_rows", "write_rows",
]
