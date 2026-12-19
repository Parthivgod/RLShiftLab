"""Evaluation records, summaries, CSV output, and degradation plots."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from math import ceil
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rlshiftlab.records import EpisodeRecord

if TYPE_CHECKING:
    from rlshiftlab.comparisons import ComparisonResults

CSV_COLUMNS = (
    "policy",
    "shift",
    "level",
    "n_episodes",
    "mean_return",
    "return_ci_low",
    "return_ci_high",
    "drop",
    "drop_ci_low",
    "drop_ci_high",
    "mean_length",
    "success_rate",
    "success_ci_low",
    "success_ci_high",
)


@dataclass
class Results:
    """Rows of evaluated conditions and metadata for later presentation."""

    rows: list[dict[str, Any]]
    meta: dict[str, Any]
    records: list[EpisodeRecord] = field(default_factory=list)
    metric_rows: list[dict[str, Any]] = field(default_factory=list)

    def to_csv(self, path: str | PathLike[str]) -> None:
        """Write tidy, deterministic results with the public column order."""
        with Path(path).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in self.rows:
                writer.writerow(
                    {
                        column: (
                            "" if row.get(column) is None else repr(row[column])
                            if isinstance(row[column], float)
                            else row[column]
                        )
                        for column in CSV_COLUMNS
                    }
                )

    def to_episode_csv(self, path: str | PathLike[str]) -> None:
        """Write one scalar audit row per evaluation episode."""
        from rlshiftlab.exports import episode_columns, episode_rows, write_rows

        write_rows(path, episode_rows(self.records, self.meta), episode_columns(self.meta))

    def to_metrics_csv(self, path: str | PathLike[str]) -> None:
        """Write custom metric summaries in a separate long-form CSV."""
        from rlshiftlab.exports import METRIC_COLUMNS, write_rows

        write_rows(path, self.metric_rows, METRIC_COLUMNS)

    def summary(self) -> str:
        """Summarize nominal returns and the strongest level of each shift."""
        headings = ("policy", "shift", "level", "mean return", "drop (95% CI)", "nominal mean")
        lines = []
        policies = self.meta.get("policies") or list(dict.fromkeys(row["policy"] for row in self.rows))
        shifts = self.meta.get("shifts") or {
            name: [] for name in dict.fromkeys(row["shift"] for row in self.rows if row["shift"] != "nominal")
        }
        for policy in policies:
            nominal = next(
                (row for row in self.rows if row["policy"] == policy and row["shift"] == "nominal"),
                None,
            )
            if nominal is None:
                continue
            nominal_mean = float(nominal["mean_return"])
            for shift in shifts:
                matching = [
                    row for row in self.rows if row["policy"] == policy and row["shift"] == shift
                ]
                if not matching:
                    continue
                strongest = max(matching, key=lambda row: float(row["level"]))
                drop_text = (
                    f"{float(strongest['drop']):.3f} "
                    f"[{float(strongest['drop_ci_low']):.3f}, "
                    f"{float(strongest['drop_ci_high']):.3f}]"
                )
                lines.append(
                    (
                        str(policy),
                        str(shift),
                        f"{float(strongest['level']):g}",
                        f"{float(strongest['mean_return']):.3f}",
                        drop_text,
                        f"{nominal_mean:.3f}",
                    )
                )
        widths = [
            max([len(heading), *(len(line[index]) for line in lines)])
            for index, heading in enumerate(headings)
        ]
        header = "  ".join(heading.ljust(widths[index]) for index, heading in enumerate(headings))
        rule = "  ".join("-" * width for width in widths)
        body = ["  ".join(value.ljust(widths[index]) for index, value in enumerate(line)) for line in lines]
        return "\n".join([header, rule, *body])

    def plot(
        self, path: str | PathLike[str] | None = None, *, metric: str = "return"
    ) -> Figure:
        """Plot mean returns or a custom metric against each shift level."""
        if metric == "return":
            plot_rows = self.rows
            mean_key, low_key, high_key = "mean_return", "return_ci_low", "return_ci_high"
            y_label = "mean return (95% CI)"
        else:
            configured = [
                *self.meta.get("step_metrics", ()), *self.meta.get("episode_metrics", ())
            ]
            if metric not in configured:
                raise ValueError(f"custom metric {metric!r} is not configured")
            plot_rows = [row for row in self.metric_rows if row["metric"] == metric]
            mean_key, low_key, high_key = "mean", "ci_low", "ci_high"
            y_label = f"mean {metric} (95% CI)"
        shifts = list(
            self.meta.get("shifts")
            or dict.fromkeys(row["shift"] for row in self.rows if row["shift"] != "nominal")
        )
        if not shifts:
            raise ValueError("results contain no shifted conditions to plot")
        policies = self.meta.get("policies") or list(dict.fromkeys(row["policy"] for row in self.rows))
        columns = min(3, len(shifts))
        rows = ceil(len(shifts) / columns)
        figure = Figure(figsize=(5.5 * columns, 4 * rows))
        FigureCanvasAgg(figure)
        for index, shift in enumerate(shifts, start=1):
            axis = figure.add_subplot(rows, columns, index)
            for policy in policies:
                nominal = next(
                    (
                        row for row in plot_rows if row["policy"] == policy and row["shift"] == "nominal"
                    ),
                    None,
                )
                shifted = sorted(
                    (row for row in plot_rows if row["policy"] == policy and row["shift"] == shift),
                    key=lambda row: float(row["level"]),
                )
                if nominal is None or not shifted:
                    continue
                points = [nominal, *shifted]
                x = [float(point["level"]) for point in points]
                means = [float(point[mean_key]) for point in points]
                lows = [float(point[low_key]) for point in points]
                highs = [float(point[high_key]) for point in points]
                line = axis.plot(x, means, marker="o", label=str(policy))[0]
                axis.fill_between(x, lows, highs, color=line.get_color(), alpha=0.18)
            axis.set_title(shift.replace("_", " "))
            axis.set_xlabel("shift strength")
            axis.set_ylabel(y_label)
            axis.grid(alpha=0.2)
            axis.legend()
        figure.tight_layout()
        if path is not None:
            figure.savefig(path, dpi=150)
        return figure

    def to_html(
        self, path: str | PathLike[str], *, comparisons: Any = None
    ) -> None:
        """Write a standalone HTML report containing this result set."""
        from rlshiftlab.report import write_html

        if comparisons is None:
            write_html(self, path)
        else:
            write_html(self, path, comparisons=comparisons)

    def compare(
        self, left: str, right: str, metric: str = "return"
    ) -> ComparisonResults:
        """Compare two policies on matched evaluation episode keys."""
        from rlshiftlab.comparisons import compare_results

        return compare_results(self, left, right, metric=metric, grouped=False)
