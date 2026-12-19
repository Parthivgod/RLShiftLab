"""CSV, plot, summary, and self-contained HTML outputs."""

import csv
import re
import sys

import gymnasium as gym
from gymnasium import spaces
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure

from rlshiftlab import ActionSlip, ObservationNoise, Results, StickyActions, Suite

CSV_COLUMNS = [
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
]

NOTICE = (
    "Each curve varies one shift at a time on a frozen policy. "
    "Differences are measured; this report does not establish their causes."
)


class ActionRewardEnv(gym.Env):
    """A short episode whose reward changes when a shift changes actions."""

    def __init__(self):
        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(3, start=1)
        self.steps = 0
        self.offset = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.offset = int(seed or 0) % 2
        return self.offset, {}

    def step(self, action):
        self.steps += 1
        observation = (self.offset + self.steps) % 2
        reward = float(action) + self.steps / 100.0
        return observation, reward, self.steps == 4, False, {}


def _suite():
    return Suite(
        env_fn=ActionRewardEnv,
        shifts=[
            ActionSlip([0.25, 0.75]),
            ObservationNoise([0.4]),
            StickyActions([0.6]),
        ],
        n_episodes=20,
        seed=17,
        success_fn=lambda ep: ep.terminated,
    )


def _results():
    return _suite().evaluate(
        {"toggle": lambda obs: int(obs) + 1, "always-three": lambda obs: 3}
    )


def test_csv_columns_float_precision_and_empty_nominal_fields(tmp_path):
    number = 1.2345678901234567
    row = dict.fromkeys(CSV_COLUMNS)
    row.update(
        policy="plain",
        shift="nominal",
        level=0.0,
        n_episodes=2,
        mean_return=number,
        return_ci_low=number,
        return_ci_high=number,
        mean_length=4.0,
    )
    path = tmp_path / "manual.csv"
    Results(rows=[row], meta={}).to_csv(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == CSV_COLUMNS
        records = list(reader)
    assert len(records) == 1
    assert records[0]["mean_return"] == repr(number)
    assert records[0]["level"] == repr(0.0)
    assert all(records[0][key] == "" for key in CSV_COLUMNS[7:10])
    assert all(records[0][key] == "" for key in CSV_COLUMNS[11:14])


def test_two_stochastic_suite_runs_write_identical_csv_bytes(tmp_path):
    first = _results()
    second = _results()
    one = tmp_path / "one.csv"
    two = tmp_path / "two.csv"
    first.to_csv(one)
    second.to_csv(two)
    assert one.read_bytes() == two.read_bytes()
    assert first.rows == second.rows
    assert len(first.rows) == 2 * (1 + 2 + 1 + 1)
    nominal = next(
        row for row in first.rows if row["policy"] == "toggle" and row["shift"] == "nominal"
    )
    shifted = [
        row
        for row in first.rows
        if row["policy"] == "toggle" and row["shift"] != "nominal"
    ]
    assert any(row["mean_return"] != nominal["mean_return"] for row in shifted)
    assert all(row["success_rate"] == 1.0 for row in first.rows)


def test_plot_has_nominal_point_per_shift_ci_bands_and_writes_png(tmp_path):
    results = _results()
    path = tmp_path / "degradation.png"
    pyplot_was_loaded = "matplotlib.pyplot" in sys.modules
    figure = results.plot(path)
    assert isinstance(figure, Figure)
    assert path.is_file() and path.stat().st_size > 1000
    assert len(figure.axes) == 3
    assert figure.get_size_inches().prod() > 0
    for axis, (shift, levels) in zip(figure.axes, results.meta["shifts"].items()):
        assert shift in axis.get_title().lower().replace(" ", "_")
        assert axis.get_ylabel() == "mean return (95% CI)"
        lines = axis.get_lines()
        assert len(lines) == 2
        assert all(list(line.get_xdata()) == [0, *levels] for line in lines)
        assert len([item for item in axis.collections if isinstance(item, PolyCollection)]) >= 2
        assert axis.get_legend() is not None
    if not pyplot_was_loaded:
        assert "matplotlib.pyplot" not in sys.modules


def test_summary_has_nominal_and_highest_level_for_each_shift():
    summary = _results().summary()
    assert "toggle" in summary
    assert "always-three" in summary
    assert "nominal" in summary.lower()
    assert "action_slip" in summary
    assert "observation_noise" in summary
    assert "sticky_actions" in summary
    assert "0.75" in summary
    assert "0.4" in summary
    assert "0.6" in summary
    assert "0.25" not in summary  # summary reports only the highest slip level


def test_html_embeds_plot_escapes_text_and_has_no_external_resources(tmp_path):
    results = _suite().evaluate({"<b>x</b>": lambda obs: int(obs) + 1})
    results.meta["note"] = "<script>alert(1)</script>"
    path = tmp_path / "report.html"
    results.to_html(path)
    html = path.read_text(encoding="utf-8")
    assert NOTICE in html
    assert "data:image/png;base64," in html
    assert re.search(r"data:image/png;base64,[A-Za-z0-9+/=]{100,}", html)
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "<b>x</b>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html
    assert "http://" not in html and "https://" not in html
    assert "action_slip" in html
    assert "0.75" in html
    assert "0.25" in html  # full table, alongside the highest-level summary
