"""Independent checks of new CSV, figure, and standalone HTML contracts."""

import base64
import csv
import re

import gymnasium as gym
import pytest
from gymnasium import spaces
from matplotlib.figure import Figure

from rlshiftlab import ActionSlip, Suite

METRIC_HEADER = (
    "policy,metric,shift,level,n_episodes,mean,ci_low,ci_high,drop,drop_ci_low,drop_ci_high"
)
GROUP_HEADER = (
    "group,shift,level,n_members,n_episodes_per_member,total_episodes,mean_return,"
    "return_ci_low,return_ci_high,member_std,member_min,member_max,drop,drop_ci_low,"
    "drop_ci_high,mean_length,success_rate,success_ci_low,success_ci_high"
)
GROUP_METRIC_HEADER = (
    "group,metric,shift,level,n_members,n_episodes_per_member,total_episodes,mean,"
    "ci_low,ci_high,member_std,member_min,member_max,drop,drop_ci_low,drop_ci_high"
)
MEMBER_HEADER = (
    "group,member,shift,level,n_episodes,mean_return,return_ci_low,return_ci_high,"
    "drop,drop_ci_low,drop_ci_high,mean_length,success_rate,success_ci_low,success_ci_high"
)
EPISODE_HEADER = (
    "policy,member,shift,level,episode_index,episode_seed,episode_return,length,"
    "terminated,truncated,success,metric:cost<unsafe>,metric:ended"
)
COMPARISON_HEADER = (
    "left,right,shift,level,metric,n_episodes,n_members_left,n_members_right,"
    "method,mean_diff,ci_low,ci_high"
)


class AuditEnv(gym.Env):
    """One-step policy-dependent reward with paired evaluation seed variation."""

    def __init__(self):
        self.observation_space = spaces.Discrete(3)
        self.action_space = spaces.Discrete(3)
        self.seed_bias = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seed_bias = int(seed) % 3
        return self.seed_bias, {}

    def step(self, action):
        reward = float(self.seed_bias + action)
        return self.seed_bias, reward, True, False, {
            "cost": float(action == 0),
            "payload": {"secret": "must not enter scalar CSV"},
        }


def _suite():
    return Suite(
        AuditEnv,
        [ActionSlip([0.4])],
        n_episodes=6,
        seed=13,
        success_fn=lambda episode: episode.terminated,
        step_metrics={"cost<unsafe>": lambda transition: transition.info["cost"]},
        episode_metrics={"ended": lambda episode: episode.terminated},
    )


@pytest.fixture(scope="module")
def single_results():
    return _suite().evaluate({"P<em>": lambda observation: 0, "Q&": lambda observation: 2})


@pytest.fixture(scope="module")
def group_results():
    return _suite().evaluate_groups(
        {
            "A<em>": {"train0": lambda observation: 0, "train1": lambda observation: 1},
            "B&": {"train2": lambda observation: 1, "train3": lambda observation: 2},
        }
    )


def _header(path):
    return path.read_text(encoding="utf-8").splitlines()[0]


def test_new_csv_headers_and_raw_episode_scalar_audit(tmp_path, single_results, group_results):
    targets = {
        "metrics.csv": (single_results.to_metrics_csv, METRIC_HEADER),
        "group.csv": (group_results.to_csv, GROUP_HEADER),
        "members.csv": (group_results.to_member_csv, MEMBER_HEADER),
        "group_metrics.csv": (group_results.to_metrics_csv, GROUP_METRIC_HEADER),
        "single_episodes.csv": (single_results.to_episode_csv, EPISODE_HEADER),
        "group_episodes.csv": (group_results.to_episode_csv, EPISODE_HEADER),
        "single_comparison.csv": (
            single_results.compare("P<em>", "Q&").to_csv,
            COMPARISON_HEADER,
        ),
        "group_comparison.csv": (
            group_results.compare("A<em>", "B&").to_csv,
            COMPARISON_HEADER,
        ),
    }
    for filename, (write, expected_header) in targets.items():
        path = tmp_path / filename
        write(path)
        assert _header(path) == expected_header
        assert path.read_bytes().endswith(b"\n")

    with (tmp_path / "group_episodes.csv").open(newline="", encoding="utf-8") as handle:
        episode_rows = list(csv.DictReader(handle))
    assert len(episode_rows) == 2 * 2 * 2 * 6
    assert {row["episode_seed"] for row in episode_rows} == {str(i) for i in range(13, 19)}
    assert {row["member"] for row in episode_rows} == {"train0", "train1", "train2", "train3"}
    assert all("secret" not in str(row) for row in episode_rows)
    assert all(row["metric:ended"] == "1.0" for row in episode_rows)
    with (tmp_path / "group.csv").open(newline="", encoding="utf-8") as handle:
        aggregate_rows = list(csv.DictReader(handle))
    assert all(row["drop"] == "" for row in aggregate_rows if row["shift"] == "nominal")

    with (tmp_path / "single_comparison.csv").open(newline="", encoding="utf-8") as handle:
        comparison_rows = list(csv.DictReader(handle))
    assert all(row["n_members_left"] == row["n_members_right"] == "" for row in comparison_rows)
    assert all(row["method"] == "paired_episode_bootstrap" for row in comparison_rows)


def test_group_and_comparison_csv_repeated_runs_are_byte_identical(tmp_path):
    first = _suite().evaluate_groups(
        {"A": {"a0": lambda obs: 0, "a1": lambda obs: 1}, "B": {"b0": lambda obs: 1, "b1": lambda obs: 2}}
    )
    second = _suite().evaluate_groups(
        {"A": {"a0": lambda obs: 0, "a1": lambda obs: 1}, "B": {"b0": lambda obs: 1, "b1": lambda obs: 2}}
    )
    for name, write_first, write_second in [
        ("aggregate", first.to_csv, second.to_csv),
        ("member", first.to_member_csv, second.to_member_csv),
        ("metric", first.to_metrics_csv, second.to_metrics_csv),
        ("episode", first.to_episode_csv, second.to_episode_csv),
        ("comparison", first.compare("A", "B").to_csv, second.compare("A", "B").to_csv),
    ]:
        one, two = tmp_path / f"{name}-one.csv", tmp_path / f"{name}-two.csv"
        write_first(one)
        write_second(two)
        assert one.read_bytes() == two.read_bytes()


def test_group_plot_bands_are_labeled_ci_versus_descriptive_sd(tmp_path, group_results):
    ci_path, sd_path = tmp_path / "ci.png", tmp_path / "sd.png"
    ci_figure = group_results.plot(ci_path, metric="return", band="ci")
    sd_figure = group_results.plot(sd_path, metric="return", band="std")
    custom_figure = group_results.plot(metric="cost<unsafe>", band="std")
    assert all(isinstance(figure, Figure) for figure in (ci_figure, sd_figure, custom_figure))
    assert ci_path.stat().st_size > 1000 and sd_path.stat().st_size > 1000
    assert "CI" in ci_figure.axes[0].get_ylabel()
    assert "SD" in sd_figure.axes[0].get_ylabel()
    assert "cost<unsafe>" in custom_figure.axes[0].get_ylabel()
    for figure in (ci_figure, sd_figure, custom_figure):
        assert all(list(line.get_xdata()) == [0.0, 0.4] for line in figure.axes[0].get_lines())
        assert len(figure.axes[0].collections) >= 2


def test_comparison_plot_and_summary_mark_zero_and_sign(tmp_path, group_results):
    compared = group_results.compare("A<em>", "B&", metric="cost<unsafe>")
    path = tmp_path / "contrast.png"
    figure = compared.plot(path)
    assert isinstance(figure, Figure)
    assert path.stat().st_size > 1000
    axis = figure.axes[0]
    assert any(all(value == 0 for value in line.get_ydata()) for line in axis.get_lines())
    assert any(list(line.get_xdata()) == [0.0, 0.4] for line in axis.get_lines())
    assert "A<em> - B&" in axis.get_ylabel()
    assert "cost<unsafe>" in axis.get_ylabel()
    assert "higher measured value" in compared.summary()


def test_html_is_self_contained_escaped_and_explicit_about_inference(
    tmp_path, single_results, group_results
):
    group_results.meta["note"] = '<script>alert("x")</script>'
    compared = group_results.compare("A<em>", "B&", metric="cost<unsafe>")
    paths = {
        "single.html": lambda path: single_results.to_html(
            path, comparisons=[single_results.compare("P<em>", "Q&")]
        ),
        "group.html": lambda path: group_results.to_html(path, comparisons=[compared]),
        "comparison.html": compared.to_html,
    }
    for filename, write in paths.items():
        path = tmp_path / filename
        write(path)
        html = path.read_text(encoding="utf-8")
        assert "data:image/png;base64," in html
        match = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)
        assert match is not None
        assert base64.b64decode(match.group(1)).startswith(b"\x89PNG\r\n\x1a\n")
        assert "<script" not in html and "<link" not in html
        assert "http://" not in html and "https://" not in html
        assert "pointwise" in html.lower()
        assert "cause" in html.lower()
        assert "<em>" not in html and "&lt;em&gt;" in html
    group_html = (tmp_path / "group.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;" in group_html
    assert "member" in group_html.lower() and "SD" in group_html
    assert "episode" in group_html.lower()
    assert "A&lt;em&gt; - B&amp;" in group_html
    comparison_html = (tmp_path / "comparison.html").read_text(encoding="utf-8")
    assert "A&lt;em&gt; - B&amp;" in comparison_html
    assert "zero" in comparison_html.lower()
    assert "not always better" in comparison_html
