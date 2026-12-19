"""Strict, seed-paired direct comparisons of frozen policies and groups."""

from dataclasses import replace

import gymnasium as gym
import pytest
from gymnasium import spaces

from rlshiftlab import ObservationNoise, Suite
from rlshiftlab.results import Results


class OneStepSeedEnv(gym.Env):
    """A common seed effect plus the chosen action, with one terminal step."""

    def __init__(self):
        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(4)
        self.bias = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.bias = int(seed) % 2
        return 0, {}

    def step(self, action):
        return 0, float(self.bias + action), True, False, {}


def _policy(action):
    return lambda observation: action


def _suite(*, success=True):
    return Suite(
        OneStepSeedEnv,
        [ObservationNoise([0.5])],
        n_episodes=4,
        seed=10,
        success_fn=(lambda episode: episode.episode_return >= 2) if success else None,
        step_metrics={"step_reward": lambda transition: transition.reward},
        episode_metrics={"return_copy": lambda episode: episode.episode_return},
    )


@pytest.fixture(scope="module")
def singles():
    return _suite().evaluate({"A": _policy(1), "B": _policy(0)})


@pytest.fixture(scope="module")
def groups():
    return _suite().evaluate_groups(
        {
            "A": {"seed-0": _policy(0), "seed-1": _policy(2)},
            "B": {"seed-0": _policy(0), "seed-1": _policy(2)},
            "C": {"seed-2": _policy(1), "seed-3": _policy(2), "seed-4": _policy(3)},
        }
    )


def _by_condition(comparison):
    return {(row["shift"], row["level"]): row for row in comparison.rows}


def test_single_comparison_pairs_seed_effect_and_covers_all_metrics(singles):
    compared = singles.compare("A", "B")
    assert len(compared.rows) == 2  # nominal plus observation noise
    assert set(_by_condition(compared)) == {("nominal", 0.0), ("observation_noise", 0.5)}
    assert all(
        (row["left"], row["right"], row["metric"], row["n_episodes"])
        == ("A", "B", "return", 4)
        for row in compared.rows
    )
    assert all(row["n_members_left"] is None and row["n_members_right"] is None for row in compared.rows)
    assert all("paired" in row["method"].lower() for row in compared.rows)
    assert all(
        (row["mean_diff"], row["ci_low"], row["ci_high"])
        == pytest.approx((1.0, 1.0, 1.0))
        for row in compared.rows
    )

    for metric, expected in (("length", 0.0), ("step_reward", 1.0), ("return_copy", 1.0)):
        rows = singles.compare("A", "B", metric=metric).rows
        assert len(rows) == 2
        assert all(row["mean_diff"] == pytest.approx(expected) for row in rows)
        assert all(row["ci_low"] == pytest.approx(expected) for row in rows)
        assert all(row["ci_high"] == pytest.approx(expected) for row in rows)

    success_rows = singles.compare("A", "B", metric="success").rows
    assert all(row["mean_diff"] == pytest.approx(0.5) for row in success_rows)
    assert all(0.0 <= row["ci_low"] <= row["ci_high"] <= 1.0 for row in success_rows)


def test_comparison_is_deterministic_and_reverse_order_flips_exact_bounds(singles):
    first = singles.compare("A", "B")
    repeat = singles.compare("A", "B")
    reverse = singles.compare("B", "A")
    assert first.rows == repeat.rows
    for forward, backward in zip(first.rows, reverse.rows):
        assert forward["shift"] == backward["shift"]
        assert forward["level"] == backward["level"]
        assert backward["mean_diff"] == -forward["mean_diff"]
        assert backward["ci_low"] == -forward["ci_high"]
        assert backward["ci_high"] == -forward["ci_low"]


def test_group_contrast_resamples_same_named_members_independently(groups):
    comparison = groups.compare("A", "B")
    reverse = groups.compare("B", "A")
    assert len(comparison.rows) == 2
    for row, backward in zip(comparison.rows, reverse.rows):
        assert row["mean_diff"] == pytest.approx(0.0)
        assert row["ci_low"] < 0 < row["ci_high"]
        assert row["n_members_left"] == row["n_members_right"] == 2
        assert row["n_episodes"] == 4
        assert "crossed" in row["method"].lower()
        assert backward["mean_diff"] == -row["mean_diff"]
        assert backward["ci_low"] == -row["ci_high"]
        assert backward["ci_high"] == -row["ci_low"]
    # A and B have equal member IDs and matrices. Their member draws are
    # independent by design; the common evaluation-seed effect cancels.
    assert groups.compare("A", "C").rows[0]["n_members_right"] == 3


@pytest.mark.parametrize(
    ("left", "right", "metric"),
    [
        ("A", "A", "return"),
        ("A", "missing", "return"),
        ("missing", "B", "return"),
        ("A", "B", "missing_metric"),
    ],
)
def test_rejects_invalid_entities_and_metrics(singles, groups, left, right, metric):
    with pytest.raises((TypeError, ValueError, KeyError)):
        singles.compare(left, right, metric)
    with pytest.raises((TypeError, ValueError, KeyError)):
        groups.compare(left, right, metric)


def test_success_requires_a_configured_callback():
    results = _suite(success=False).evaluate({"A": _policy(1), "B": _policy(0)})
    with pytest.raises((TypeError, ValueError), match="success"):
        results.compare("A", "B", metric="success")


def test_manual_results_without_raw_records_cannot_compare(singles):
    aggregate_only = Results(rows=singles.rows, meta=singles.meta)
    with pytest.raises((TypeError, ValueError), match="record|episode"):
        aggregate_only.compare("A", "B")


def test_record_order_does_not_define_episode_pairing(singles, groups):
    reordered_single = replace(singles, records=list(reversed(singles.records)))
    reordered_group = replace(groups, records=list(reversed(groups.records)))
    assert reordered_single.compare("A", "B").rows == singles.compare("A", "B").rows
    assert reordered_group.compare("A", "B").rows == groups.compare("A", "B").rows


@pytest.mark.parametrize(
    "tamper",
    [
        lambda records: records[1:],  # missing one A nominal episode
        lambda records: [*records, records[0]],  # duplicate episode key
        lambda records: [replace(records[0], episode_index=4), *records[1:]],
        lambda records: [replace(records[0], episode_index=-1), *records[1:]],
        lambda records: [replace(records[0], episode_seed=99), *records[1:]],
        lambda records: [*records, replace(records[0], shift="unexpected", level=0.3)],
        lambda records: [
            replace(records[0], episode_index=4, episode_seed=14), *records
        ],  # extra episode key
        lambda records: [
            record for record in records if not (record.policy == "A" and record.shift == "nominal")
        ],  # missing whole condition on one side
        lambda records: [
            record for record in records if not (record.shift == "nominal" and record.episode_seed == 10)
        ],  # both sides omit the same expected evaluation seed
    ],
)
def test_single_comparison_rejects_incomplete_or_corrupt_key_grids(singles, tamper):
    damaged = replace(singles, records=tamper(singles.records))
    with pytest.raises((TypeError, ValueError), match="episode|key|condition|record|seed"):
        damaged.compare("A", "B")


@pytest.mark.parametrize(
    "tamper",
    [
        lambda records: [
            record for record in records
            if not (
                record.policy == "A" and record.member == "seed-0"
                and record.shift == "nominal" and record.episode_seed == 10
            )
        ],
        lambda records: [*records, records[0]],
        lambda records: [replace(records[0], episode_index=-1), *records[1:]],
        lambda records: [replace(records[0], episode_seed=99), *records[1:]],
        lambda records: [*records, replace(records[0], shift="unexpected", level=0.3)],
        lambda records: [
            record for record in records
            if not (record.policy == "A" and record.shift == "nominal")
        ],
        lambda records: [
            record for record in records
            if not (record.shift == "nominal" and record.episode_seed == 10)
        ],
    ],
)
def test_group_comparison_rejects_missing_member_or_corrupt_key_grids(groups, tamper):
    damaged = replace(groups, records=tamper(groups.records))
    with pytest.raises((TypeError, ValueError), match="episode|key|condition|record|seed|member"):
        damaged.compare("A", "B")
