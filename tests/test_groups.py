"""Policy-group evaluation, member spread, and episode-key audit tests."""

from math import sqrt

import gymnasium as gym
import pytest
from gymnasium import spaces

from rlshiftlab import StickyActions, Suite


class TwoStepActionEnv(gym.Env):
    """Two deterministic rewards that expose a fully sticky second action."""

    def __init__(self):
        self.observation_space = spaces.Discrete(3)
        self.action_space = spaces.Discrete(10)
        self.reset_seeds = []
        self.close_calls = 0
        self.steps = 0
        self.bias = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_seeds.append(seed)
        self.steps = 0
        self.bias = int(seed) % 2
        return 0, {}

    def step(self, action):
        self.steps += 1
        return self.steps, float(self.bias + action), self.steps == 2, False, {}

    def close(self):
        self.close_calls += 1


def _policy(offset):
    return lambda observation: int(observation) + offset


def _suite(instances, **kwargs):
    def factory():
        env = TwoStepActionEnv()
        instances.append(env)
        return env

    return Suite(
        factory,
        [StickyActions([1.0])],
        n_episodes=2,
        seed=10,
        success_fn=lambda episode: episode.terminated,
        step_metrics={"steps": lambda transition: True},
        episode_metrics={"twice_return": lambda episode: 2 * episode.episode_return},
        **kwargs,
    )


def test_group_analytic_means_spread_drop_metrics_and_episode_keys():
    instances = []
    result = _suite(instances).evaluate_groups(
        {"duo": {"seed-0": _policy(0), "seed-2": _policy(2)}}
    )

    assert [(row["group"], row["shift"], row["level"]) for row in result.rows] == [
        ("duo", "nominal", 0.0),
        ("duo", "sticky_actions", 1.0),
    ]
    nominal, sticky = result.rows
    assert nominal["n_members"] == sticky["n_members"] == 2
    assert nominal["n_episodes_per_member"] == sticky["n_episodes_per_member"] == 2
    assert nominal["total_episodes"] == sticky["total_episodes"] == 4
    assert nominal["mean_return"] == pytest.approx(4.0)
    assert nominal["member_std"] == pytest.approx(sqrt(8.0))
    assert (nominal["member_min"], nominal["member_max"]) == pytest.approx((2.0, 6.0))
    assert nominal["drop"] is nominal["drop_ci_low"] is nominal["drop_ci_high"] is None
    assert sticky["mean_return"] == pytest.approx(3.0)
    assert sticky["member_std"] == pytest.approx(sqrt(8.0))
    assert (sticky["member_min"], sticky["member_max"]) == pytest.approx((1.0, 5.0))
    assert (sticky["drop"], sticky["drop_ci_low"], sticky["drop_ci_high"]) == pytest.approx(
        (1.0, 1.0, 1.0)
    )
    assert all(row["mean_length"] == 2.0 for row in result.rows)
    assert all(
        (row["success_rate"], row["success_ci_low"], row["success_ci_high"])
        == pytest.approx((1.0, 1.0, 1.0))
        for row in result.rows
    )  # crossed constant-data CI, rather than the single-policy Wilson interval

    assert len(result.member_rows) == 4
    member_nominal = {
        row["member"]: row for row in result.member_rows if row["shift"] == "nominal"
    }
    assert member_nominal["seed-0"]["mean_return"] == pytest.approx(2.0)
    assert member_nominal["seed-2"]["mean_return"] == pytest.approx(6.0)
    assert all(row["group"] == "duo" and "policy" not in row for row in result.member_rows)

    metrics = {(row["metric"], row["shift"]): row for row in result.metric_rows}
    assert len(metrics) == 4
    assert metrics["steps", "nominal"]["mean"] == pytest.approx(2.0)
    assert metrics["steps", "nominal"]["member_std"] == pytest.approx(0.0)
    assert metrics["steps", "nominal"]["ci_low"] == pytest.approx(2.0)
    assert metrics["steps", "nominal"]["ci_high"] == pytest.approx(2.0)
    assert metrics["steps", "sticky_actions"]["drop"] == pytest.approx(0.0)
    assert metrics["twice_return", "nominal"]["mean"] == pytest.approx(8.0)
    assert metrics["twice_return", "nominal"]["drop"] is None
    assert metrics["twice_return", "sticky_actions"]["mean"] == pytest.approx(6.0)
    assert metrics["twice_return", "sticky_actions"]["drop"] == pytest.approx(2.0)

    assert len(result.records) == 8
    assert all(record.policy == "duo" for record in result.records)
    assert {record.member for record in result.records} == {"seed-0", "seed-2"}
    grouped_keys = {}
    for record in result.records:
        grouped_keys.setdefault((record.member, record.shift), []).append(
            (record.episode_index, record.episode_seed)
        )
        assert record.episode.metrics["steps"] == 2.0
        assert record.episode.metrics["twice_return"] == 2 * record.episode.episode_return
        assert record.success is True
    assert all(keys == [(0, 10), (1, 11)] for keys in grouped_keys.values())
    assert result.meta["groups"] == {"duo": ["seed-0", "seed-2"]}
    assert len(instances) == 5  # construction validation plus four member-conditions
    assert instances[0].reset_seeds == []
    assert all(env.reset_seeds == [10, 11] for env in instances[1:])
    assert all(env.close_calls == 1 for env in instances)


def test_unequal_group_sizes_keep_member_weight_and_input_order():
    instances = []
    result = _suite(instances).evaluate_groups(
        {
            "two": {"a": _policy(0), "b": _policy(2)},
            "three": {"x": _policy(1), "y": _policy(2), "z": _policy(3)},
        }
    )

    assert [(row["group"], row["shift"]) for row in result.rows] == [
        ("two", "nominal"),
        ("two", "sticky_actions"),
        ("three", "nominal"),
        ("three", "sticky_actions"),
    ]
    assert result.rows[0]["mean_return"] == pytest.approx(4.0)
    assert result.rows[2]["mean_return"] == pytest.approx(6.0)
    assert result.rows[2]["member_std"] == pytest.approx(2.0)
    assert result.rows[2]["n_members"] == 3
    assert result.rows[2]["total_episodes"] == 6
    assert result.rows[3]["drop"] == pytest.approx(1.0)
    assert len(result.records) == 20
    assert result.meta["groups"] == {"two": ["a", "b"], "three": ["x", "y", "z"]}
    assert len(instances) == 11
    assert all(env.close_calls == 1 for env in instances)


@pytest.mark.parametrize(
    "groups",
    [
        {},
        {"": {"a": _policy(0), "b": _policy(1)}},
        {"one": {"only": _policy(0)}},
        {"duo": {"": _policy(0), "b": _policy(1)}},
        {"duo": {"a": None, "b": _policy(1)}},
        {"duo": [_policy(0), _policy(1)]},
    ],
)
def test_group_input_validation_precedes_all_evaluation(groups):
    instances = []
    suite = _suite(instances)
    with pytest.raises((TypeError, ValueError)):
        suite.evaluate_groups(groups)
    assert len(instances) == 1  # Suite construction-only validation environment
    assert instances[0].reset_seeds == []
    assert instances[0].close_calls == 1
