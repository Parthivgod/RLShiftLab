"""Paired episode execution and Suite orchestration."""

import zlib

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from rlshiftlab import ActionSlip, ObservationNoise, StickyActions, Suite
from rlshiftlab.runner import run_episodes
from rlshiftlab.stats import wilson_interval


class FiveStepEnv(gym.Env):
    """A deterministic environment with five rewards totaling 7.5."""

    def __init__(self, observation_space=None, action_space=None):
        self.observation_space = observation_space or spaces.Discrete(7)
        self.action_space = action_space or spaces.Discrete(2)
        self.reset_seeds = []
        self.steps = 0
        self.close_calls = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_seeds.append(seed)
        self.steps = 0
        return self._observation(), {}

    def step(self, action):
        if self.steps >= 5:
            raise AssertionError("step called after termination")
        self.steps += 1
        return self._observation(), self.steps / 2.0, self.steps == 5, False, {}

    def close(self):
        self.close_calls += 1

    def _observation(self):
        if isinstance(self.observation_space, spaces.Box):
            return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)
        return self.steps


class NeverEndingEnv(FiveStepEnv):
    """An environment that relies on a fallback or TimeLimit for truncation."""

    def step(self, action):
        self.steps += 1
        return self._observation(), 1.0, False, False, {}


class ResettingPolicy:
    def __init__(self):
        self.events = []

    def reset(self):
        self.events.append("reset")

    def __call__(self, observation):
        self.events.append("act")
        return 0


def test_run_episodes_known_returns_lengths_seeds_and_policy_reset():
    env = FiveStepEnv()
    policy = ResettingPolicy()
    episodes = run_episodes(env, policy, n_episodes=3, seed=20)
    assert env.reset_seeds == [20, 21, 22]
    assert env.close_calls == 0  # caller owns an env passed to run_episodes
    assert [(ep.episode_return, ep.length, ep.terminated, ep.truncated) for ep in episodes] == [
        (7.5, 5, True, False),
        (7.5, 5, True, False),
        (7.5, 5, True, False),
    ]
    assert policy.events == (["reset"] + ["act"] * 5) * 3


def test_policy_sees_corrupted_reset_and_subsequent_observations():
    space = spaces.Box(low=-10.0, high=10.0, shape=(1,), dtype=np.float64)
    env = ObservationNoise(levels=[0.5]).wrap(FiveStepEnv(observation_space=space), 0.5)
    seen = []

    def policy(observation):
        seen.append(float(observation[0]))
        return 0

    run_episodes(env, policy, n_episodes=2, seed=8)
    expected = []
    for episode_seed in [8, 9]:
        rng = np.random.default_rng(
            [episode_seed, zlib.crc32(b"observation_noise")]
        )
        expected.extend(float(rng.normal(0.0, 0.5)) for _ in range(5))
    assert seen == pytest.approx(expected)


def test_fallback_truncates_when_environment_has_no_time_limit():
    env = NeverEndingEnv()
    episodes = run_episodes(env, lambda obs: 0, n_episodes=2, seed=2, max_steps=3)
    assert [(ep.episode_return, ep.length, ep.terminated, ep.truncated) for ep in episodes] == [
        (3.0, 3, False, True),
        (3.0, 3, False, True),
    ]


def test_manual_time_limit_takes_precedence_even_with_no_spec():
    env = gym.wrappers.TimeLimit(NeverEndingEnv(), max_episode_steps=2)
    assert env.spec is None
    episodes = run_episodes(env, lambda obs: 0, n_episodes=1, seed=4, max_steps=1)
    assert (episodes[0].length, episodes[0].terminated, episodes[0].truncated) == (
        2,
        False,
        True,
    )


def test_termination_at_fallback_boundary_does_not_add_truncation():
    episodes = run_episodes(FiveStepEnv(), lambda obs: 0, n_episodes=1, max_steps=5)
    assert (episodes[0].length, episodes[0].terminated, episodes[0].truncated) == (
        5,
        True,
        False,
    )


def _factory(instances, observation_space=None, action_space=None):
    def make_env():
        env = FiveStepEnv(observation_space=observation_space, action_space=action_space)
        instances.append(env)
        return env

    return make_env


def test_suite_pairs_seeds_and_closes_each_condition_environment():
    instances = []
    suite = Suite(
        env_fn=_factory(instances),
        shifts=[ActionSlip([0.2, 0.4]), ObservationNoise([0.3])],
        n_episodes=3,
        seed=40,
        success_fn=lambda ep: ep.terminated,
    )
    result = suite.evaluate({"A": lambda obs: 0, "B": lambda obs: 1})

    assert len(result.rows) == 2 * (1 + 2 + 1)
    assert len(instances) == 1 + len(result.rows)  # one validation env
    assert instances[0].reset_seeds == []
    assert all(env.close_calls == 1 for env in instances)
    assert all(env.reset_seeds == [40, 41, 42] for env in instances[1:])
    assert result.meta["seed"] == 40
    assert result.meta["n_episodes"] == 3
    assert set(result.meta["policies"]) == {"A", "B"}

    for policy_name in ("A", "B"):
        rows = [row for row in result.rows if row["policy"] == policy_name]
        assert [(row["shift"], row["level"]) for row in rows] == [
            ("nominal", 0.0),
            ("action_slip", 0.2),
            ("action_slip", 0.4),
            ("observation_noise", 0.3),
        ]
        assert all(row["n_episodes"] == 3 for row in rows)
        assert all(row["mean_return"] == 7.5 for row in rows)
        assert all(row["mean_length"] == 5 for row in rows)
        assert all(row["success_rate"] == 1.0 for row in rows)
        assert all(
            (row["success_rate"], row["success_ci_low"], row["success_ci_high"])
            == pytest.approx(wilson_interval(3, 3))
            for row in rows
        )
        assert rows[0]["drop"] is None
        assert rows[0]["drop_ci_low"] is None
        assert rows[0]["drop_ci_high"] is None
        assert all(row["drop"] == 0.0 for row in rows[1:])


def test_suite_has_empty_success_fields_when_no_success_function():
    suite = Suite(
        env_fn=lambda: FiveStepEnv(),
        shifts=[StickyActions([0.25])],
        n_episodes=2,
    )
    result = suite.evaluate({"policy": lambda obs: 0})
    assert len(result.rows) == 2
    for row in result.rows:
        assert row["success_rate"] is None
        assert row["success_ci_low"] is None
        assert row["success_ci_high"] is None


def test_suite_rows_are_reproducible_for_same_seed():
    suite = Suite(
        env_fn=lambda: FiveStepEnv(),
        shifts=[ActionSlip([0.3]), StickyActions([0.6])],
        n_episodes=3,
        seed=12,
    )
    policies = {"a": lambda obs: 0}
    assert suite.evaluate(policies).rows == suite.evaluate(policies).rows


def test_suite_closes_environment_when_policy_raises():
    instances = []
    suite = Suite(
        env_fn=_factory(instances), shifts=[ActionSlip([0.2])], n_episodes=2
    )

    def broken_policy(observation):
        raise RuntimeError("policy failed")

    with pytest.raises(RuntimeError, match="policy failed"):
        suite.evaluate({"broken": broken_policy})
    assert len(instances) == 2  # validation and the first condition
    assert all(env.close_calls == 1 for env in instances)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_episodes": 1}, ValueError),
        ({"n_episodes": 0}, ValueError),
        ({"shifts": []}, ValueError),
        ({"shifts": [ActionSlip([0.2]), ActionSlip([0.3])]}, ValueError),
        ({"env_fn": None}, TypeError),
        ({"max_steps": 0}, ValueError),
    ],
)
def test_suite_rejects_invalid_construction_arguments(kwargs, error):
    arguments = {
        "env_fn": lambda: FiveStepEnv(),
        "shifts": [ActionSlip([0.2])],
        "n_episodes": 2,
    }
    arguments.update(kwargs)
    with pytest.raises(error):
        Suite(**arguments)


@pytest.mark.parametrize(
    ("observation_space", "action_space"),
    [
        (spaces.MultiDiscrete([2, 2]), spaces.Discrete(2)),
        (spaces.Discrete(7), spaces.MultiDiscrete([2, 2])),
        (
            spaces.Discrete(7),
            spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32),
        ),
    ],
)
def test_suite_rejects_unsupported_spaces_and_closes_validation_env(
    observation_space, action_space
):
    instances = []
    with pytest.raises(TypeError):
        Suite(
            env_fn=_factory(instances, observation_space, action_space),
            shifts=[ActionSlip([0.2])],
            n_episodes=2,
        )
    assert len(instances) == 1
    assert instances[0].close_calls == 1


def test_suite_requires_nonempty_callable_policy_mapping():
    suite = Suite(
        env_fn=lambda: FiveStepEnv(),
        shifts=[ActionSlip([0.2])],
        n_episodes=2,
    )
    with pytest.raises(ValueError):
        suite.evaluate({})
    with pytest.raises(TypeError):
        suite.evaluate({"bad": None})
