"""Contract tests for the three per-episode shifts."""

import zlib

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from rlshiftlab import ActionSlip, ObservationNoise, StickyActions


class ProbeEnv(gym.Env):
    """Return a fixed observation and keep a snapshot of each executed action."""

    def __init__(self, observation_space, action_space, observation):
        self.observation_space = observation_space
        self.action_space = action_space
        self.observation = observation
        self.actions = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.actions.clear()
        return self._observation(), {}

    def step(self, action):
        if isinstance(action, np.ndarray):
            action = action.copy()
        self.actions.append(action)
        return self._observation(), 0.0, False, False, {}

    def _observation(self):
        if isinstance(self.observation, np.ndarray):
            return self.observation.copy()
        return self.observation


def _rng(seed, name):
    return np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])


@pytest.mark.parametrize("shift", [ObservationNoise, ActionSlip, StickyActions])
def test_levels_are_sorted_and_unique(shift):
    assert shift(levels=[0.8, 0.2, 0.8, 0.5]).levels == [0.2, 0.5, 0.8]


@pytest.mark.parametrize("shift", [ObservationNoise, ActionSlip, StickyActions])
@pytest.mark.parametrize("levels", [[], [0], [-0.1], [float("nan")], [float("inf")]])
def test_invalid_levels_fail_at_construction(shift, levels):
    with pytest.raises(ValueError):
        shift(levels=levels)


@pytest.mark.parametrize("shift", [ActionSlip, StickyActions])
def test_probability_above_one_is_rejected(shift):
    with pytest.raises(ValueError):
        shift(levels=[1.01])


def test_discrete_observation_noise_uses_seeded_unconditional_replacements():
    space = spaces.Discrete(5, start=7)
    env = ProbeEnv(space, spaces.Discrete(2), 7)
    wrapped = ObservationNoise(levels=[0.4]).wrap(env, 0.4)
    seed = 29
    rng = _rng(seed, "observation_noise")
    expected = []
    for _ in range(25):  # reset observation, then 24 step observations
        replaced = rng.random() < 0.4
        candidate = 7 + rng.integers(5)
        expected.append(int(candidate) if replaced else 7)

    first, _ = wrapped.reset(seed=seed)
    observed = [first]
    for _ in range(24):
        observed.append(wrapped.step(0)[0])
    assert observed == expected
    assert all(space.contains(value) for value in observed)

    again, _ = wrapped.reset(seed=seed)
    assert again == expected[0]
    assert wrapped.step(0)[0] == expected[1]


def test_discrete_observation_mismatch_rate_accounts_for_same_state_draws():
    space = spaces.Discrete(5, start=4)
    wrapped = ObservationNoise(levels=[0.4]).wrap(
        ProbeEnv(space, spaces.Discrete(2), 4), 0.4
    )
    wrapped.reset(seed=3)
    mismatches = sum(wrapped.step(0)[0] != 4 for _ in range(3000))
    assert mismatches / 3000 == pytest.approx(0.4 * (1 - 1 / 5), abs=0.04)


def test_box_observation_noise_is_seeded_keeps_dtype_and_does_not_clip():
    space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
    baseline = np.array([1.0, 1.0], dtype=np.float32)
    wrapped = ObservationNoise(levels=[2.0]).wrap(
        ProbeEnv(space, spaces.Discrete(2), baseline), 2.0
    )
    rng = _rng(7, "observation_noise")
    expected_first = (baseline + rng.normal(0.0, 2.0, size=(2,))).astype(np.float32)
    expected_second = (baseline + rng.normal(0.0, 2.0, size=(2,))).astype(np.float32)

    first, _ = wrapped.reset(seed=7)
    second = wrapped.step(0)[0]
    assert first.dtype == second.dtype == np.dtype("float32")
    np.testing.assert_array_equal(first, expected_first)
    np.testing.assert_array_equal(second, expected_second)
    assert np.any(first < space.low) or np.any(first > space.high)
    assert wrapped.observation_space is space
    replay, _ = wrapped.reset(seed=7)
    np.testing.assert_array_equal(replay, first)


def test_discrete_action_slip_uses_seeded_unconditional_replacements():
    action_space = spaces.Discrete(4, start=-2)
    env = ProbeEnv(spaces.Discrete(2), action_space, 0)
    wrapped = ActionSlip(levels=[0.6]).wrap(env, 0.6)
    rng = _rng(11, "action_slip")
    requested = -2
    expected = []
    for _ in range(30):
        replaced = rng.random() < 0.6
        candidate = -2 + rng.integers(4)
        expected.append(int(candidate) if replaced else requested)

    wrapped.reset(seed=11)
    for _ in expected:
        wrapped.step(requested)
    assert env.actions == expected
    assert all(action_space.contains(value) for value in env.actions)

    wrapped.reset(seed=11)
    wrapped.step(requested)
    assert env.actions == expected[:1]


def test_action_mismatch_rate_accounts_for_same_action_draws():
    env = ProbeEnv(spaces.Discrete(2), spaces.Discrete(4), 0)
    wrapped = ActionSlip(levels=[0.6]).wrap(env, 0.6)
    wrapped.reset(seed=31)
    for _ in range(3000):
        wrapped.step(0)
    mismatches = sum(action != 0 for action in env.actions)
    assert mismatches / 3000 == pytest.approx(0.6 * (1 - 1 / 4), abs=0.04)


def test_box_action_slip_draws_within_finite_bounds():
    action_space = spaces.Box(
        low=np.array([-2.0, 3.0], dtype=np.float32),
        high=np.array([-1.0, 5.0], dtype=np.float32),
        dtype=np.float32,
    )
    env = ProbeEnv(spaces.Discrete(2), action_space, 0)
    wrapped = ActionSlip(levels=[1.0]).wrap(env, 1.0)
    wrapped.reset(seed=5)
    for _ in range(20):
        wrapped.step(np.array([-1.5, 4.0], dtype=np.float32))
    assert all(action_space.contains(action) for action in env.actions)
    assert any(not np.array_equal(action, [-1.5, 4.0]) for action in env.actions)


def test_sticky_uses_previous_executed_action_and_first_step_is_requested():
    env = ProbeEnv(spaces.Discrete(2), spaces.Discrete(10), 0)
    wrapped = StickyActions(levels=[1.0]).wrap(env, 1.0)
    wrapped.reset(seed=9)
    wrapped.step(2)
    wrapped.step(5)
    wrapped.step(7)
    assert env.actions == [2, 2, 2]

    wrapped.reset(seed=9)
    wrapped.step(6)
    wrapped.step(1)
    assert env.actions == [6, 6]


def test_sticky_probability_draws_on_every_step_including_first():
    env = ProbeEnv(spaces.Discrete(2), spaces.Discrete(100), 0)
    wrapped = StickyActions(levels=[0.45]).wrap(env, 0.45)
    rng = _rng(17, "sticky_actions")
    requests = list(range(1, 31))
    expected = []
    previous = None
    for requested in requests:
        sticky = rng.random() < 0.45
        executed = previous if sticky and previous is not None else requested
        expected.append(executed)
        previous = executed

    wrapped.reset(seed=17)
    for requested in requests:
        wrapped.step(requested)
    assert env.actions == expected


def test_sticky_copies_box_action_before_retaining_it():
    space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    env = ProbeEnv(spaces.Discrete(2), space, 0)
    wrapped = StickyActions(levels=[1.0]).wrap(env, 1.0)
    wrapped.reset(seed=13)
    first = np.array([0.25], dtype=np.float32)
    wrapped.step(first)
    first[0] = 0.75
    wrapped.step(np.array([-0.5], dtype=np.float32))
    np.testing.assert_array_equal(env.actions[0], [0.25])
    np.testing.assert_array_equal(env.actions[1], [0.25])


@pytest.mark.parametrize(
    ("shift", "name"),
    [
        (ObservationNoise, "observation_noise"),
        (ActionSlip, "action_slip"),
        (StickyActions, "sticky_actions"),
    ],
)
def test_unsupported_spaces_name_the_shift(shift, name):
    if shift is ObservationNoise:
        env = ProbeEnv(spaces.MultiDiscrete([2, 3]), spaces.Discrete(2), np.array([0, 0]))
    else:
        env = ProbeEnv(spaces.Discrete(2), spaces.MultiDiscrete([2, 3]), 0)
    with pytest.raises(TypeError, match=name):
        shift(levels=[0.2]).wrap(env, 0.2)


@pytest.mark.parametrize("shift", [ObservationNoise, ActionSlip, StickyActions])
def test_wrap_rejects_zero_level(shift):
    env = ProbeEnv(spaces.Discrete(2), spaces.Discrete(2), 0)
    with pytest.raises(ValueError):
        shift(levels=[0.2]).wrap(env, 0.0)


def test_discrete_observation_noise_rejects_probability_above_one():
    env = ProbeEnv(spaces.Discrete(2), spaces.Discrete(2), 0)
    with pytest.raises(ValueError):
        ObservationNoise(levels=[1.2]).wrap(env, 1.2)


def test_action_slip_requires_finite_box_action_bounds():
    space = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
    env = ProbeEnv(spaces.Discrete(2), space, 0)
    with pytest.raises(TypeError, match="action_slip"):
        ActionSlip(levels=[0.2]).wrap(env, 0.2)
