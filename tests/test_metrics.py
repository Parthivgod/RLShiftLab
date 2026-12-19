"""Episode metric callbacks and auditable evaluation records."""

import numpy as np
import pytest
from gymnasium import Env, spaces

from rlshiftlab import ActionSlip, ObservationNoise, Suite
from rlshiftlab.runner import EpisodeResult, run_episodes


class MetricEnv(Env):
    """Small environment with mutable observations and nested step info."""

    def __init__(self, info_payload=None):
        self.observation_space = spaces.Box(-100, 100, shape=(1,), dtype=np.float64)
        self.action_space = spaces.Discrete(100)
        self.info_payload = info_payload
        self.reset_seeds = []
        self.actions = []
        self.closed = False
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_seeds.append(seed)
        self.step_count = 0
        return np.array([0.0]), {}

    def step(self, action):
        self.actions.append(action)
        self.step_count += 1
        info = {"nested": {"events": [self.step_count]}}
        if self.info_payload is not None:
            info["payload"] = self.info_payload
        return (
            np.array([float(self.step_count)]),
            float(self.step_count),
            self.step_count == 3,
            False,
            info,
        )

    def close(self):
        self.closed = True


def test_step_totals_episode_metrics_and_success_see_finalized_metrics():
    instances = []
    successes = []

    def factory():
        env = MetricEnv()
        instances.append(env)
        return env

    def success(episode):
        successes.append(dict(episode.metrics))
        return episode.metrics["event_count"] == 3

    suite = Suite(
        factory,
        [ActionSlip([0.2])],
        n_episodes=2,
        seed=10,
        step_metrics={"event_count": lambda transition: len(transition.info["nested"]["events"])},
        episode_metrics={
            "terminal_count": lambda episode: len(episode.final_info["nested"]["events"]),
            "twice_events": lambda episode: 2 * episode.metrics["event_count"],
        },
        success_fn=success,
    )
    results = suite.evaluate({"p": lambda observation: 0})

    assert len(results.records) == 4  # nominal and shifted, two episodes each
    assert [(record.shift, record.episode_index, record.episode_seed) for record in results.records] == [
        ("nominal", 0, 10),
        ("nominal", 1, 11),
        ("action_slip", 0, 10),
        ("action_slip", 1, 11),
    ]
    assert all(record.policy == "p" and record.member is None for record in results.records)
    assert all(record.episode.episode_return == 6.0 for record in results.records)
    assert all(record.episode.final_info["nested"]["events"] == [3] for record in results.records)
    assert all(
        record.episode.metrics == {"event_count": 3.0, "terminal_count": 1.0, "twice_events": 6.0}
        for record in results.records
    )
    assert all(record.success is True for record in results.records)
    assert successes == [record.episode.metrics for record in results.records]
    assert all(env.closed for env in instances)
    assert {row["metric"] for row in results.metric_rows} == {
        "event_count", "terminal_count", "twice_events"
    }
    assert len(results.metric_rows) == 6
    assert all(row["mean"] in (1.0, 3.0, 6.0) for row in results.metric_rows)
    assert all(row["drop"] is None for row in results.metric_rows if row["shift"] == "nominal")
    assert all(row["drop"] == 0.0 for row in results.metric_rows if row["shift"] != "nominal")


def test_callbacks_get_policy_visible_observations_and_requested_action():
    env = ObservationNoise([0.5]).wrap(MetricEnv(), 0.5)
    policy_seen = []
    transitions = []

    def policy(observation):
        policy_seen.append(np.array(observation, copy=True))
        return 0

    run_episodes(
        env,
        policy,
        n_episodes=2,
        seed=4,
        step_metrics={"seen": lambda transition: transitions.append(transition) or 1},
    )
    assert len(transitions) == 6
    assert all(transition.episode_seed in (4, 5) for transition in transitions)
    assert [transition.step_index for transition in transitions] == [0, 1, 2, 0, 1, 2]
    assert all(transition.requested_action == 0 for transition in transitions)
    assert all(np.array_equal(transition.observation, seen) for transition, seen in zip(transitions, policy_seen))
    assert any(not np.array_equal(transition.observation, np.array([0.0])) for transition in transitions)
    assert all(transition.next_observation.shape == (1,) for transition in transitions)

    slipped_base = MetricEnv()
    slipped = ActionSlip([1.0]).wrap(slipped_base, 1.0)
    requested = []
    run_episodes(
        slipped,
        lambda observation: 0,
        n_episodes=4,
        seed=9,
        step_metrics={"requested": lambda transition: requested.append(transition.requested_action) or 0},
    )
    assert requested == [0] * 12
    assert any(action != 0 for action in slipped_base.actions)


def test_transition_snapshots_before_policy_and_environment_mutate_arrays():
    class MutatingEnv(MetricEnv):
        def __init__(self):
            super().__init__()
            self.action_space = spaces.Box(0, 1, shape=(1,), dtype=np.float64)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed, options=options)
            return np.array([1.0]), {}

        def step(self, action):
            action[0] = 42.0
            return np.array([3.0]), 1.0, True, False, {}

    snapshots = []

    def policy(observation):
        observation[0] = 99.0
        return np.array([0.25])

    run_episodes(
        MutatingEnv(),
        policy,
        n_episodes=1,
        step_metrics={"snapshot": lambda transition: snapshots.append(transition) or 1},
    )
    assert len(snapshots) == 1
    assert snapshots[0].observation[0] == 1.0
    assert snapshots[0].requested_action[0] == 0.25
    assert snapshots[0].next_observation[0] == 3.0


def test_step_and_episode_callback_inputs_are_isolated():
    seen = []

    def mutate_step(transition):
        transition.observation[0] = 999
        transition.next_observation[0] = 999
        transition.info["nested"]["events"].append(999)
        return 1

    def inspect_step(transition):
        seen.append((float(transition.observation[0]), list(transition.info["nested"]["events"])))
        return 2

    def mutate_episode(episode):
        episode.metrics["first"] = 999
        episode.final_info["nested"]["events"].append(999)
        return 5

    def inspect_episode(episode):
        assert episode.metrics == {"first": 3.0, "second": 6.0}
        assert episode.final_info["nested"]["events"] == [3]
        return 7

    env = MetricEnv()
    episodes = run_episodes(
        env,
        lambda observation: 0,
        n_episodes=1,
        step_metrics={"first": mutate_step, "second": inspect_step},
        episode_metrics={"mutator": mutate_episode, "inspector": inspect_episode},
    )
    assert seen == [(0.0, [1]), (1.0, [2]), (2.0, [3])]
    assert episodes[0].metrics == {"first": 3.0, "second": 6.0, "mutator": 5.0, "inspector": 7.0}
    assert episodes[0].final_info["nested"]["events"] == [3]


@pytest.mark.parametrize(
    ("step_metrics", "episode_metrics"),
    [
        ({"": lambda transition: 1}, None),
        ({"return": lambda transition: 1}, None),
        ({"length": lambda transition: 1}, None),
        ({"success": lambda transition: 1}, None),
        ({"same": lambda transition: 1}, {"same": lambda episode: 1}),
        ({"invalid": None}, None),
        (["not", "a", "mapping"], None),
    ],
)
def test_suite_rejects_invalid_metric_configuration(step_metrics, episode_metrics):
    with pytest.raises((TypeError, ValueError)):
        Suite(
            MetricEnv,
            [ActionSlip([0.1])],
            n_episodes=2,
            step_metrics=step_metrics,
            episode_metrics=episode_metrics,
        )


@pytest.mark.parametrize(
    "bad",
    ["1", [1, 2], np.array([1, 2]), float("nan"), float("inf")],
)
def test_invalid_callback_output_names_metric_and_closes_environment(bad):
    instances = []

    def factory():
        env = MetricEnv()
        instances.append(env)
        return env

    suite = Suite(
        factory,
        [ActionSlip([0.1])],
        n_episodes=2,
        step_metrics={"bad_metric": lambda transition: bad},
    )
    with pytest.raises((TypeError, ValueError), match="bad_metric"):
        suite.evaluate({"p": lambda observation: 0})
    assert all(env.closed for env in instances)


def test_boolean_and_zero_dimensional_numeric_callback_values_are_accepted():
    episodes = run_episodes(
        MetricEnv(),
        lambda observation: 0,
        n_episodes=1,
        step_metrics={"flag": lambda transition: True},
        episode_metrics={"array_scalar": lambda episode: np.array(2.5)},
    )
    assert episodes[0].metrics == {"flag": 3.0, "array_scalar": 2.5}


def test_callback_exception_closes_condition_environment_and_preserves_cause():
    instances = []

    def factory():
        env = MetricEnv()
        instances.append(env)
        return env

    def broken(transition):
        raise LookupError("sentinel")

    suite = Suite(factory, [ActionSlip([0.1])], n_episodes=2, step_metrics={"broken": broken})
    with pytest.raises(Exception, match="broken") as captured:
        suite.evaluate({"p": lambda observation: 0})
    assert isinstance(captured.value.__cause__, LookupError)
    assert all(env.closed for env in instances)


def test_no_metric_callbacks_do_not_deepcopy_arbitrary_info_payload():
    class Uncopyable:
        def __deepcopy__(self, memo):
            raise AssertionError("snapshot work occurred with no metrics")

    episodes = run_episodes(MetricEnv(info_payload=Uncopyable()), lambda observation: 0, n_episodes=1)
    assert episodes == [EpisodeResult(6.0, 3, True, False, final_info=episodes[0].final_info)]
