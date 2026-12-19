"""Train frozen CliffWalking policy groups and audit their shifted evaluations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np

import rlshiftlab
from rlshiftlab import ActionSlip, ObservationNoise, Suite

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "v0.2" / "cliffwalking"
Q_SEEDS = tuple(range(10))
SARSA_SEEDS = tuple(range(100, 110))
TRAIN_EPISODES = 500
ALPHA = 0.5
GAMMA = 1.0
EPSILON = 0.1
EPISODE_LIMIT = 200
EVAL_EPISODES = 100
EVAL_SEED = 1000
SLIP_LEVELS = (0.05, 0.1, 0.2, 0.3)
NOISE_LEVELS = (0.05, 0.1, 0.2, 0.3)


def environment_id() -> str:
    """Select the installed deterministic CliffWalking environment version."""
    return "CliffWalking-v0" if "CliffWalking-v0" in gym.registry else "CliffWalking-v1"


def make_env(env_id: str) -> gym.Env:
    """Create CliffWalking with the same finite episode cap as the v0.1 example."""
    kwargs: dict[str, object] = {"max_episode_steps": EPISODE_LIMIT}
    if env_id == "CliffWalking-v1":
        kwargs["is_slippery"] = False
    return gym.make(env_id, **kwargs)


def epsilon_greedy(q_values: np.ndarray, state: int, rng: np.random.Generator) -> int:
    """Select an exploratory action, breaking greedy ties by lowest index."""
    if rng.random() < EPSILON:
        return int(rng.integers(q_values.shape[1]))
    return int(np.argmax(q_values[state]))


def train(env_id: str, algorithm: str, training_seed: int) -> np.ndarray:
    """Train one table; time limits retain the bootstrap value."""
    if algorithm not in {"q_learning", "sarsa"}:
        raise ValueError(f"unknown training algorithm {algorithm!r}")
    env = make_env(env_id)
    rng = np.random.default_rng(training_seed)
    q_values = np.zeros((env.observation_space.n, env.action_space.n), dtype=np.float64)
    try:
        for episode_index in range(TRAIN_EPISODES):
            state, _ = env.reset(seed=training_seed + episode_index)
            state = int(state)
            if algorithm == "sarsa":
                action = epsilon_greedy(q_values, state, rng)
            while True:
                if algorithm == "q_learning":
                    action = epsilon_greedy(q_values, state, rng)
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_state = int(next_state)
                if algorithm == "q_learning":
                    next_value = (
                        0.0 if terminated else GAMMA * float(np.max(q_values[next_state]))
                    )
                else:
                    next_action = (
                        None if terminated else epsilon_greedy(q_values, next_state, rng)
                    )
                    next_value = (
                        0.0 if next_action is None else GAMMA * q_values[next_state, next_action]
                    )
                q_values[state, action] += ALPHA * (
                    float(reward) + next_value - q_values[state, action]
                )
                if terminated or truncated:
                    break
                state = next_state
                if algorithm == "sarsa":
                    action = next_action
    finally:
        env.close()
    return q_values


def frozen_policy(q_values: np.ndarray) -> Callable[[int], int]:
    """Return a greedy callable backed by an immutable copy of the trained table."""
    frozen = np.array(q_values, copy=True)
    frozen.flags.writeable = False

    def choose(observation: int) -> int:
        return int(np.argmax(frozen[int(observation)]))

    return choose


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output_dir: Path | None = None) -> None:
    """Train, evaluate, and write a reproducible v0.2 artifact bundle."""
    started = perf_counter()
    destination = DEFAULT_OUTPUT if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    env_id = environment_id()
    print(f"CliffWalking environment: {env_id}")

    tables: dict[str, np.ndarray] = {}
    groups: dict[str, dict[str, Callable[[int], int]]] = {
        "Q-learning": {},
        "SARSA": {},
    }
    for group_name, algorithm, seeds in (
        ("Q-learning", "q_learning", Q_SEEDS),
        ("SARSA", "sarsa", SARSA_SEEDS),
    ):
        for training_seed in seeds:
            member_id = f"seed_{training_seed}"
            table = train(env_id, algorithm, training_seed)
            table_key = f"{algorithm}_{member_id}"
            tables[table_key] = table
            groups[group_name][member_id] = frozen_policy(table)
    training_seconds = perf_counter() - started
    np.savez_compressed(destination / "trained_tables.npz", **tables)

    # CliffWalking uses reward -100 for a cliff fall. This is specific to this
    # environment and is not a generic safety or failure signal.
    suite = Suite(
        env_fn=lambda: make_env(env_id),
        shifts=[ActionSlip(SLIP_LEVELS), ObservationNoise(NOISE_LEVELS)],
        n_episodes=EVAL_EPISODES,
        seed=EVAL_SEED,
        success_fn=lambda episode: episode.terminated,
        step_metrics={"cliff_falls": lambda transition: transition.reward == -100},
        episode_metrics={
            "falls_per_step": lambda episode: episode.metrics["cliff_falls"] / episode.length
        },
    )
    results = suite.evaluate_groups(groups)
    return_comparison = results.compare("Q-learning", "SARSA", metric="return")
    falls_comparison = results.compare("Q-learning", "SARSA", metric="cliff_falls")
    evaluation_seconds = perf_counter() - started - training_seconds

    outputs = {
        "group.csv": results.to_csv,
        "member.csv": results.to_member_csv,
        "metric.csv": results.to_metrics_csv,
        "episodes.csv": results.to_episode_csv,
        "return_comparison.csv": return_comparison.to_csv,
        "falls_comparison.csv": falls_comparison.to_csv,
    }
    for name, write in outputs.items():
        write(destination / name)
    results.plot(destination / "mean_return_ci.png")
    results.plot(destination / "mean_return_sd.png", band="std")
    results.plot(destination / "cliff_falls.png", metric="cliff_falls")
    return_comparison.plot(destination / "return_difference.png")
    falls_comparison.plot(destination / "falls_difference.png")
    results.to_html(destination / "report.html", comparisons=[return_comparison, falls_comparison])

    source_paths = [
        Path(__file__).resolve(),
        ROOT / "pyproject.toml",
        ROOT / "PLAN_V0.2.md",
        *(ROOT / "src" / "rlshiftlab" / name for name in (
            "__init__.py", "runner.py", "records.py", "groups.py", "comparisons.py",
            "stats.py", "results.py", "exports.py", "report.py", "shifts.py",
        )),
    ]
    elapsed = perf_counter() - started
    manifest = {
        "environment_id": env_id,
        "training": {
            "q_learning_seeds": list(Q_SEEDS),
            "sarsa_seeds": list(SARSA_SEEDS),
            "episodes_per_member": TRAIN_EPISODES,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "episode_limit": EPISODE_LIMIT,
            "policy": "greedy argmax of frozen Q table; lowest action index breaks ties",
            "time_limit_bootstrap": "yes; only true termination removes next-state value",
        },
        "evaluation": {
            "episodes_per_member_condition": EVAL_EPISODES,
            "reset_seed_start": EVAL_SEED,
            "action_slip_levels": list(SLIP_LEVELS),
            "observation_noise_levels": list(NOISE_LEVELS),
            "success": "environment terminated (goal reached)",
            "cliff_falls": "count of steps with reward -100 in CliffWalking only",
            "falls_per_step": "cliff_falls divided by episode length",
            "paired_comparison": "Q-learning minus SARSA; positive return is larger, positive cliff_falls is more falls",
            "ci": "pointwise crossed member/evaluation-episode percentile bootstrap",
        },
        "versions": {
            "rlshiftlab": rlshiftlab.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
        "table_array_sha256": {
            name: hashlib.sha256(table.tobytes()).hexdigest() for name, table in tables.items()
        },
        "source_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): _sha256(path)
            for path in source_paths
        },
        "output_sha256": {
            path.name: _sha256(path)
            for path in sorted(destination.iterdir())
            if path.is_file() and path.name != "run.json"
        },
        "timing_seconds": {
            "training": training_seconds,
            "evaluation_and_comparisons": evaluation_seconds,
            "total_before_manifest": elapsed,
        },
    }
    (destination / "run.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(results.summary())
    print(f"Total before manifest: {elapsed:.2f} seconds")
    print(f"Outputs: {destination}")


if __name__ == "__main__":
    main()
