# RLShiftLab

RLShiftLab measures how frozen reinforcement learning policies respond to input noise and unreliable actions. It runs the same reset seeds across Gymnasium evaluation conditions and exports return curves, pointwise confidence intervals, and episode records.

## Quickstart

Use Python 3.9 or newer. From this checkout:

```sh
python -m pip install -e .
python examples/cartpole_heuristic.py
```

The CartPole example evaluates heuristic policies under observation noise and action slip and writes a plot, CSV, and standalone HTML report to `artifacts/cartpole/`. The [GridWorld example](examples/lab8_qlearning_vs_sarsa.py) trains tabular Q-learning and SARSA policies, freezes them, then measures how action slip changes their returns and obstacle hits.

![CartPole degradation curves showing mean episode return under increasing observation noise and action slip](docs/cartpole-degradation.png)

The plot shows the supplied CartPole example with 100 episodes per policy and condition. Shaded bands show pointwise 95% confidence intervals.

## Evaluate your own policy

```python
import gymnasium as gym
from rlshiftlab import ActionSlip, Suite

def policy(obs):
    return int(obs[2] + 0.5 * obs[3] > 0)

suite = Suite(
    env_fn=lambda: gym.make("CartPole-v1"),
    shifts=[ActionSlip(levels=[0.05, 0.1, 0.2])],
    n_episodes=50,
    seed=0,
)
results = suite.evaluate({"angle and velocity": policy})
results.plot("degradation.png")
results.to_csv("results.csv")
results.to_html("report.html")
```

Use [the multi-seed CliffWalking example](examples/cliffwalking_multiseed.py) to see how to compare groups of independently trained policies. [The custom metrics example](examples/custom_metrics.py) shows how to record additional step and episode measures. The confidence intervals describe uncertainty at individual shift strengths under the configured evaluation protocol.

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
```

## License

MIT. Copyright belongs to the RLShiftLab contributors. See [LICENSE](LICENSE).
