# Changelog

## 0.3.0 (unreleased)

- Added a discrete GridWorld environment, tabular Q-learning and SARSA trainers,
  and plots for learned policies, Q-values, and training curves.
- Added a GridWorld example that compares frozen policies under action slip.

## 0.2.0 (unreleased)

- Added evaluation of caller-supplied groups of frozen policies, with equally
  weighted member means, descriptive observed member spread, and pointwise
  crossed member/episode bootstrap confidence intervals.
- Added direct left-minus-right comparisons for single policies and groups
  on complete, paired evaluation episode keys. Group comparisons resample
  training members independently on each side.
- Added step-contribution and episode-summary callbacks for custom scalar
  per-episode metrics, with raw episode records for audit.
- Added separate group, member, custom-metric, episode, and comparison CSVs;
  custom metric and group plots; and self-contained HTML reports that can
  include explicitly selected comparisons.
- Added a multi-seed CliffWalking example and a small custom-metrics API
  example. The package continues to evaluate already frozen policies; the
  examples keep any training code outside the package.
- Preserved the v0.1 single-policy API and its 14-column CSV.

Intervals are pointwise and approximate, and observed member spread also
contains finite evaluation noise.

## 0.1.0 (unreleased)

- Added an installable, typed Python package with three controlled shifts:
  observation noise, action slip, and sticky actions.
- Added paired, seeded evaluation of frozen callable policies and confidence
  intervals for mean return, nominal-minus-shifted drop, and optional success
  rate.
- Added deterministic tidy CSV export, a text summary, headless degradation
  plots, and a self-contained HTML report.
- Added runnable CliffWalking Q-learning/SARSA and CartPole heuristic examples,
  including generated CSV, HTML, and PNG artifacts.
- Added a pytest suite and GitHub Actions pytest and Ruff checks on Python
  3.9 and 3.12.
- Added the project specification, usage documentation, and MIT license.

Its packaging check was deferred to the v0.2 final validation gate.
