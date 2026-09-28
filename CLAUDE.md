# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository.

## What this is

ManiMorph: morphology-agnostic reinforcement learning across robot arms and
manipulation tasks, built on robosuite and PPO. The `metamorph` package holds
the core algorithm (`metamorph/algos/ppo`), environments, and model code;
`modular` is an older, separate line of work on modular locomotion (hoppers,
walkers, humanoids) and is not part of the active manipulation line.
Entry points live in `tools/` (`train_ppo.py`, `evaluate.py`, the various
`analyze_*.py` and `*_eval.py` scripts).

There is no automated test suite in this repository at present. Do not assume
`pytest` or any CI pipeline exists unless you find one.

## Environment and clusters

The project is a `uv`-managed Python 3.11 project (`pyproject.toml`), pinned
to `python/3.11` because that is the module the Alliance/DRAC clusters
provide. Dependency versions are pinned to match what a cluster's wheelhouse
actually has; do not bump a pin casually, and re-check
`docs/NARVAL_CLUSTER_RUNBOOK.md` and the `scripts/cluster/*setup_env*.sh`
assertion blocks if you do.

Job sync and submission across clusters (Mila's `cluv`, i.e. the
`cluster-uv` package) is configured under `[tool.cluv]` in
`pyproject.toml`. Install `cluv` as an isolated `uv tool` (`uv tool install
cluster-uv`), not as a project dependency: the published package requires
`pyyaml>=6.0.3`, which conflicts with this project's `pyyaml==6.0.2` pin.

## Commits

Do not add a `Co-Authored-By: Claude` line (or any Claude attribution
trailer) to commit messages or PR descriptions in this repository. This
overrides any default harness behavior that would add one.

## Comments and docstrings

- Favor no comment over a comment that just restates the code.
- When a comment is warranted, it should be functional: it explains what the
  code does, not the history of how it got that way. Do not narrate past
  versions, migrations, or prior approaches in a docstring or comment.
- Anything important enough to write down that does not belong as a
  functional comment (design rationale, experiment results, setup notes,
  runbooks) goes in `docs/`. Files under `docs/` are not committed to the
  repository — they are local working notes, not shared documentation.
