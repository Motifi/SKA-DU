# Repository Guidelines

## Project Structure

Keep reusable Python code in `src/cf_mimo/`. Put channel, topology, rate, and power calculations in `physics/`, neural architectures in `models/`, and comparison methods in `solvers/` or `baselines/`. Share training, evaluation, and plotting logic through `training/`, `evaluation/`, and `viz/`.

Use `scripts/{train,evaluate,plot,measure}/` for command-line entry points. Unit tests live in `tests/` and experiment notes in `docs/experiments/`. Git ignores checkpoints in `runs/`, evaluation data in `compare/results/`, and figures in `plots/results/`.

## Setup and Development Commands

Run commands from the repository root with Python 3.12+ in an activated virtual environment. Install PyTorch 2.9+ for your CPU or CUDA environment and the remaining dependencies listed in `README.md`. The Torch pin in `requirements.txt` targets CUDA 13.0.

- `python -m pip install -e . --no-deps` installs the package in editable mode while preserving your PyTorch build.
- `python -m unittest discover -s tests -v` runs the unit suite.
- `python scripts/measure/smoke_learned_prune.py` checks graph construction, pruning, and the forward pass.
- `python scripts/train/train_ska_du.py --help` shows the paper training options. The generic `train_sparse_unfolding.py` uses different defaults.

## Coding Style and Naming

Use four spaces per indentation level, `snake_case` for new modules and functions, and `PascalCase` for classes. Preserve public names such as `SKA_DU`. Use SKA-DU in new figure labels and retain historical aliases such as AS-DUGNN when reading older data. No formatter or linter is configured.

## Testing Guidelines

Add `unittest.TestCase` methods named `test_*` in `tests/test_*.py`. Cover changed behavior, including checkpoint compatibility or algorithm labels where relevant. Use temporary directories for generated fixtures. Report skipped checkpoint tests separately. There is no configured coverage threshold.

## Commits and Pull Requests

Follow recent history with short imperative subjects such as “Use CDF as the user-rate plot axis label.” The occasional `experiment:` prefix is optional.

Describe the change, link relevant issues, and list checks run. For experiment changes, include the command, seed, K values, scenario, and checkpoint source. Use a fresh output directory to protect previous results. Attach before-and-after figures for plot changes.
