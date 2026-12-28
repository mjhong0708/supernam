# supernam

## Project overview
`supernam` implements Neural Amp Modeler(NAM) A2 model trainer, aiming to be lean and fast.
Reference implementation of NAM trainer is [sdatkinson/neural-amp-modeler)
](https://github.com/sdatkinson/neural-amp-modeler).
Currently `torch` is main framework but JAX and MLX may be considered.

## Repository layout
- `src/supernam/data/` handles WAV data, delay alignment, and dataset construction.
- `src/supernam/model/` contains the NAM model, residual convolution block, and A2 full and lite presets in `configs/`.
- `src/supernam/train/` is a placeholder for training code.
- `tests/conftest.py` defines shared pytest fixtures. Model tests and reference NAM configurations live in `tests/model/`. Dataset fixtures and WAV assets live in `tests/data/`.
- `workspace/` is a Git-ignored scratch directory for local notebooks, audio, and experiments.
- `uv` generates `.venv/` and `uv.lock` locally. Both are Git-ignored.

## Setup and commands
Run these commands from the repository root with `uv`. The project requires Python 3.14 or newer.

- Install project and development dependencies: `uv sync`
- Run one parametrized test method: `uv run pytest tests/model/test_conv.py::TestResidualConvBlock::test_parameter_count`
- Run the full suite: `uv run pytest`
- Lint: `uv run ruff check src tests`
- Check formatting: `uv run ruff format --check src tests`
- Apply formatting: `uv run ruff format src tests`
- Type-check: `uv run ty check src tests`

## Implementation conventions
- Prefer relative import in `src/`: `from .wav import WavData` over `from supernam.data.wav import WavData`

## Behavior to preserve
Nothing here - to be added in the future

## Verification
- Use `pytest` to verify the correctness of implementation.
- The public behavior of models and datasets are mostly subset of **sdatkinson/neural-amp-modeler**. When I request, test `supernam`'s feature against the reference. The source code is installed as package `nam` - inspect it.

## Boundaries
- Ask before adding, removing, or upgrading dependencies.
- Do not modify the installed reference implementation (`nam`).
- Do not modify existing test fixtures, reference configurations, or
  audio assets unless explicitly requested.
- Do not modify files in `workspace/` unless explicitly requested.
- Ask before running full training or computationally expensive experiments.
- Do not weaken test assertions or relax numerical tolerances just to
  make tests pass.
- Avoid unrelated refactoring and formatting changes.
- Do not commit or push changes unless explicitly requested.
