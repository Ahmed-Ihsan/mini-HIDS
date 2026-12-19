# mini-HIDS

An AI-powered host intrusion detection research and benchmarking project. The repository is organized around host telemetry collection, detection components, configuration, documentation, and automated tests.

## Project structure

- `hids/` — detection and application package.
- `collect/` — host data collection utilities.
- `configs/` — configuration files.
- `docs/` — project documentation.
- `tests/` — automated tests.

## Requirements

- Python 3.12 or newer.
- Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

## Setup

Using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Inspect the available CLI options:

```bash
uv run hids --help
```

Run the test suite:

```bash
uv run pytest
```

Some tests may require additional data, operating-system capabilities, or GPU support; check the test markers and project documentation before running them.

## Scope

This repository is intended for research and evaluation of host-based intrusion detection approaches. Treat results as experimental until they have been reproduced with a documented dataset, split strategy, and evaluation protocol.

## Status

Research / development project. Not presented as a production-ready endpoint security product.
