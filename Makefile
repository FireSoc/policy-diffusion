.PHONY: setup test test-all lint sim-check

# Install core + curation + dev deps from uv.lock.
setup:
	uv sync --extra curation
	uv run pre-commit install

# Fast unit tests only (slow tests are deselected by default in pyproject).
test:
	uv run pytest

# Everything, including simulator / dataset / GPU tests.
test-all:
	uv run pytest -m ""

lint:
	uv run ruff check . && uv run black --check .

# One headless gym-pusht episode; saves a frame to runs/sim_check/.
sim-check:
	uv run python scripts/sim_check.py --seed 0 --out runs/sim_check
