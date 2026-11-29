.PHONY: setup test test-all lint sim-check smoke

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

# Tiny end-to-end run (split -> subset -> 20 training steps -> 4-episode eval) for local debugging.
smoke:
	rm -rf runs/smoke
	uv run python -m dengine.splits --config configs/base.yaml configs/experiment/smoke.yaml
	uv run python -m dengine.train --config configs/base.yaml configs/experiment/smoke.yaml --arm baseline
	uv run python -m dengine.eval --config configs/base.yaml configs/experiment/smoke.yaml --arm baseline
