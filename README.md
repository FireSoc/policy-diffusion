# policy-diffusion

Diffusion Policy on PushT (LeRobot), failure analysis, and targeted data retrieval.

## Setup

Requires [uv](https://docs.astral.sh/uv/). LeRobot is pinned to `0.7.0` because its API changes between versions.

```bash
uv sync                # installs lerobot[diffusion,pusht,training]==0.7.0 from uv.lock
uv run lerobot-info    # should report "LeRobot version: 0.7.0"
```
