"""Convert an old-format LeRobot checkpoint (e.g. lerobot/diffusion_pusht) to the lerobot 0.7.0 format.

Thin wrapper around lerobot's own migration script. It works around one bug in that script:
list values from config.json (e.g. crop_shape: [84, 84]) are passed straight to fields typed as
tuples, which then fail to save. Here we convert them to tuples first. Same CLI as the original:

    uv run python scripts/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
        --output-dir outputs/checkpoints/diffusion_pusht_migrated
"""

from typing import get_type_hints

from lerobot.configs.policies import PreTrainedConfig
from lerobot.processor import migrate_policy_normalization as migrate

_make_policy_config = migrate.make_policy_config


def make_policy_config_with_tuples(policy_type, **kwargs):
    hints = get_type_hints(PreTrainedConfig.get_choice_class(policy_type))
    for key, value in kwargs.items():
        if isinstance(value, list) and "tuple" in str(hints.get(key, "")):
            kwargs[key] = tuple(value)
    return _make_policy_config(policy_type, **kwargs)


if __name__ == "__main__":
    migrate.make_policy_config = make_policy_config_with_tuples
    migrate.main()
