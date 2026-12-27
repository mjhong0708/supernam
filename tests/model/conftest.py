import json
from pathlib import Path

import pytest
from nam.train.lightning_module import LightningModule as _NAMLightningModule

A2_LAYER_CONFIGS = [
    (6, 1),
    (6, 3),
    (6, 7),
    (6, 17),
    (6, 41),
    (6, 101),
    (6, 239),
    (15, 1),
    (15, 13),
]


@pytest.fixture
def nam_a2_full_ref():
    """Load the reference NAM model with the A2 full configuration."""
    config_path = Path(__file__).parent / "configs" / "config_a2_full.json"
    with open(config_path, "r") as f:
        config = json.load(f)
    model = _NAMLightningModule.init_from_config(config)
    return model
