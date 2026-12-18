from pathlib import Path

import pytest
import torch

from fededge.config import ExperimentConfig, load_config

torch.set_num_threads(1)


@pytest.fixture
def cfg() -> ExperimentConfig:
    return load_config(Path(__file__).resolve().parents[1] / "configs/smoke.yaml")
