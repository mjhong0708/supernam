import pytest
import torch


@pytest.fixture(autouse=True)
def seed_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield
