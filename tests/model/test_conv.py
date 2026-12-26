import json
from pathlib import Path
from typing import Any

import pytest
import torch
from nam.models.wavenet._layer_array import _get_conv_class_set, _Layer
from nam.train.lightning_module import LightningModule as _NAMLightningModule
from torch import nn

from supernam.model.conv import ResidualConvBlock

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


def load_model(config: dict[str, Any]):
    """Load a NAM model from a configuration dictionary."""
    lightning_module = _NAMLightningModule.init_from_config(config)
    return lightning_module


@pytest.fixture
def nam_a2_ref():
    """Load the reference NAM model with the A2 full configuration."""
    config_path = Path(__file__).parent / "configs" / "config_a2_full.json"
    with open(config_path, "r") as f:
        config_model = json.load(f)
    return load_model(config_model)


def sync_weights(layer_ref: _Layer, layer: ResidualConvBlock):
    """Copy reference weights and return matching parameters in a common order."""
    # Check that the reference layer has layer1x1
    layer1x1_ref = layer_ref.layer1x1
    if layer1x1_ref is None:
        raise ValueError("Reference layer does not have a layer1x1 attribute.")

    module_pairs = [
        (layer_ref.conv, layer.conv),
        (layer_ref.input_mixer, layer.input_mixer),
        (layer1x1_ref, layer.residual_mixer),
    ]
    params_ref = []
    params = []
    for src, dst in module_pairs:
        dst.load_state_dict(src.state_dict())
        for name, param in src.named_parameters():
            params_ref.append(param)
            params.append(dst.get_parameter(name))
    return params_ref, params


@pytest.fixture
def layers(n_channels, kernel_size, dilation):
    layer_ref = _Layer.init_from_config(
        {
            "channels": n_channels,
            "kernel_size": kernel_size,
            "dilations": dilation,
            "condition_size": 1,
            "activation": nn.LeakyReLU(),
            "conv_factory_set": _get_conv_class_set(None),
        }
    )
    layer = ResidualConvBlock(n_channels=n_channels, kernel_size=kernel_size, dilation=dilation)
    return layer_ref, layer


@pytest.fixture(
    params=[
        pytest.param((1, 1, 0, 1), id="minimum"),
        pytest.param((1, 137, 0, 128), id="first"),
        pytest.param((2, 137, 31, 128), id="intermediate"),
        pytest.param((2, 137, 31, 137), id="final"),
    ]
)
def layer_inputs(request, n_channels, kernel_size, dilation):
    batch_size, valid_length, extra_condition, n_out = request.param
    length = (kernel_size - 1) * dilation + valid_length
    h = torch.randn(batch_size, n_channels, length)
    x = torch.randn(batch_size, 1, length + extra_condition)
    return h, x, n_out, valid_length


@pytest.mark.parametrize("n_channels", [3, 8])
@pytest.mark.parametrize("kernel_size, dilation", A2_LAYER_CONFIGS)
class TestResidualConvBlock:
    @pytest.fixture(autouse=True)
    def seed_cpu_rng(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            yield

    def test_parameter_count(self, layers):
        layer_ref, layer = layers
        assert sum(p.numel() for p in layer.parameters()) == sum(p.numel() for p in layer_ref.parameters())

    def test_forward(self, layers, layer_inputs):
        layer_ref, layer = layers
        sync_weights(layer_ref, layer)
        h, x, n_out, valid_length = layer_inputs

        out_ref, acc_ref = layer_ref(h, x, n_out)
        out, acc = layer(h, x, n_out)

        assert out.shape == (*h.shape[:2], valid_length)
        assert acc.shape == (*h.shape[:2], n_out)
        torch.testing.assert_close(out, out_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(acc, acc_ref, rtol=1e-5, atol=1e-6)

    def test_backward(self, layers, layer_inputs):
        layer_ref, layer = layers
        params_ref, params = sync_weights(layer_ref, layer)
        h, x, n_out, _ = layer_inputs
        h.requires_grad_()
        x.requires_grad_()

        outputs_ref = layer_ref(h, x, n_out)
        outputs = layer(h, x, n_out)
        grad_outputs = tuple(torch.randn_like(t) for t in outputs_ref)

        grads_ref = torch.autograd.grad(outputs_ref, [h, x, *params_ref], grad_outputs)
        grads = torch.autograd.grad(outputs, [h, x, *params], grad_outputs)
        torch.testing.assert_close(grads, grads_ref, rtol=1e-5, atol=1e-5)
