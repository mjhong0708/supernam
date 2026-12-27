import json
from pathlib import Path
from typing import Literal, cast

import pytest
import torch
from nam.train.lightning_module import LightningModule as _NAMLightningModule

from supernam.model.conv import ResidualConvBlock
from supernam.model.nam import NAM


def count_params(model: torch.nn.Module):
    """Count the number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def sync_weights(model_ref: _NAMLightningModule, model: NAM):
    """Copy reference weights and return matching parameters in a common order."""
    # Workaround for type checkers
    from nam.models.wavenet._layer_array import LayerArray as _RefLayerArray
    from nam.models.wavenet._layer_array import _Layer as _RefLayer
    from nam.models.wavenet._wavenet_wrapper import WaveNet as _RefWaveNetWrapper

    net_ref = cast(_RefWaveNetWrapper, model_ref.net)
    wavenet_ref = net_ref._net
    layer_array_ref = cast(_RefLayerArray, wavenet_ref._layer_arrays[0])

    module_pairs: list[tuple[torch.nn.Module | None, torch.nn.Module]] = [
        (layer_array_ref._rechannel, model.input_rechannel)
    ]
    for layer_ref, block in zip(layer_array_ref._layers, model.conv_blocks):
        layer_ref = cast(_RefLayer, layer_ref)
        block = cast(ResidualConvBlock, block)
        module_pairs.extend(
            [
                (layer_ref.conv, block.conv),
                (layer_ref.input_mixer, block.input_mixer),
                (layer_ref.layer1x1, block.residual_mixer),
            ]
        )
    module_pairs.append((layer_array_ref._head_rechannel, model.head))

    params_ref = []
    params = []
    for src, dst in module_pairs:
        if src is None:
            raise ValueError("Reference layer is missing a required submodule.")
        dst.load_state_dict(src.state_dict())
        for name, param in src.named_parameters():
            params_ref.append(param)
            params.append(dst.get_parameter(name))
    return params_ref, params


@pytest.fixture
def nam_a2_orig(mode: Literal["lite", "full"]):
    """Load the reference NAM model with the A2 full configuration."""
    config_path = Path(__file__).parent / "configs" / f"config_a2_{mode}.json"
    with open(config_path, "r") as f:
        config = json.load(f)
    model = _NAMLightningModule.init_from_config(config)
    # Set config to the model's config attribute for later use
    model.config = config["net"]["config"]
    return model


@pytest.fixture(
    params=[
        pytest.param((1, 1), id="minimum"),
        pytest.param((1, 137), id="first"),
        pytest.param((2, 137), id="intermediate"),
    ]
)
def nam_inputs(request, nam_a2_orig):
    batch_size, valid_length = request.param
    length = nam_a2_orig.net.receptive_field + valid_length - 1
    x = torch.randn(batch_size, 1, length)
    return x, valid_length


@pytest.mark.parametrize("mode", ["lite", "full"])
class TestNAM:
    def test_config(self, mode, nam_a2_orig):
        """Test that NAM.create_a2 creates a model with the correct configuration."""
        model = NAM.create_a2(mode)

        # Parameter count check
        assert count_params(model) == count_params(nam_a2_orig), (
            f"Parameter count mismatch for mode '{mode}': {count_params(model)} != {count_params(nam_a2_orig)}"
        )

        # Config check
        assert model.config["n_channels"] == nam_a2_orig.config["layers_configs"][0]["channels"]
        assert model.config["dilations"] == nam_a2_orig.config["layers_configs"][0]["dilations"]
        assert model.config["conv_kernel_sizes"] == nam_a2_orig.config["layers_configs"][0]["kernel_sizes"]
        assert model.config["head_kernel_size"] == nam_a2_orig.config["layers_configs"][0]["head"]["kernel_size"]
        assert model.config["output_scale"] == nam_a2_orig.config["head_scale"]

    def test_forward(self, mode, nam_a2_orig, nam_inputs):
        model = NAM.create_a2(mode)
        sync_weights(nam_a2_orig, model)
        x, valid_length = nam_inputs

        out_ref = nam_a2_orig(x[:, 0, :], pad_start=False)
        out = model(x)

        assert out.shape == (x.shape[0], 1, valid_length)
        torch.testing.assert_close(out[:, 0, :], out_ref, rtol=1e-5, atol=1e-6)

    def test_backward(self, mode, nam_a2_orig, nam_inputs):
        model = NAM.create_a2(mode)
        params_ref, params = sync_weights(nam_a2_orig, model)
        x, _ = nam_inputs
        x.requires_grad_()

        out_ref = nam_a2_orig(x[:, 0, :], pad_start=False)
        out = model(x)
        grad_outputs_ref = torch.randn_like(out_ref)
        grad_outputs = grad_outputs_ref[:, None, :]

        grads_ref = torch.autograd.grad(out_ref, [x, *params_ref], grad_outputs_ref, allow_unused=True)
        grads = torch.autograd.grad(out, [x, *params], grad_outputs, allow_unused=True)
        for grad_ref, grad in zip(grads_ref, grads):
            if grad_ref is None:
                assert grad is None
            else:
                torch.testing.assert_close(grad, grad_ref, rtol=1e-5, atol=1e-5)

    def test_short_input(self, mode):
        """Test that NAM raises an error for inputs shorter than the receptive field."""
        model = NAM.create_a2(mode)
        short_length = model.receptive_field - 1
        x_short = torch.randn(1, 1, short_length)

        with pytest.raises(ValueError, match="Input length must be at least"):
            model(x_short)
