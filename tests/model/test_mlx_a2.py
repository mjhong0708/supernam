"""Cross-check the optional Metal training path against PyTorch on CPU."""

import numpy as np
import pytest
import torch

from supernam.model.nam import NAM

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Requires Apple Metal", allow_module_level=True)

from supernam.model.mlx_a2 import A2, DILATIONS, KERNELS, SHRINK


@pytest.mark.parametrize("batch,samples", [(1, 1), (2, 257)])
def test_a2_metal(batch, samples):
    # Include the smallest head and a partial last SIMD tile and reduction chunk.
    mx.set_default_device(mx.gpu)
    ref = NAM(8, list(DILATIONS), list(KERNELS))
    model = A2()
    model_layers = [ref.input_rechannel]
    for block in ref.conv_blocks:
        model_layers.extend([block.input_mixer, block.conv, block.residual_mixer])
    model_layers.append(ref.head)
    for layer, source in zip(model.layers, model_layers, strict=True):
        layer.weight = mx.array(source.weight.detach().transpose(1, 2).contiguous().numpy())
        if source.bias is not None:
            layer.bias = mx.array(source.bias.detach().numpy())

    x = torch.randn(batch, 1, samples + SHRINK, requires_grad=True)
    y = ref(x)
    upstream = torch.randn_like(y)
    y.backward(upstream)
    x_mx = mx.array(x.detach().transpose(1, 2).numpy())
    g_mx = mx.array(upstream.transpose(1, 2).numpy())

    def objective(params, signal, g):
        model.update(params)
        pred = model(signal)
        return mx.sum(pred * g), pred

    params = model.parameters()
    check = mx.compile(mx.value_and_grad(objective, argnums=(0, 1)))
    (_, pred), (grads, dx) = check(params, x_mx, g_mx)
    model.update(params)
    mx.eval(pred, grads, dx)
    np.testing.assert_allclose(np.array(pred), y.detach().transpose(1, 2).numpy(), atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(np.array(dx), x.grad.transpose(1, 2).numpy(), atol=2e-6, rtol=2e-5)
    for i, (layer_grad, source) in enumerate(zip(grads["layers"], model_layers, strict=True)):
        for name, parameter in source.named_parameters():
            # The final residual output does not feed the head.
            expected = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
            if name == "weight":
                expected = expected.transpose(1, 2)
            np.testing.assert_allclose(
                np.array(layer_grad[name]), expected.numpy(), atol=2e-5, rtol=2e-4, err_msg=f"{i}.{name}"
            )
