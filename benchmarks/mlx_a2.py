"""Benchmark A2 Full on an Apple GPU. Run from the repository root with
    uv run --with mlx==0.33.0 python benchmarks/mlx_a2.py
All variants use the same FP32 weights, synthetic clips, MSE and Adam.
"""

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from supernam.model.a2_config import DILATIONS, KERNELS, SHRINK


def data(batch, samples):
    rng = np.random.default_rng(83)

    def layer(ci, co, k, bias=True):
        w = rng.uniform(-1, 1, (co, k, ci)).astype(np.float32) / np.float32((ci * k) ** 0.5)
        return [w, np.zeros(co, dtype=np.float32)] if bias else [w]

    weights = [layer(1, 8, 1, False)]
    for k in KERNELS:
        weights.extend([layer(1, 8, 1, False), layer(8, 8, k), layer(8, 8, 1)])
    weights.append(layer(8, 1, 16))
    x = rng.normal(size=(batch, samples + SHRINK, 1)).astype(np.float32)
    y = rng.normal(size=(batch, samples, 1)).astype(np.float32)
    return weights, x, y


def mlx_model(weights, optimized):
    import mlx.core as mx

    from supernam.model.mlx_a2 import A2

    model = A2(optimized=optimized)
    for layer, values in zip(model.layers, weights, strict=True):
        layer.weight = mx.array(values[0])
        if len(values) == 2:
            layer.bias = mx.array(values[1])
    return model


def torch_model(weights):
    import torch

    from supernam.model.nam import NAM

    model = NAM(8, list(DILATIONS), list(KERNELS))
    with torch.no_grad():
        for param, v in zip(model.parameters(), (v for layer in weights for v in layer), strict=True):
            param.copy_(torch.from_numpy(v.swapaxes(1, 2) if v.ndim == 3 else v))
    return model


def mlx_step(dataset, optimized, compiled):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn

    mx.set_default_device(mx.gpu)
    weights, x, y = dataset
    x, y = mx.array(x), mx.array(y)
    model = mlx_model(weights, optimized)
    grad = nn.value_and_grad(model, lambda m, x, y: mx.mean((m(x) - y) ** 2))
    adam = optim.Adam(learning_rate=0.001, bias_correction=True)
    adam.init(model.trainable_parameters())
    state = [model.state, adam.state]
    mx.eval(state, x, y)

    def step(x, y):
        loss, g = grad(model, x, y)
        adam.update(model, g)
        return loss

    run = mx.compile(step, inputs=state, outputs=state) if compiled else step

    def measure(n):
        for _ in range(n):
            loss = run(x, y)
            mx.async_eval(state, loss)
        mx.eval(state, loss)
        mx.synchronize()
        return loss.item()

    return measure


def torch_step(dataset, compiled):
    import torch

    weights, x, y = dataset
    model = torch_model(weights).to("mps")
    x, y = [torch.from_numpy(a.swapaxes(1, 2)).to("mps") for a in (x, y)]
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    run = torch.compile(model, fullgraph=True, dynamic=False) if compiled else model
    torch.mps.synchronize()

    def measure(n):
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(run(x), y)
            loss.backward()
            opt.step()
        torch.mps.synchronize()
        return loss.item()

    return measure


def main():
    import mlx.core as mx
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--models", nargs="+", choices=["stock", "metal", "torch"], default=["stock", "metal", "torch"])
    args = parser.parse_args()
    if min(args.batch, args.samples, args.warmup, args.groups, args.steps) < 1:
        parser.error("Shapes and timing counts must be positive")
    mx.set_default_device(mx.gpu)
    dataset = data(args.batch, args.samples)
    print(f"MLX {mx.__version__}, PyTorch {torch.__version__}, x {dataset[1].shape}, y {dataset[2].shape}", flush=True)
    runs = {}
    for name in args.models:
        if name == "torch":
            runs[name] = torch_step(dataset, not args.eager)
        else:
            runs[name] = mlx_step(dataset, name == "metal", not args.eager)
    times = {name: [] for name in runs}
    initial = []
    for name, run in runs.items():
        start = perf_counter()
        initial.append(run(1))
        print(f"{name} first {perf_counter() - start:.3f} s, loss {initial[-1]:.9f}", flush=True)
    np.testing.assert_allclose(initial, initial[0], rtol=1e-5)
    for run in runs.values():
        run(args.warmup)
    for group in range(args.groups):
        names = list(runs)
        for name in names[group % len(names) :] + names[: group % len(names)]:
            start = perf_counter()
            loss = runs[name](args.steps)
            ms = (perf_counter() - start) * 1000 / args.steps
            assert np.isfinite(loss)
            times[name].append(ms)
            print(f"{name} group {group + 1} {ms:.2f} ms/step, loss {loss:.9f}", flush=True)
    for name, values in times.items():
        print(f"{name} median {median(values):.2f} ms/step, range {min(values):.2f}–{max(values):.2f}")


if __name__ == "__main__":
    main()
