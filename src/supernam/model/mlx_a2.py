"""FP32 A2 training on Apple GPUs with MLX.

Use MLX's channels-last layout, (batch, time, 1). Both paths have identical
parameter trees, so a checkpoint can be loaded with either implementation.
The custom Metal path supports first-order reverse-mode differentiation.
"""

from functools import lru_cache

import mlx.core as mx
from mlx import nn

from .a2_config import DILATIONS, KERNELS, SHRINK

# An Apple SIMD group holds eight time positions by eight channels. Each lane
# owns two adjacent channels. Keep invalid rows zero through the matrix ops.
_TILE = """
    const uint lane = thread_index_in_simdgroup;
    const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint col = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const uint t = (thread_position_in_grid.x >> 5) * 8 + row;
    const uint batch = thread_position_in_grid.y;
"""
_HEADER = """
#include <metal_simdgroup_matrix>
using Tile = metal::simdgroup_float8x8;
inline void put_pair(thread Tile &tile, float a, float b) {
    tile.thread_elements()[0] = a;
    tile.thread_elements()[1] = b;
}
"""

# MLX Conv1d weights are [output, tap, input]. In the forward pass we
# multiply by the transpose of each tap. No im2col buffer is required.
_FORWARD = (
    _TILE
    + """
    const uint n = h_shape[1] - (K - 1) * D;
    const uint offset = (batch * n + t) * 8 + col;
    const uint last = (batch * h_shape[1] + t + (K - 1) * D) * 8 + col;
    Tile z = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    Tile a, w;
    for (uint k = 0; k < K; ++k) {
        uint i = (batch * h_shape[1] + t + k * D) * 8 + col;
        put_pair(a, t<n ? h[i] : 0.f, t<n ? h[i+1] : 0.f);
        uint j = (col * K + k) * 8 + row;
        put_pair(w, weight[j], weight[j + K * 8]);
        simdgroup_multiply_accumulate(z, a, w, z);
    }
    float sample = t<n ? x[(batch+1)*x_shape[1]-n+t] : 0.f;
    for (uint i=0; i<2; ++i) {
        float v = z.thread_elements()[i] + bias[col+i] + sample * mix[col+i];
        float u = v > 0.f ? v : v * 0.01f;
        z.thread_elements()[i] = u;
        if (t<n) act[offset+i] = u;
    }
    put_pair(w, res[col*8+row], res[(col+1)*8+row]);
    Tile y = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_multiply_accumulate(y, z, w, y);
    if (t<n) {
        for (uint i=0; i<2; ++i)
            next_h[offset+i] = h[last+i] + (y.thread_elements()[i] + rb[col+i]);
    }
"""
)
_DZ = (
    _TILE
    + """
    const uint n = act_shape[1];
    const uint offset = (batch * n + t) * 8 + col;
    Tile g, w;
    put_pair(g, t<n ? dh[offset] : 0.f, t<n ? dh[offset+1] : 0.f);
    put_pair(w, res[row*8+col], res[row*8+col+1]);
    Tile z = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_multiply_accumulate(z, g, w, z);
    if (t<n) {
        for (uint i=0; i<2; ++i)
            dz[offset+i] = (z.thread_elements()[i]+da[offset+i]) * (act[offset+i]>0.f ? 1.f : 0.01f);
    }
"""
)
_DH = (
    _TILE
    + """
    const uint n = dz_shape[1];
    const uint length = n + (K - 1) * D;
    Tile g, w;
    Tile z = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k=0; k<K; ++k) {
        uint v = t - k*D;  // Underflow also fails the unsigned bounds check.
        uint j = (batch*n+v)*8+col;
        put_pair(g, v<n ? dz[j] : 0.f, v<n ? dz[j+1] : 0.f);
        uint i = (row*K+k)*8+col;
        put_pair(w, weight[i], weight[i+1]);
        simdgroup_multiply_accumulate(z, g, w, z);
    }
    if (t<length) {
        uint v = t - (K-1)*D;
        for (uint i=0; i<2; ++i)
            out[(batch*length+t)*8+col+i] = z.thread_elements()[i] +
                (v<n ? dh[(batch*n+v)*8+col+i] : 0.f);
    }
"""
)

# Compute dW = gradient.T @ input for a chunk of time. The 6- and 15-tap
# convolutions can reuse each gradient tile across three adjacent taps.
_DW = (
    _TILE
    + """
    const uint n = grad_shape[1];
    const uint chunk = thread_position_in_grid.x >> 5;
    const uint tap = thread_position_in_grid.z * TAPS;
    const uint start = chunk * CHUNK;
    const uint end = min(start + CHUNK, n);
    Tile partial[TAPS];
    for (uint s=0; s<TAPS; ++s)
        partial[s] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    Tile a, b;
    for (uint t0=start; t0<end; t0+=8) {
        uint i = (batch*n+t0)*8;
        if (t0+8<=end) {
            simdgroup_load(a, grad+i, 8, ulong2(0), true);
        } else {
            put_pair(a, t0+col<end ? grad[i+col*8+row] : 0.f,
                        t0+col+1<end ? grad[i+(col+1)*8+row] : 0.f);
        }
        #pragma unroll
        for (uint s=0; s<TAPS; ++s) {
            uint j = (batch*inp_shape[1]+t0+(tap+s)*D)*8;
            if (t0+8<=end)
                simdgroup_load(b, inp+j, 8);
            else
                put_pair(b, t0+row<end ? inp[j+row*8+col] : 0.f,
                            t0+row<end ? inp[j+row*8+col+1] : 0.f);
            simdgroup_multiply_accumulate(partial[s], a, b, partial[s]);
        }
    }
    uint idx = ((batch * ((n+CHUNK-1)/CHUNK) + chunk)*K+tap)*64;
    for (uint s=0; s<TAPS; ++s)
        simdgroup_store(partial[s], result+idx+s*64, 8);
"""
)


def _kernel(name, inputs, outputs, source):
    return mx.fast.metal_kernel(
        name="a2_" + name, input_names=inputs.split(), output_names=outputs.split(), header=_HEADER, source=source
    )


_forward = _kernel("forward", "h x mix weight bias res rb", "next_h act", _FORWARD)
_dz = _kernel("activation_grad", "act dh da res", "dz", _DZ)
_dh = _kernel("input_grad", "dz dh weight", "out", _DH)
_dw = _kernel("weight_grad", "inp grad", "result", _DW)


def _launch(kernel, inputs, shape, k, d, outputs=1):
    b, n, _ = shape
    return kernel(
        inputs=inputs,
        template=[("K", k), ("D", d)],
        grid=(((n + 7) // 8) * 32, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[shape] * outputs,
        output_dtypes=[mx.float32] * outputs,
    )


def _weight_grad(h, g, k, d):
    chunk = 256
    taps = 3 if k % 3 == 0 else 1
    b, n, _ = g.shape
    tiles = (n + chunk - 1) // chunk
    (partials,) = _dw(
        inputs=[h, g],
        template=[("K", k), ("D", d), ("CHUNK", chunk), ("TAPS", taps)],
        grid=(tiles * 32, b, k // taps),
        threadgroup=(128, 1, 1),
        output_shapes=[(b * tiles, k, 8, 8)],
        output_dtypes=[mx.float32],
    )
    return partials.sum(0).transpose(1, 0, 2)


@lru_cache
def _block(k, d):
    @mx.custom_function
    def apply(h, x, mix, w, b, r, c):
        shape = (h.shape[0], h.shape[1] - (k - 1) * d, 8)
        return tuple(_launch(_forward, [h, x, mix, w, b, r, c], shape, k, d, 2))

    @apply.vjp
    def backward(primals, cotangents, outputs):
        h, x, mix, w, _b, r, _c = primals
        dh, da = cotangents
        _, act = outputs
        # The activation contributes to both the residual and the output head.
        # MLX has already padded the head gradient through the suffix slice.
        (dz,) = _launch(_dz, [act, dh, da, r], act.shape, 1, 1)
        (grad_h,) = _launch(_dh, [dz, dh, w], h.shape, k, d)
        n = act.shape[1]
        dmix = (dz * x[:, -n:, :]).sum((0, 1)).reshape(mix.shape)
        dx = (dz * mix.reshape(8)).sum(-1, keepdims=True)
        dx = mx.pad(dx, [(0, 0), (x.shape[1] - n, 0), (0, 0)])
        dw = _weight_grad(h, dz, k, d)
        dr = _weight_grad(act, dh, 1, 1)
        return grad_h, dx, dmix, dw, dz.sum((0, 1)), dr, dh.sum((0, 1))

    return apply


class A2(nn.Module):
    """A2 Full, including the 16-tap head. Use optimized=False as an MLX reference."""

    def __init__(self, optimized=True, output_scale=0.01):
        super().__init__()
        self.optimized = optimized
        self.output_scale = output_scale
        self.layers = [nn.Conv1d(1, 8, 1, bias=False)]
        for k, d in zip(KERNELS, DILATIONS, strict=True):
            self.layers.extend([nn.Conv1d(1, 8, 1, bias=False), nn.Conv1d(8, 8, k, dilation=d), nn.Conv1d(8, 8, 1)])
        self.layers.append(nn.Conv1d(8, 1, 16))

    def __call__(self, x):
        if x.ndim != 3 or x.shape[-1] != 1 or not x.shape[0] or x.shape[1] <= SHRINK:
            raise ValueError(f"Expected (batch, time, 1) with at least {SHRINK + 1} input samples")
        if x.dtype != mx.float32:
            raise TypeError("A2 requires FP32 input")
        n = x.shape[1] - SHRINK + 15
        h = x * self.layers[0].weight.reshape(8) if self.optimized else self.layers[0](x)
        head = mx.zeros((x.shape[0], n, 8))
        for i, (k, d) in enumerate(zip(KERNELS, DILATIONS, strict=True)):
            mix, conv, res = self.layers[3 * i + 1 : 3 * i + 4]
            if self.optimized:
                h, act = _block(k, d)(h, x, mix.weight, conv.weight, conv.bias, res.weight, res.bias)
            else:
                z = conv(h)
                v = z + mix(x[:, -z.shape[1] :, :])
                act = mx.where(v > 0, v, 0.01 * v)
                h = h[:, -act.shape[1] :, :] + res(act)
            head = head + act[:, -n:, :]
        return self.layers[-1](head) * self.output_scale
