"""A2 Full layer geometry shared by the Apple GPU benchmarks."""

KERNELS = (6,) * 14 + (15, 15) + (6,) * 7
DILATIONS = (1, 3, 7, 17, 41, 101, 239) * 2 + (1, 13) + (1, 3, 7, 17, 41, 101, 239)
SHRINK = sum((k - 1) * d for k, d in zip(KERNELS, DILATIONS, strict=True)) + 15
