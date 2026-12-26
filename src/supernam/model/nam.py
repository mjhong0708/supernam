import torch
from torch import nn

from .conv import ResidualConvBlock


class NAM(nn.Module):
    def __init__(self, n_channels: int, dilations: list[int], kernel_sizes: list[int], output_scale: float = 0.01):
        super().__init__()
        self.n_channels = n_channels
        self.dilations = dilations
        self.kernel_sizes = kernel_sizes
        self._check_init_args()

        self.input_rechannel = nn.Conv1d(in_channels=1, out_channels=n_channels, kernel_size=1, bias=False)
        self.conv_blocks = nn.ModuleList([ResidualConvBlock(n_channels, k, d) for k, d in zip(kernel_sizes, dilations)])
        self.head = nn.Conv1d(in_channels=n_channels, out_channels=1, kernel_size=16)
        self.register_buffer("output_scale", torch.tensor(output_scale))

        self.receptive_field = sum((m.receptive_field - 1) for m in self.conv_blocks) + 1  # ty: ignore[unsupported-operator]

    def _check_init_args(self):
        if len(self.dilations) != len(self.kernel_sizes):
            raise ValueError(
                f"Length of dilations ({len(self.dilations)}) must match "
                f"length of kernel_sizes ({len(self.kernel_sizes)})."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_rechannel(x)
        n_out_before_head = x.shape[2] - self.receptive_field + 1

        head_input = torch.zeros(h.shape[0], self.n_channels, n_out_before_head, device=h.device)
        for block in self.conv_blocks:
            h, acc = block(h, x, n_out_before_head)
            head_input = head_input + acc

        out = self.head(head_input)
        out = out * self.output_scale
        return out
