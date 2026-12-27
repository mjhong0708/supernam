import torch
from torch import nn


class ResidualConvBlock(nn.Module):
    def __init__(self, n_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.input_mixer = nn.Conv1d(in_channels=1, out_channels=n_channels, kernel_size=1, bias=False)
        self.activation = nn.LeakyReLU(negative_slope=0.01)
        self.conv = nn.Conv1d(
            in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size, dilation=dilation
        )
        self.residual_mixer = nn.Conv1d(in_channels=n_channels, out_channels=n_channels, kernel_size=1)

        self.receptive_field = (kernel_size - 1) * dilation + 1

    def forward(self, h: torch.Tensor, x: torch.Tensor, n_out: int):
        crop = h.shape[2] - (self.receptive_field - 1)

        # Input mixin
        x = x[:, :, -crop:]  # Crop x to match the length of h_conv
        x = x * self.input_mixer.weight.view(1, -1, 1)  # equivalant to `x = self.input_mixer(x)`

        # Convolution C->C
        h_conv = self.conv(h)
        h_acc = self.activation(x + h_conv)  # Accumulated activation for head

        # Residual connection for next layer
        h = h[:, :, -crop:] + self.residual_mixer(h_acc)
        return h, h_acc[:, :, -n_out:]  # Return only the last n_out samples for the head
    