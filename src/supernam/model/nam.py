import json
from pathlib import Path
from typing import Literal, Self

import torch
from lightning.pytorch.core.mixins import HyperparametersMixin
from torch import nn

from .conv import ResidualConvBlock


class NAM(nn.Module, HyperparametersMixin):
    """Neural Amp Modeler (NAM) architecture. Contains only layers used in NAM A2 version."""

    def __init__(
        self,
        n_channels: int,
        dilations: list[int],
        conv_kernel_sizes: list[int],
        head_kernel_size: int = 16,
        output_scale: float = 0.01,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.dilations = dilations
        self.kernel_sizes = conv_kernel_sizes
        self.head_kernel_size = head_kernel_size
        self._check_init_args()
        self.save_hyperparameters()

        # Layers
        self.input_rechannel = nn.Conv1d(in_channels=1, out_channels=n_channels, kernel_size=1, bias=False)
        self.conv_blocks = nn.ModuleList(
            [ResidualConvBlock(n_channels, k, d) for k, d in zip(conv_kernel_sizes, dilations)]
        )
        self.head = nn.Conv1d(in_channels=n_channels, out_channels=1, kernel_size=head_kernel_size)

        self.register_buffer("output_scale", torch.tensor(output_scale))
        self.receptive_field_before_head = sum((m.receptive_field - 1) for m in self.conv_blocks) + 1  # ty:ignore[unsupported-operator]
        self.receptive_field = self.receptive_field_before_head + head_kernel_size - 1

    @classmethod
    def create_a2(cls, model: Literal["lite", "full"] = "full") -> Self:
        """Create a NAM A2 model with predefined configurations."""
        if model == "lite":
            config_path = Path(__file__).parent / "configs" / "A2_lite.json"
        elif model == "full":
            config_path = Path(__file__).parent / "configs" / "A2_full.json"
        else:
            raise ValueError(f"Invalid model type: {model}. Must be 'lite' or 'full'.")

        with open(config_path, "r") as f:
            config = json.load(f)

        return cls.from_config(config)

    @classmethod
    def from_config(cls, config: dict) -> Self:
        """Create a NAM model from a configuration dictionary."""
        return cls(
            n_channels=config["n_channels"],
            dilations=config["dilations"],
            conv_kernel_sizes=config["conv_kernel_sizes"],
            head_kernel_size=config.get("head_kernel_size", 16),
            output_scale=config.get("output_scale", 0.01),
        )

    @property
    def config(self) -> dict:
        return dict(self.hparams)

    def _check_init_args(self):
        if len(self.dilations) != len(self.kernel_sizes):
            raise ValueError(
                f"Length of dilations ({len(self.dilations)}) must match "
                f"length of kernel_sizes ({len(self.kernel_sizes)})."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Check input length
        if x.dim() != 3 or x.size(1) != 1:
            raise ValueError(f"Input tensor must have shape (batch_size, 1, length), got {x.shape}.")
        if x.size(2) < self.receptive_field:
            raise ValueError(f"Input length must be at least {self.receptive_field}, got {x.size(2)}.")

        h = self.input_rechannel(x)
        n_out_before_head = x.shape[2] - self.receptive_field_before_head + 1

        head_input = torch.zeros(h.shape[0], self.n_channels, n_out_before_head, device=h.device)
        for block in self.conv_blocks:
            h, acc = block(h, x, n_out_before_head)
            head_input = head_input + acc

        out = self.head(head_input)
        out = out * self.output_scale
        return out
