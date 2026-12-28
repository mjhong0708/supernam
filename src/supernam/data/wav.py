"""
Audio data processing for NAM model.
"""

from dataclasses import dataclass
from typing import Self

import soundfile as sf
import torch
from torch import Tensor


class InvalidAudioDataError(Exception):
    """Raised when audio data is invalid or cannot be processed."""

    def __init__(self, message: str):
        super().__init__(f"Invalid audio data: {message}")


@dataclass
class WavData:
    """Audio data from single WAV file."""

    data: Tensor
    sample_rate: int
    """The sample rate of the audio data."""

    def __post_init__(self):
        if not self.data.ndim == 1:
            raise InvalidAudioDataError(f"Data must be 1D array. Got {self.data.ndim}D array.")
        if not self.data.dtype == torch.float32:
            raise InvalidAudioDataError("Audio data must be float32.")

    @classmethod
    def from_file(cls, file_path: str) -> Self:
        """Load audio data from WAV file."""

        data, sample_rate = sf.read(file_path)
        data = torch.from_numpy(data).to(torch.float32)
        return cls(data=data, sample_rate=sample_rate)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(data.shape={self.data.shape}, sample_rate={self.sample_rate})"
