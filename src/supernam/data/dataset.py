from torch.utils.data import Dataset

from .utils import apply_delay
from .wav import WavData


class NAMDataset(Dataset):
    def __init__(self, x: WavData, y: WavData, *, delay: int = 0, window_size: int, receptive_field: int):
        super().__init__()
        self.x, self.y = apply_delay(x, y, delay)
        self.delay = delay
        self.window_size = window_size
        self.receptive_field = receptive_field
        self._check_data()

    @property
    def sample_rate(self) -> int:
        """The sample rate of the audio data."""
        return self.x.sample_rate

    @property
    def n_context(self) -> int:
        """The number of context samples required for each input."""
        return self.receptive_field - 1

    def __len__(self) -> int:
        """The number of windows in the dataset."""
        return (len(self.x.data) - self.n_context) // self.window_size

    def __getitem__(self, index: int):
        if not 0 <= index < len(self):
            raise IndexError(f"Index out of range: {index} (len={len(self)})")

        start = index * self.window_size
        end = start + (self.window_size + self.n_context)
        x = self.x.data[start:end]
        y = self.y.data[start + self.n_context : end]
        return x, y

    def _check_data(self):
        assert self.x.sample_rate == self.y.sample_rate, "Sample rates must match."
        assert self.x.data.shape[0] == self.y.data.shape[0], "Data lengths must match."

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(x={self.x}, y={self.y}, "
            f"window_size={self.window_size}, receptive_field={self.receptive_field})"
        )
