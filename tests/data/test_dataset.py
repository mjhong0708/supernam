import pytest
import torch
from nam.data import Dataset as ReferenceDataset
from nam.data import XYError

from supernam.data.dataset import NAMDataset
from supernam.data.wav import WavData


@pytest.fixture
def signals():
    x = WavData(torch.linspace(-0.8, -0.1, 32), sample_rate=44100)
    y = WavData(torch.linspace(0.1, 0.8, 32), sample_rate=44100)
    return x, y


class TestNAMDataset:
    @pytest.mark.parametrize(
        "receptive_field, window_size, delay",
        [
            pytest.param(1, 1, 0, id="single-samples"),
            pytest.param(5, 7, 0, id="exact-fit"),
            pytest.param(5, 6, 0, id="partial-tail"),
            pytest.param(5, 5, 3, id="positive-delay"),
            pytest.param(5, 5, -3, id="negative-delay"),
            pytest.param(13, 16, 4, id="one-window"),
        ],
    )
    def test_matches_reference(self, signals, receptive_field, window_size, delay):
        x, y = signals
        reference = ReferenceDataset(
            x.data, y.data, nx=receptive_field, ny=window_size, delay=delay, sample_rate=x.sample_rate
        )
        dataset = NAMDataset(x, y, receptive_field=receptive_field, window_size=window_size, delay=delay)

        assert dataset.sample_rate == reference.sample_rate
        assert dataset.n_context == reference.y_offset
        torch.testing.assert_close(dataset.x.data, reference.x, rtol=0, atol=0)
        torch.testing.assert_close(dataset.y.data, reference.y, rtol=0, atol=0)
        assert len(dataset) == len(reference)
        for index in range(len(reference)):
            torch.testing.assert_close(dataset[index], reference[index], rtol=0, atol=0)

        with pytest.raises(IndexError):
            reference[len(reference)]
        with pytest.raises(IndexError):
            dataset[len(reference)]

    def test_rejects_mismatched_lengths(self, signals):
        x, y = signals
        short_y = WavData(y.data[:-1], y.sample_rate)
        with pytest.raises(XYError):
            ReferenceDataset(x.data, short_y.data, nx=5, ny=7, sample_rate=x.sample_rate)
        with pytest.raises(AssertionError, match="Data lengths must match"):
            NAMDataset(x, short_y, receptive_field=5, window_size=7)

    def test_rejects_mismatched_sample_rates(self, signals):
        x, y = signals
        with pytest.raises(AssertionError, match="Sample rates must match"):
            NAMDataset(x, WavData(y.data, 48000), receptive_field=5, window_size=7)

    def test_rejects_negative_index(self, signals):
        dataset = NAMDataset(*signals, receptive_field=5, window_size=7)
        with pytest.raises(IndexError):
            dataset[-1]
