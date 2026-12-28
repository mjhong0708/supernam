from .wav import WavData


def apply_delay(x: WavData, y: WavData, delay: int) -> tuple[WavData, WavData]:
    """Apply a delay to the input and output tensors.

    Args:
        x (WavData): Input audio data.
        y (WavData): Output audio data.
        delay (int): Delay in samples. Positive values delay the output, negative values delay the input.

    Returns:
        tuple[WavData, WavData]: The delayed input and output audio data.
    """
    if delay == 0:
        return x, y
    elif delay > 0:
        x_new = x.data[:-delay]
        y_new = y.data[delay:]
    elif delay < 0:
        x_new = x.data[-delay:]
        y_new = y.data[:delay]
    return WavData(data=x_new, sample_rate=x.sample_rate), WavData(data=y_new, sample_rate=y.sample_rate)
