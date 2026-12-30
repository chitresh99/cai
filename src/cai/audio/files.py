"""Keep sound that cai has made as WAV."""

import wave
from pathlib import Path

import numpy as np

from cai.files import complete


def save(sound: np.ndarray, rate: int, path: Path) -> None:
    """Rows are channels, from -1 to 1."""
    with complete(path) as partial, wave.open(str(partial), "wb") as file:
        file.setnchannels(sound.shape[0])
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((sound.T.clip(-1, 1) * 32767).astype("<i2").tobytes())
