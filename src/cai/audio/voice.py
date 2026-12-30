"""A voice that reads a line, made on this machine by Kokoro."""

import hashlib
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from cai.audio.files import save
from cai.engine import cache
from cai.errors import unknown_name
from cai.extras import Model, fetch, package

_FROM = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
_MODEL = Model(
    "kokoro-v1.0.onnx",
    _FROM + "kokoro-v1.0.onnx",
    "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
)
_VOICES = Model(
    "voices-v1.0.bin",
    _FROM + "voices-v1.0.bin",
    "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
)
# The first letter of a voice is its language.
LANGUAGES = {
    "a": ("en-us", "en"),
    "b": ("en-gb", "en"),
    "e": ("es", "es"),
    "f": ("fr-fr", "fr"),
    "h": ("hi", "hi"),
    "i": ("it", "it"),
    "p": ("pt-br", "pt"),
}


def speak(text: str, voice: str, speed: float) -> Path:
    """The line as a sound file, without silence at either end. Made once."""
    runtime = package("kokoro_onnx", "voice")
    here = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key = cache.key_of(text, voice, speed, here, version("kokoro-onnx"))
    path = cache.entry("voice", key, ".wav")
    if cache.find(path):
        return path
    reader = _load(runtime)
    names = [name for name in reader.get_voices() if name[0] in LANGUAGES]
    if voice not in names:
        raise unknown_name("voice", voice, names)
    print(f"Reading {text[:40]!r}, once", file=sys.stderr)
    sound, rate = reader.create(text, voice=voice, speed=speed, lang=LANGUAGES[voice[0]][0])
    loud = np.flatnonzero(np.abs(sound) > 0.01)
    if loud.size:
        edge = round(0.02 * rate)
        sound = sound[max(0, loud[0] - edge) : loud[-1] + 4 * edge]
    save(np.asarray(sound, np.float32)[None], rate, path)
    return path


@lru_cache(1)
def _load(runtime: Any) -> Any:
    return runtime.Kokoro(str(fetch(_MODEL)), str(fetch(_VOICES)))
