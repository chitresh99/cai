"""Write down what is said in a file, with the time of every word."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from cai.audio.names import WHISPERS
from cai.engine import cache
from cai.errors import CaiError, unknown_name
from cai.extras import models, package, unreachable
from cai.files import complete
from cai.text.captions import Word

_RATE = 16000  # what the model listens at


def transcribe(path: Path, language: str | None = None, model: str = "small") -> list[Word]:
    """Every word in order, in seconds on the clock of the file's picture. Cached."""
    from cai.media.files import require

    if model not in WHISPERS:
        raise unknown_name("model", model, WHISPERS)
    require(path)
    runtime: Any = package("faster_whisper", "speech")
    # Listening again takes minutes, so only a change to this file asks for it.
    here = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key = cache.key_of(cache.identify(path), language, model, here, version("faster-whisper"))
    entry = cache.entry("speech", key, ".json")
    if cache.find(entry):
        return [Word(*word) for word in json.loads(entry.read_text())]
    sound = _listen(path)
    print(f"Transcribing {path.name}, once", file=sys.stderr)
    try:
        segments, _ = _load(runtime, model).transcribe(
            sound,
            language=language,
            word_timestamps=True,
            vad_filter=True,  # or music and silence are heard as words
            condition_on_previous_text=False,  # or one mistake is repeated to the end
        )
    except ValueError as error:
        raise CaiError("E007", f"{error}", fix='use a code such as language="en"') from error
    found = [
        Word(round(float(word.start), 3), round(float(word.end), 3), word.word.strip())
        for segment in segments
        for word in segment.words or ()
        if word.word.strip()
    ]
    with complete(entry) as partial:
        partial.write_text(json.dumps(found, ensure_ascii=False))
    return found


def _load(runtime: Any, model: str) -> Any:
    """The model, from this machine if it is there."""
    folder = str(models())
    try:
        return runtime.WhisperModel(
            model, device="cpu", compute_type="int8", download_root=folder, local_files_only=True
        )
    except (OSError, ValueError, RuntimeError):  # not here, or only part of it
        print(f"Fetching the {model} speech model, once", file=sys.stderr)
    try:
        return runtime.WhisperModel(model, device="cpu", compute_type="int8", download_root=folder)
    except (OSError, ValueError, RuntimeError) as error:
        raise unreachable(f"whisper {model}", str(error).split("\n")[0]) from error


def _listen(path: Path) -> np.ndarray:
    from cai.audio.decode import read, resample

    return resample(read(path), _RATE).mean(axis=0).astype(np.float32)
