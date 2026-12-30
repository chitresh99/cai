"""The measurements that describe a style, and how to compare them."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Study = dict[str, Any]


@dataclass(frozen=True)
class Trait:
    name: str
    group: str
    label: str
    get: Callable[[Study], float | str | None]
    form: str = "{:.2f}"
    near: float = 0.0  # values this close are the same
    share: float = 0.0  # or this close as a share of their size
    low: str = "too low"
    high: str = "too high"

    def show(self, value: float | str) -> str:
        return value if isinstance(value, str) else self.form.format(value)

    def slack(self, *values: float) -> float:
        return max(self.near, self.share * max(abs(value) for value in values))


def _rate(kind: str) -> Callable[[Study], float]:
    def get(study: Study) -> float:
        marks = study["motion"]["marks"]
        return 10 * sum(mark["kind"] == kind for mark in marks) / study["duration"]

    return get


def _beats(key: str) -> Callable[[Study], float | None]:
    def get(study: Study) -> float | None:
        beats = study["beats"]
        sure = beats and beats["confidence"] >= 0.5
        return beats[key] if sure else None

    return get


def _soft(study: Study) -> float | None:
    cuts = study["cuts"]
    return sum(cut["kind"] != "hard" for cut in cuts) / len(cuts) if cuts else None


TRAITS = (
    Trait("average_shot", "Pacing", "average shot", lambda s: s["pacing"]["average_shot"],
          "{:.2f}s", 0.1, 0.2, "too fast", "too slow"),
    Trait("cuts_per_second", "Pacing", "cuts a second", lambda s: s["pacing"]["cuts_per_second"],
          near=0.1, share=0.2, low="too few", high="too many"),
    Trait("pace_change", "Pacing", "pace over time", lambda s: s["pacing"]["change"]),
    Trait("cuts_on_beat", "Beats", "cuts on a beat", _beats("cuts_on_beat"),
          "{:.0%}", 0.15, low="too loose", high="tighter"),
    Trait("bpm", "Beats", "tempo", _beats("bpm"), "{:.0f} bpm", 4, 0.04, "slower", "faster"),
    Trait("motion", "Motion", "strength", lambda s: s["motion"]["strength"],
          near=0.05, share=0.35, low="too still", high="too busy"),
    Trait("direction", "Motion", "main direction", lambda s: s["motion"]["direction"]),
    Trait("punches", "Motion", "punch-ins in 10s", _rate("punch"),
          "{:.1f}", 1.0, 0.35, "too few", "too many"),
    Trait("shakes", "Motion", "shakes in 10s", _rate("shake"),
          "{:.1f}", 1.5, 0.35, "too few", "too many"),
    Trait("whips", "Motion", "whips in 10s", _rate("whip"),
          "{:.1f}", 1.0, 0.35, "too few", "too many"),
    Trait("transitions", "Cuts", "with a transition", _soft,
          "{:.0%}", 0.15, low="too few", high="too many"),
    Trait("flashes", "Cuts", "flashes in 10s", lambda s: 10 * len(s["flashes"]) / s["duration"],
          "{:.1f}", 1.0, 0.35, "too few", "too many"),
    Trait("saturation", "Colour", "saturation", lambda s: s["color"]["saturation"],
          near=0.06, share=0.2, low="too pale", high="too vivid"),
    Trait("contrast", "Colour", "contrast", lambda s: s["color"]["contrast"],
          near=0.1, share=0.15, low="too flat", high="too hard"),
    Trait("black_level", "Colour", "black level", lambda s: s["color"]["black_level"],
          near=0.04, low="blacks too deep", high="blacks too raised"),
    Trait("warmth", "Colour", "warmth", lambda s: s["color"]["warmth"],
          "{:+.2f}", 0.08, low="too cold", high="too warm"),
    Trait("grain", "Colour", "grain", lambda s: s["color"]["grain"],
          "{:.1f}", 0.8, 0.35, "too clean", "too grainy"),
    Trait("look", "Colour", "closest look", lambda s: s["color"]["closest_look"]),
    Trait("text_share", "Text", "time with text", lambda s: s["text"]["share"],
          "{:.0%}", 0.2, low="too little", high="too much"),
    Trait("text_middle", "Text", "height on screen", lambda s: s["text"]["middle"],
          "{:.0%} down", 0.08, low="too high up", high="too low down"),
    Trait("text_height", "Text", "size of a line", lambda s: s["text"]["height"],
          "{:.1%}", 0.015, 0.35, "too small", "too large"),
    Trait("aspect", "Format", "shape", lambda s: s["aspect"]),
)  # fmt: skip


def common(studies: dict[str, Study]) -> dict[str, Any]:
    """What several videos share, and where they go their own way."""
    shared: dict[str, Any] = {}
    differs: dict[str, Any] = {}
    for trait in TRAITS:
        values = {name: trait.get(study) for name, study in studies.items()}
        known = [value for value in values.values() if value is not None]
        if len(known) < len(values) or not known:
            if known:  # some have it and some do not
                differs[trait.name] = values
            continue
        numbers = [value for value in known if isinstance(value, (int, float))]
        if len(numbers) == len(known):
            low, high = min(numbers), max(numbers)
            alike = high - low <= 2 * trait.slack(low, high)
            row = {"low": round(low, 3), "high": round(high, 3)}
            row["mean"] = round(sum(numbers) / len(numbers), 3)
        else:
            alike, row = len(set(known)) == 1, {"value": known[0]}
        if alike:
            shared[trait.name] = row
        else:
            differs[trait.name] = values
    return {"shared": shared, "differs": differs}


def compare(study: Study, references: list[Study]) -> list[dict[str, Any]]:
    """Each trait beside the range of the references, and a word on how it fits."""
    rows: list[dict[str, Any]] = []
    for trait in TRAITS:
        value = trait.get(study)
        known = [found for one in references if (found := trait.get(one)) is not None]
        if value is None or not known:
            continue
        numbers = [one for one in known if isinstance(one, (int, float))]
        if isinstance(value, str) or len(numbers) < len(known):
            options = sorted({str(one) for one in known})
            fits = value in options
            word, said = "ok" if fits else "different", " or ".join(options)
        else:
            low, high = min(numbers), max(numbers)
            slack = trait.slack(low, high) / 2
            fits = low - slack <= value <= high + slack
            word = "ok" if fits else (trait.low if value < low else trait.high)
            said = trait.show(low)
            if trait.show(high) != said:
                said += f" to {trait.show(high)}"
        rows.append(
            {
                "trait": trait.name,
                "group": trait.group,
                "label": trait.label,
                "value": value,
                "references": said,
                "fits": fits,
                "verdict": word,
                "line": f"{trait.group:8} {trait.label} {trait.show(value)}, references {said}",
            }
        )
    return rows
