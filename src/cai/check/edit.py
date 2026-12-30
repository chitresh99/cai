"""Check an edit without rendering it."""

from dataclasses import replace
from pathlib import Path

from cai.check.effects import unsteady
from cai.check.faces import covered
from cai.check.finding import Finding, from_error
from cai.check.pictures import flashes
from cai.check.speech import cut_words
from cai.check.text import text
from cai.check.timeline import beats, enlarged, gaps
from cai.compile import compile_project, load
from cai.errors import CaiError
from cai.text.clip import TextClip


def check_edit(path: Path) -> list[Finding]:
    """Everything wrong with an edit, errors first, then in order of time.

    A mistake that stops the edit from compiling is found alone, since the rest depends on it.
    """
    try:
        project = load(path)
        plan = compile_project(project, path.resolve().parent)
    except CaiError as error:
        return [from_error(error)]
    places = {layer.name: layer.location for layer in project.layers}
    found = unsteady(plan)
    if any(finding.code == "E010" for finding in found):
        return found  # the frames cannot be drawn
    try:
        found += [
            *gaps(plan, places),
            *beats(plan, project, places),
            *enlarged(plan, places),
            *cut_words(plan, project),
            *text(plan, project),
            *covered(plan, {c.name: c for c in project.layers if isinstance(c, TextClip)}),
            *flashes(plan),
        ]
    except CaiError as error:
        found.append(from_error(error))
    found.sort(key=lambda one: (not one.error, one.time or 0, one.code))
    return _once(found, {c.name for c in project.layers if isinstance(c, TextClip) and c.spoken})


def _once(found: list[Finding], captions: set[str]) -> list[Finding]:
    """The captions of a p.captions() share one place and look, so say what is wrong once."""
    kept: list[Finding] = []
    more: dict[tuple[str, str | None], int] = {}
    for one in found:
        key = one.code, one.location
        if one.layer in captions:
            more[key] = more.get(key, -1) + 1
            if more[key]:
                continue
        kept.append(one)
    return [
        replace(one, message=f"{one.message} {count} more caption{'s' * (count > 1)} the same.")
        if one.layer in captions and (count := more[one.code, one.location])
        else one
        for one in kept
    ]
