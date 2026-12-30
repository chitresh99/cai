"""One board of the catalogue: what a style does to words, a colour flip and a photograph.

Everything in it comes with cai. STYLE=blood cai look docs/styles/edit.py --at 0.6 1.6 2.6 3.6,
or run docs/styles/sheet.py to draw all the boards.
"""

import os

from cai import Pic, Project, Style

PHOTO = "../../src/cai/surfaces/marble.jpg"  # Poly Haven, CC0


def edit() -> Project:
    name = os.environ.get("STYLE", "blood")
    style = Style.named(name)
    p = Project(size="wide", fps=30, style=style)
    p.surface(style.deep, 0, 1)
    p.rows(name.upper(), 0, 1, count=3, solid=(1,))
    flip = style.turns()[0]
    p.page(["FLIP"], [1], 2, back=flip.back, ink=flip.ink or None)
    tint = f"{style.dark} {style.deep} {style.accent} {style.light}"
    p.shot(Pic(PHOTO, tint=tint), 2, 3, hit=0)
    p.page(["WORDS"], [3], 4, back=style.deep, ink=style.light)
    return p
