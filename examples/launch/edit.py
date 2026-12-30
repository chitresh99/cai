"""The launch film of cai, 15 seconds, drawn and scored by cai. A beat is half a second."""

from stage import HOT, INK, PAPER, ball, stage

from cai import Project, Style, ease

STYLE = Style(dark=INK, light=PAPER, accent=HOT, font="Archivo", weight=700, level=0)
MONO = {"font": "JetBrains Mono", "weight": 500}
CODE = (
    ('p = Project(size="wide")', PAPER),
    ('p.music("groove:12", bpm=120)', PAPER),
    ('p.text("Hello", 0, 2).animate("rise")', HOT),
    ('p.draw("confetti", at=2, until=6)', PAPER),
    ('p.sfx("impact", at=2)', PAPER),
)  # fmt: skip


def edit() -> Project:
    p = Project(size="wide", fps=60, seed=2, style=STYLE, background=PAPER)
    p.music("calm:4 pulse:4 build:4 groove:12 end:6", bpm=120, chords="F G Am7 C",
            drums="four", gain=-3)  # fmt: skip
    p.draw(stage, at=0, until=15)

    def left(text, at, until, x, y, **more):  # noqa: ANN001, ANN003, ANN202
        line = p.text(text, at, until, **more)
        return line.place("center", dx=x + p.wide(line) / 2 - 960, dy=y - 540)

    # Ask.
    ask = left("Make a launch video for cai", 0.5, 2.0, 410, 540, size=54, weight=500, color=PAPER)
    ask.animate("type", by="char", stagger=0.035)
    for n in range(9):
        p.sfx("click", at=0.5 + n * 0.105, gain=-20)
    p.sfx("click", at=1.7, gain=-8)

    # It is written as code.
    p.sfx("whoosh", at=2.1, gain=-14)
    for n, (text, color) in enumerate(CODE):
        line = left(text, 2.2 + n * 0.2, 4.0, 400, 340 + n * 92, size=44, color=color, **MONO)
        line.animate("rise", by="block", duration=0.3)

    # The code is a film.
    p.sfx("whoosh", at=4.1, gain=-14)
    title = p.text("Code in. Video out.", 4.15, 5.8, size=170, color=INK).tracking(-0.035)
    title.place("center", dy=-275).animate("rise", by="word", stagger=0.12)

    # What it is good at.
    p.sfx("impact", at=6, gain=-10)
    p.text("Type.", 6, 7, size=430, color=INK, weight=[(0, 100), (0.6, 900, ease.out_expo)],
           width=[(0, 62), (0.6, 125, ease.out_expo)])  # fmt: skip
    p.text("Motion.", 7, 8, size=380, color=PAPER, weight=800).tracking(-0.04)
    p.draw(ball, at=7, until=8).blend("difference")
    sound = p.text("Sound.", 8, 9, size=300, color=INK, weight=800).tracking(-0.04)
    sound.place("center", dy=-220).animate("rise", by="block", duration=0.3)

    # Why it is fast.
    for text, at, until in (
        ("Change one line.", 9.1, 10.5),
        ("Only that part renders again.", 10.5, 11.7),
    ):
        why = p.text(text, at, until, size=120, color=INK).tracking(-0.03)
        why.place("center", dy=-180).animate("rise", by="word", stagger=0.05)

    # Its name.
    p.sfx("impact", at=12, gain=-6)
    name = p.text("CAI", 12, 15, font="Anton", size=470, color=PAPER)
    name.place("center", dy=-90).animate("rise", by="char", stagger=0.07, duration=0.45).push(0.05)
    tag = p.text("Video editing for AI agents", 12.6, 15, size=64, weight=500, color=PAPER)
    tag.place("center", dy=235).animate("rise", by="block", duration=0.4)
    link = p.text("github.com/chitresh99/cai", 13.1, 15, size=34, color=HOT, **MONO)
    link.place("center", dy=335).animate("fade", by="block", duration=0.4)
    return p
