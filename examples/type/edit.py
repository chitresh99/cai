"""Made of Code: kinetic type with no footage. Words, shapes and music all come from here."""

import math

import skia

from cai import Project, ease

BEATS = 28
INK, PAPER, HOT, BLUE = "#0A0A0A", "#F4F0E6", "#FF4B1F", "#2B2BFF"


def tunnel(canvas, frame, turn: float = 0.25) -> None:  # noqa: ANN001
    """Squares rushing outwards, one on each beat of a song at 120 beats a minute."""
    width, height = frame.size
    canvas.translate(width / 2, height / 2)
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style)
    for n in range(9):
        depth = (n + frame.time * 2) % 9 / 9
        size = 40 * math.exp(depth * 4.2)
        paint.setColor(skia.Color(43, 43, 255) if n % 2 else skia.Color(255, 75, 31))
        paint.setStrokeWidth(size * 0.09)
        canvas.save()
        canvas.rotate(math.degrees(turn * depth * math.tau))
        canvas.drawRect(skia.Rect.MakeXYWH(-size / 2, -size / 2, size, size), paint)
        canvas.restore()


def edit() -> Project:
    p = Project(size="reel", fps=30, background=INK, seed=5)
    song = p.music("pulse:8 groove:8 drop:8 end:4", bpm=120)
    b = [*song.beats(), BEATS * 0.5]

    def flat(color: str, first: int, end: int) -> None:
        p.draw("gradient", at=b[first], until=b[end], colors=color)

    def word(text: str, first: int, end: int, color: str):  # noqa: ANN202
        return p.text(text, at=b[first], until=b[end], font="Anton", size=400, color=color)

    # A word on each beat, the page turning over every time.
    pages = (PAPER, INK), (HOT, INK), (INK, PAPER), (BLUE, PAPER)
    for i, text in enumerate(("NOTHING", "HERE", "WAS", "FILMED")):
        page, ink = pages[i]
        flat(page, i, i + 1)
        word(text, i, i + 1, ink).fit(width=900).animate("slam", duration=0.12)

    # The claim, on graph paper.
    flat(PAPER, 4, 8)
    p.draw("grid_lines", at=b[4], until=b[8], color="#2B2BFF44", size=90, dy=60)
    every = word("EVERY\nFRAME", 4, 8, INK).fit(width=900, max_lines=2)
    every.place("center", dy=-190).animate("rise", by="line", stagger=0.12)
    is_a = p.text("= f(n)", at=b[6], until=b[8], font="JetBrains Mono", weight=800, size=200)
    is_a.box(BLUE, pad=(50, 40)).place("center", dy=400).animate("scramble", by="char")
    is_a.punch(amount=0.15)

    # Proof: the number of this frame.
    flat(HOT, 8, 12)
    p.draw("counter", at=b[8], until=b[12], first=0, last=420, over=1.5, size=620, color=INK)
    label = p.text("FRAMES", at=b[8], until=b[12], font="Archivo", weight=900, size=110, color=INK)
    label.place("center", dy=420).animate("rise", by="char")

    # A variable font, as thin and as fat as it goes.
    flat(INK, 12, 16)
    keys = [(n / 2, 100 if n % 2 else 900, ease.out_expo) for n in range(4)]
    wide = [(n / 2, 62 if n % 2 else 125, ease.out_expo) for n in range(4)]
    for row in range(-3, 4):
        line = p.text(
            "BREATHE", at=b[12], until=b[16], font="Archivo", weight=keys, width=wide, size=140
        )
        line.move(y=row * 172).opacity(1 if row == 0 else 0.25)

    # Loud, then quiet.
    p.draw("rays", at=b[16], until=b[18], colors=f"{HOT} {PAPER}", count=14, speed=60)
    loud = word("LOUD", 16, 18, INK).fit(width=900).animate("slam", duration=0.1)
    loud.shake(amount=50, decay=0.6).pulse([b[17]], amount=0.1)
    p.sfx("impact", at=b[16], gain=-5)
    flat(PAPER, 18, 20)
    hush = p.text("quiet", at=b[18], until=b[20], font="Caveat", size=150, color=INK)
    hush.animate("type", by="char")

    # A picture of our own. The words are Hindi for "made from code".
    p.draw(tunnel, at=b[20], until=b[24], turn=[(0, 0.0), (2.0, 0.5)])
    hindi = p.text("कोड से बना", at=b[20], until=b[24], font="Baloo 2", weight=800, size=190)
    hindi.stroke(INK, 22).animate("pop", by="word").punch(at=b[22], amount=0.15)

    # The answer.
    p.draw("mesh_gradient", at=b[24], until=b[28], colors=f"{HOT} {BLUE} {INK}", speed=0.5)
    end = word("MADE\nOF\nCODE", 24, 28, PAPER).fit(width=820, max_lines=3)
    end.place("center", dy=-60).animate("drop", by="line", stagger=0.08)
    end.exit("fade", duration=0.4)
    p.draw("confetti", at=b[24], until=b[28], colors=f"{PAPER} {HOT} {BLUE}")

    p.grain(0.06)
    return p
