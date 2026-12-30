"""The cuts of cuts.py, with a punch and a shake on every one, and a few whips and ramps."""

from cai import Project


def edit() -> Project:
    p = Project(size="reel", fps=30, seed=7)
    for i in range(41):
        at, until = i * 30 / 41, (i + 1) * 30 / 41
        clip = p.video(f"assets/{i % 4}.mp4", at=at, until=until, start=(i * 7 % 10) * 0.6)
        clip.punch(at=at, amount=0.18, decay=0.25).shake(at=at, amount=22, decay=0.3)
        if i % 8 == 3:
            clip.whip("left", duration=0.2)
        if i % 8 == 7:
            clip.speed([(0, 2.5), (0.3, 0.4), (0.6, 1.5)])
    return p
