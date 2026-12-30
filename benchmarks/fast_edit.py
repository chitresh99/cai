"""The "typical fast edit" of the README. Never make it easier in order to meet a target.

30 seconds, 40 cuts, a shake and a punch on every cut, one look, three titles, two blurs, grain.
"""

import os

from cai import Project


def edit() -> Project:
    p = Project(size="reel", fps=30, seed=7)
    changed = os.environ.get("CAI_BENCH_TITLE", "NO BRAKES")
    cut = [i * 30 / 41 for i in range(42)]
    for i in range(41):
        clip = p.video(f"assets/{i % 4}.mp4", at=cut[i], until=cut[i + 1], start=(i * 7 % 10) * 0.6)
        clip.punch(at=cut[i], amount=0.18, decay=0.25).shake(at=cut[i], amount=22, decay=0.3)
        clip.look("bleach", strength=0.6)
        if i in (10, 30):
            clip.fx("blur", radius=[(0, 60), (0.5, 0)])
    titles = (("READY", 0, 4), (changed, 14, 18), ("DONE", 38, 41))
    for number, (words, first, last) in enumerate(titles):
        title = p.text(words, at=cut[first], until=cut[last], font="Anton", size=260)
        title.animate("slam", by="word", stagger=0.06)
        if number == 1:
            title.fx("glow", radius=30, strength=0.8)
    p.grain(0.08)
    return p
