"""30 seconds, 40 hard cuts, four sources. The engine alone, with no effects.

The "typical fast edit" of the README, with effects and text, is fast_edit.py.
"""

import os

from cai import Project


def edit() -> Project:
    p = Project(size="reel", fps=30)
    changed = os.environ.get("CAI_BENCH_CHANGED")  # moves one clip, as a small correction would
    for i in range(41):
        start = (i * 7 % 10) * 0.7 + (0.1 if changed and i == 20 else 0)
        p.video(f"assets/{i % 4}.mp4", at=i * 30 / 41, until=(i + 1) * 30 / 41, start=start)
    return p
