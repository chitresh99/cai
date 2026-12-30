"""Describe a compiled plan: its segments, what they show and what is cached."""

from typing import Any

from cai.engine.schedule import jobs
from cai.plan import Plan
from cai.timing import to_seconds


def explain(plan: Plan, mode: str) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    for job in jobs(plan, mode):
        first, end = job.segment.first, job.segment.end
        shown = {layer.name: None for i in range(first, end) for layer in plan.visible(i)}
        segments.append(
            {
                "from": to_seconds(first, plan.fps),
                "until": to_seconds(end, plan.fps),
                "frames": [first, end],
                "layers": list(shown),
                "cached": job.cached,
                "cost": job.cost,
            }
        )
    cost = sum(segment["cost"] for segment in segments if not segment["cached"])
    width, height = plan.size
    lines = [
        f"{width}x{height} at {float(plan.fps):g} fps, {plan.frames} frames, "
        f"{len(plan.layers)} layers, {len(plan.sources)} sources",
        *(
            f"{s['from']:8.3f}s to {s['until']:.3f}s  {'cached' if s['cached'] else 'render':6}  "
            f"cost {s['cost']:<5} {', '.join(s['layers']) or '(background)'}"
            for s in segments
        ),
        f"To render: {cost} layer-frames in {sum(not s['cached'] for s in segments)} "
        f"of {len(segments)} segments",
    ]
    return {"segments": segments, "cost": cost, "summary": "\n".join(lines)}
