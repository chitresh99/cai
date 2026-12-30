"""The command line. Heavy modules are imported inside commands, never at the top."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cai.errors import CaiError
from cai.timing import to_frame, to_seconds

if TYPE_CHECKING:
    from cai.plan import Plan


def main() -> None:
    args = _parser().parse_args()
    try:
        result = _watched(args) if args.command in _SHOWN else args.run(args)
        code = 0 if result["ok"] else 1
    except CaiError as error:
        result, code = {"ok": False, "error": error.as_dict()}, 1
        print(error, file=sys.stderr)
    except Exception as error:
        traceback.print_exc()
        result, code = {"ok": False, "error": {"code": "internal", "message": repr(error)}}, 3
    if args.json:
        print(json.dumps(result))
    elif "summary" in result:
        print(result["summary"])
    sys.exit(code)


_SHOWN = ("render", "look", "check")  # what the preview window follows


def _watched(args: argparse.Namespace) -> dict[str, Any]:
    from cai.preview import live

    if getattr(args, "preview", False):
        from cai.preview.server import open_window

        open_window()
    with live.job(args.command, args.file):
        result: dict[str, Any] = args.run(args)
        if "output" in result:
            output = Path(result["output"]).resolve()
            live.note(output=str(output), written=output.stat().st_mtime_ns)
        return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cai", description="A video editing engine for AI agents")
    commands = parser.add_subparsers(required=True, metavar="COMMAND", dest="command")

    render = commands.add_parser("render", help="render the video")
    render.add_argument("file", type=Path)
    render.add_argument("-o", "--output", type=Path, help="default: out/ beside the edit")
    quality = render.add_mutually_exclusive_group()
    for mode, about in (("draft", "half size and fast"), ("best", "slow and high quality")):
        quality.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode, help=about)
    render.add_argument("--from", dest="since", type=float, metavar="S", help="start here")
    render.add_argument("--to", type=float, metavar="S", help="stop here, for a sample")
    render.add_argument("--workers", type=_positive, metavar="N", help="default: fits the machine")
    render.add_argument("--preview", action="store_true", help="open the preview window as well")
    render.set_defaults(run=_render, mode="default")

    preview = commands.add_parser(
        "preview", help="a window that shows the work, with a Stop button"
    )
    preview.add_argument("--resume", action="store_true", help="carry on after a stop")
    preview.set_defaults(run=_preview)

    explain = commands.add_parser("explain", help="print the compiled plan and its cache state")
    explain.add_argument("file", type=Path)
    explain.add_argument("--draft", dest="mode", action="store_const", const="draft")
    explain.add_argument("--best", dest="mode", action="store_const", const="best")
    explain.set_defaults(run=_explain, mode="default")

    beats = commands.add_parser("beats", help="find the beats in a track, and draw them")
    beats.add_argument("file", type=Path, metavar="AUDIO")
    beats.add_argument("-o", "--output", type=Path, help="image, default: out/ beside the file")
    beats.set_defaults(run=_beats)

    transcribe = commands.add_parser("transcribe", help="write down what is said, with times")
    transcribe.add_argument("file", type=Path, metavar="FILE")
    transcribe.add_argument("--language", metavar="CODE", help="such as en; default: found")
    transcribe.add_argument("--model", default="small", help="default: small")
    transcribe.set_defaults(run=_transcribe)

    listing = commands.add_parser("list", help="list effects, looks, transitions and the rest")
    listing.add_argument("kind", nargs="?", metavar="KIND", help="such as effects or fonts")
    listing.set_defaults(run=_list)

    bench = commands.add_parser("bench", help="measure speed and compare it to the budgets")
    bench.set_defaults(run=_bench)

    cache = commands.add_parser("cache", help="show the cache size")
    cache.add_argument("--clear", action="store_true", help="delete everything in it")
    cache.set_defaults(run=_cache)

    look = commands.add_parser("look", help="write frames as PNG")
    look.add_argument("file", type=Path)
    what = look.add_mutually_exclusive_group(required=True)
    what.add_argument("--at", type=float, nargs="+", metavar="S", help="single frames")
    what.add_argument("--cuts", action="store_true", help="frames either side of every cut")
    what.add_argument("--strip", type=float, nargs=2, metavar=("FROM", "TO"), help="every frame")
    what.add_argument("--sheet", type=int, metavar="N", help="N evenly spaced frames")
    look.add_argument("-o", "--output", type=Path, help="folder, default: out/look beside the edit")
    look.set_defaults(run=_look)

    check = commands.add_parser("check", help="find mistakes in an edit, or in a finished video")
    check.add_argument("file", type=Path)
    check.set_defaults(run=_check)

    study = commands.add_parser("study", help="measure reference videos, and draw them as sheets")
    study.add_argument("path", type=Path, metavar="PATH", help="a file, a style, or all styles")
    study.set_defaults(run=_study)

    compare = commands.add_parser("compare", help="compare a finished video with its references")
    compare.add_argument("file", type=Path, metavar="VIDEO")
    compare.add_argument("--style", metavar="NAME", help="default: the project's own")
    compare.set_defaults(run=_compare)

    for command in (
        render,
        preview,
        look,
        check,
        study,
        compare,
        explain,
        beats,
        transcribe,
        listing,
        bench,
        cache,
    ):
        command.add_argument("--json", action="store_true", help="print one JSON object")
    return parser


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _plan(file: Path) -> "Plan":
    from cai.compile import compile_project, load

    return compile_project(load(file), file.resolve().parent)


def _render(args: argparse.Namespace) -> dict[str, Any]:
    from cai.engine.schedule import output_size, render

    started = time.perf_counter()
    plan = _plan(args.file)
    suffix = "" if args.mode == "default" else f"-{args.mode}"
    span = None
    if args.since is not None or args.to is not None:
        first = _frame(plan, args.since or 0)
        end = plan.frames if args.to is None else min(plan.frames, to_frame(args.to, plan.fps))
        if end <= first:
            raise CaiError("E007", "There is nothing to render.", fix="make --to later than --from")
        span = first, end
        suffix += "-part"
    frames = span[1] - span[0] if span else plan.frames
    output = args.output or args.file.resolve().parent / "out" / f"{args.file.stem}{suffix}.mp4"
    if output.suffix.lower() != ".mp4":
        raise CaiError("E007", f"Cannot write {output.name}.", fix="use a name ending in .mp4")

    def progress(done: int) -> None:
        print(f"\r{done}/{frames} frames", end="", file=sys.stderr, flush=True)

    try:
        report = render(plan, output, args.mode, progress, args.workers, span)
    finally:
        print(file=sys.stderr)
    took = time.perf_counter() - started
    length = to_seconds(frames, plan.fps)
    return {
        "ok": True,
        "output": str(output),
        "frames": frames,
        "duration": length,
        "size": output_size(plan, args.mode),
        "seconds": round(took, 3),
        "segments": report.segments,
        "rendered": report.rendered,
        "workers": report.workers,
        "peak_memory": report.peak_memory,
        "summary": f"{output}\n{length:.2f}s, {frames} frames, done in {took:.1f}s "
        f"({report.rendered} of {report.segments} segments rendered)",
    }


def _preview(args: argparse.Namespace) -> dict[str, Any]:
    from cai.preview import live
    from cai.preview.server import open_window

    if args.resume:
        live.resume()
        return {"ok": True, "summary": "cai runs again"}
    address = open_window()
    return {"ok": True, "address": address, "summary": f"The preview is open at {address}"}


def _explain(args: argparse.Namespace) -> dict[str, Any]:
    from cai.explain import explain

    return {"ok": True, **explain(_plan(args.file), args.mode)}


def _beats(args: argparse.Namespace) -> dict[str, Any]:
    from cai.audio.beats import analyse
    from cai.audio.decode import read
    from cai.beats_image import draw
    from cai.media.files import require

    file = require(args.file.resolve())
    found = analyse(file)
    output = args.output or file.parent / "out" / f"{file.stem}-beats.png"
    images = [str(path) for path in draw(read(file), found, output)]
    per_second = round(1 / found.level_step)
    level = found.levels["all"]
    energy = [level[i : i + per_second] for i in range(0, len(level), per_second)]
    advice = (
        ""
        if found.confidence >= 0.6
        else "\nLow confidence: check the image, and set the grid with beats(bpm=..., offset=...)"
    )
    return {
        "ok": True,
        "images": images,
        "duration": round(found.duration, 3),
        "bpm": found.bpm,
        "confidence": found.confidence,
        "beats": found.beats,
        "downbeats": found.downbeats,
        "energy": [round(sum(part) / len(part), 3) for part in energy],
        "summary": f"{found.bpm:.2f} bpm, confidence {found.confidence:.2f}, "
        f"{len(found.beats)} beats, first at {(found.beats or [0])[0]:.3f}s{advice}\n"
        + "\n".join(images),
    }


def _transcribe(args: argparse.Namespace) -> dict[str, Any]:
    from cai.audio.speech import transcribe
    from cai.text.captions import group

    words = transcribe(args.file.resolve(), args.language, args.model)
    lines = [
        f"{part[0].start:8.2f} to {part[-1].end:7.2f}  {' '.join(word.text for word in part)}"
        for part in group(words, 12)
    ]
    return {
        "ok": True,
        "words": [word._asdict() for word in words],
        "summary": "\n".join(lines) or "No speech was found",
    }


def _check(args: argparse.Namespace) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    from cai.compile import LOADERS

    if args.file.suffix.lower() in (".py", *LOADERS):
        from cai.check.edit import check_edit

        found = check_edit(args.file)
    else:
        from cai.check.video import check_video

        found, facts = check_video(args.file.resolve())
    errors = sum(one.error for one in found)
    warnings = len(found) - errors
    lines = [str(one) for one in found]
    if facts:
        lines.append("  ".join(f"{name}={value}" for name, value in facts.items()))
    lines.append(f"{errors} errors, {warnings} warnings" if found else "No problems found")
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "findings": [one.as_dict() for one in found],
        **({"video": facts} if facts else {}),
        "summary": "\n".join(lines),
    }


def _study(args: argparse.Namespace) -> dict[str, Any]:
    from cai.study.folder import describe, study

    result = study(args.path)
    return {"ok": True, **result, "summary": "\n".join(describe(result))}


def _compare(args: argparse.Namespace) -> dict[str, Any]:
    from cai.study.folder import compare_with

    result = compare_with(args.file, args.style)
    wide = max((len(row["line"]) for row in result["rows"]), default=0)
    lines = [f"{row['line']:{wide}}   {row['verdict']}" for row in result["rows"]]
    lines += [result["sheet"], "Look at the sheet: the numbers only catch large misses."]
    return {"ok": True, **result, "summary": "\n".join(lines)}


def _list(args: argparse.Namespace) -> dict[str, Any]:
    from cai.listing import listing

    return {"ok": True, **listing(args.kind)}


def _bench(args: argparse.Namespace) -> dict[str, Any]:
    from cai.bench import bench

    return bench()


def _cache(args: argparse.Namespace) -> dict[str, Any]:
    from cai.engine import cache

    if args.clear:
        cache.clear()
    entries, size = cache.size()
    return {
        "ok": True,
        "path": str(cache.root()),
        "entries": entries,
        "bytes": size,
        "limit": cache.LIMIT,
        "summary": f"{cache.root()}\n{entries} entries, {size / 1e6:.1f} MB",
    }


def _look(args: argparse.Namespace) -> dict[str, Any]:
    from cai.look import sheets, stills

    plan = _plan(args.file)
    folder = args.output or args.file.resolve().parent / "out" / "look"
    if args.at:
        frames = [_frame(plan, seconds) for seconds in args.at]
        paths = stills(plan, frames, folder)
    elif args.cuts:
        frames = [frame for cut in plan.cuts() for frame in (cut - 1, cut)]
        if not frames:
            raise CaiError("E007", "This edit has no cuts.", fix="use --sheet 12 instead")
        paths = sheets(plan, frames, folder, "cuts")
    elif args.strip:
        first, end = _frame(plan, args.strip[0]), to_frame(args.strip[1], plan.fps)
        frames = list(range(first, min(end, plan.frames)))
        if not frames:
            raise CaiError("E007", "The strip is empty.", fix="make TO later than FROM")
        paths = sheets(plan, frames, folder, "strip")
    else:
        if args.sheet < 1:
            raise CaiError("E007", "A sheet needs at least one frame.", fix="--sheet 24")
        count = min(args.sheet, plan.frames)
        frames = [(2 * i + 1) * plan.frames // (2 * count) for i in range(count)]
        paths = sheets(plan, frames, folder, "sheet")
    return {
        "ok": True,
        "images": [str(path) for path in paths],
        "frames": frames,
        "summary": "\n".join(map(str, paths)),
    }


def _frame(plan: "Plan", seconds: float) -> int:
    frame = to_frame(seconds, plan.fps)
    if not 0 <= frame < plan.frames:
        last = to_seconds(plan.frames - 1, plan.fps)
        raise CaiError(
            "E007", f"There is no frame at {seconds}s.", fix=f"use a time from 0 to {last:.3f}"
        )
    return frame
