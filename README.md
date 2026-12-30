# cai

A video editing engine for AI agents, in Python. No screen, no timeline app: an agent writes a short file or runs a few commands, and cai turns them into a finished video.

<p align="center">
  <img src="docs/CAI.png" alt="CAI" width="180">
</p>

<p align="center">
  <a href="docs/demo.mp4"><img src="docs/demo.webp" alt="The launch video of cai: a prompt becomes code, the code becomes a timeline, and the timeline becomes a video" width="720"></a>
</p>

<p align="center">
  Ask your AI agent for a video. It writes the code, and cai renders it.<br>
  <a href="docs/demo.mp4">Watch it with sound</a>. Drawn, scored and rendered with cai, in <a href="examples/launch/edit.py">about 200 lines of Python</a>.
</p>

It is built for fast edits: beat-synced cuts, speed ramps, punch-ins, shake, kinetic type, glitch, film looks, collage and hard transitions.

- **The common case is one line.** Whole scenes, 12 styles and dozens of effects are ready by name.
- **The agent can see.** `cai look` writes any frame, cut or range as an image, without rendering the video.
- **Mistakes explain themselves.** `cai check` names the layer, the time and the fix, in words a model can act on.
- **Only what changed renders again.** Every frame depends only on its index, so work is split between processes and cached.
- **It runs on your computer.** No API keys, no uploads and no GPU.

**Status:** alpha. It works, and the API may still change between releases. It is developed on Linux.

## Install

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and git. FFmpeg is not needed. The libraries take about 400 MB.

```bash
git clone https://github.com/chitresh99/cai.git
cd cai
uv sync
uv run cai --help
```

On a Linux server or in a container, you may see `libEGL.so.1: cannot open shared object file`. Install the two system libraries that Skia needs:

```bash
sudo apt-get install libegl1 libgl1
```

Or add it to a project of your own:

```bash
uv add git+https://github.com/chitresh99/cai.git
```

Optional parts, which download a model the first time they are used:

| Extra | Adds |
| --- | --- |
| `speech` | Captions, from what is said in a file |
| `cutout` | Text behind people, and subjects cut out of their background |
| `voice` | A voice that reads lines |

```bash
uv sync --extra speech --extra cutout --extra voice
```

## Quick start

Neither example needs any footage.

```bash
uv run cai render examples/type/edit.py --draft
uv run cai render examples/launch/edit.py --draft
uv run cai render examples/commands/film.json --draft
```

The videos are written to an `out/` folder beside each file. Leave out `--draft` for full size.

### With Python

```python
from cai import Project


def edit() -> Project:
    p = Project(size="wide", fps=30)
    song = p.music("build:4 drop:8", bpm=120)
    beat = song.beats()

    p.draw("mesh_gradient", at=0, until=beat[4])
    p.text("WAIT", at=0, until=beat[4], font="Anton", size=300).animate("rise")

    p.draw("rays", at=beat[4], until=6, colors="#FF4B1F #F4F0E6")
    title = p.text("GO", at=beat[4], until=6, font="Anton", size=500, color="#0A0A0A")
    title.animate("slam").shake(amount=40)
    p.grain(0.06)
    return p
```

```bash
cai check edit.py              # find mistakes
cai look edit.py --at 1 2.5    # see frames, in out/look
cai render edit.py             # make the video
```

Your own clips, pictures and tracks go in with `p.video()`, `p.image()` and `p.audio()`.

### With commands

```bash
cai new my-film --size wide --bpm 120 --style ember
cd my-film
cai do <<'END'
add music "build:4 drop:4"
add word "NO CAMERA" --at 0b --until 4b --size 210
add page "JUST" "WORDS" --times 4b 6b --until 8b
END
cai look --at 0.5 2.2
cai render
```

`cai guide` explains this on one page. Give it to an agent first.

## Documentation

| Page | What is in it |
| --- | --- |
| [Using cai](docs/guide.md) | The steps an agent follows, every command, and the preview window |
| [API](docs/api.md) | Layers, scenes, motion, text, effects, sound, and writing your own effects |
| [Styles](docs/styles.md) | The 12 styles, and how to choose colours and effects |
| [References](docs/references.md) | Studying videos you like, and comparing your film with them |
| [Checks](docs/checks.md) | Every error and warning |
| [Design](docs/design.md) | How the engine works, its speed, and how it is tested |

## Safety

**An edit is a program.** Rendering, checking or looking at an `edit.py` runs it, and a `film.json` runs the `effects.py` beside it. Only open projects from people you trust, or read them first.

Fast flashes can harm people with photosensitive epilepsy. `cai check` warns about more than three a second, but it is a guide and not a certified test.

## Planned

Not built yet: shapes and groups of layers, rounded corners, smooth slow motion, HDR footage, video with a transparent background, encoding on a graphics card, and commands that describe media files and check the machine.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Licence

The code is under the [MIT licence](LICENSE). What comes with it keeps its own:

- **Fonts:** SIL Open Font License 1.1, with a licence file beside each in `src/cai/fonts/`.
- **Surfaces:** from [Poly Haven](https://polyhaven.com/textures), CC0.
- **Face detection model:** YuNet by Shiqi Yu, MIT.
- **World map:** from Natural Earth, public domain.

The models of the optional parts are downloaded from their makers, and have licences of their own.
