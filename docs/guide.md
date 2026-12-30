# Using cai

How to work with cai, for agents and for people. The calls are in [api.md](api.md).

## How an agent works with cai

Follow this loop on every project.

1. **Read the brief.** Note the length, aspect ratio, mood and anything that must appear.
2. **Look at the assets.** Open every picture, and use `cai look` on an edit that places each clip once.
3. **Study the references.** Run `cai study` on the project's `reference/` folder, or on the matching style in the shared `references/` folder. Look at the sheets, then write or read `STYLE.md`. Do not start `edit.py` without it when references exist.
4. **Find the beats, and the words.** `cai beats assets/track.mp3`. Look at the image it writes before trusting the numbers. `cai transcribe assets/talk.mp4` prints what is said and when. Read it for names it misheard.
5. **Write `edit.py`.** Get the cuts and timing right before adding effects.
6. **Run `cai check`.** Fix every error. Fix each warning, or leave a comment in `edit.py` saying why it is intended.
7. **Look.** `cai look edit.py --cuts` shows the frames on both sides of every cut. Use `--at` for single moments and `--strip` for motion.
8. **Preview.** `cai render edit.py --draft` makes a fast half-size version, and `--from 3 --to 8` a finished sample of a few seconds with its sound. A person watches the sample before the rest is made.
9. **Fix and repeat** from step 6. Only changed segments render again.
10. **Render the final**, then run `cai check out/final.mp4` and `cai compare out/final.mp4` on the actual file.

Rules for the agent:

- Search `cai list` before writing a new effect.
- Put new effects in the project's `effects.py`. Move one into the package only after a second project needs it.
- Never call FFmpeg directly or write a decode loop in a project. If that seems necessary, cai is missing a feature, so add it there.
- Never say a video is finished without having looked at frames from the final file.

## Commands

| Command | What it does |
| --- | --- |
| `cai new NAME` | Create a folder with an empty `film.json`, for a [film without code](#films-without-code) |
| `cai guide`, `cai help` | How to make a film with commands, and every scene and change |
| `cai add`, `on`, `set`, `move`, `remove`, `undo`, `show`, `do` | Make and change that film |
| `cai beats AUDIO` | Beat, downbeat and energy data, plus an image of the waveform with beats marked |
| `cai transcribe FILE` | What is said in a file, with the time of every word |
| `cai study PATH` | Study one reference, or a whole folder of them |
| `cai compare VIDEO` | Compare a finished video with the style it was meant to follow |
| `cai list [KIND]` | List effects, looks, transitions, generators, caption styles, text animations, music, easings and fonts, with parameters |
| `cai check FILE` | Validate an edit, or inspect a finished video |
| `cai look FILE` | Write still frames, cut sheets or strips as PNG |
| `cai render FILE` | Render the video, or only a part with `--from 3 --to 8` |
| `cai preview` | Open a window that shows the work as it is made, with a Stop button |
| `cai explain FILE` | Print the compiled plan: segments, layers, cache state, expected cost |
| `cai bench` | Run the benchmark suite and compare it to the budgets. Needs a source checkout |
| `cai cache` | Show the cache size, or clear it with `--clear` |

Every command accepts `--json`. In that mode, stdout is exactly one JSON object and logs go to stderr. Exit codes are 0 for success, 1 for problems found in the edit, 2 for wrong usage and 3 for an internal failure.

### Films without code

A film can be made with commands alone. They change a `film.json`, which `render`, `look`, `check` and `preview` take in place of `edit.py`, or by themselves in its folder.

```bash
cai new my-film --size wide --bpm 150
cd my-film
cai do <<'END'
add rush assets/photos --at 0b --for 2b
add word "I CAN'T SLEEP" --at 0.1 --until 2b --size 150
add shot assets/one.jpg --at 2b --for 2b + fx woodcut --rough 0.6 + punch
END
cai look --at 0.5 1.2
```

`cai guide` explains it on one page, and `cai help` lists every scene and change. [examples/commands](../examples/commands/film.txt) is a whole film made this way. The code is in `src/cai_cli/`.

### The preview window

`cai preview` opens a window that a person can leave open while an agent works. `cai render --preview` opens it too. It shows every `render`, `look` and `check` on this computer: frames as they are drawn, how far along it is, and the finished video with its sound. Click a small frame to hold it.

**Stop** ends the running command within a frame or so, and cai then refuses to `render`, `look` or `check` until the person presses **Carry on**. What they type beside the button reaches the agent as error `E014`. Parts that were finished are kept.

An agent that gets `E014` does no more work and asks what to change. It runs `cai preview --resume` only when the person has said to carry on.

The page is served to this computer only, and closes itself five minutes after its window does. Open it before a command starts, because work that is already running is not shown.

`cai look` options:

```bash
cai look edit.py --at 3.2            # one frame
cai look edit.py --at 3.2 4.0 5.5    # several frames
cai look edit.py --cuts              # frames either side of every cut
cai look edit.py --strip 3.0 3.6     # every frame in a range, as a sheet
cai look edit.py --sheet 24          # 24 evenly spaced frames
```

Sheets have timestamps burned in and are at most 1600 px on the long side, so a model can read them.

## Project folder

```text
my-video/
  edit.py            the edit
  effects.py         optional project-only effects
  assets/            source media and generated assets
  reference/         references for this video only, never used as footage
  STYLE.md           the style this video follows
  out/               renders and stills, ignored by git
```

The cache lives in `~/.cache/cai`, not in the project, and evicts the least recently used entries past a size limit of 10 GB. Set `CAI_CACHE` to keep it somewhere else.
