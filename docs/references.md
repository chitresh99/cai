# References

Drop in videos you like. The agent studies them and works out what kind of video is wanted.

## Where they go

```text
references/                  shared, your general taste
  fast-montage/
    one.mp4
    two.mp4
    notes.md                 optional, in the user's own words
    STYLE.md                 written by the agent
  kinetic-type/
  film-diary/

my-video/reference/          for one video only
```

- Each folder inside `references/` is one style. The folder name is the style name.
- Videos, images and audio files all work. Three to six videos per style is a good amount: one shows a single edit, several show what they have in common.
- Files dropped directly into `references/` are studied one by one, and the agent proposes how to group them. It does not move them without asking.
- A project picks a shared style with `Project(style="fast-montage")`. Files in the project's own `reference/` folder take priority over the shared style.
- If the brief names no style and there is no project reference, the agent says which shared style fits best and why.

`notes.md` is optional and can be one line, such as "love the speed ramps, ignore the text" or "one.mp4 only from 0:04 to 0:09". Notes always outrank anything the agent concludes from the video.

## How the agent looks at a video

A model reads images, not video files. `cai study` turns each video into images and numbers that keep the timing:

```bash
cai study references/fast-montage
cai study my-video/reference/ref.mp4
```

Results go in a `study/` folder beside the references, with one folder for each file. For every video it writes:

| Output | Shows |
| --- | --- |
| `overview.png` | One frame from every shot, in order, with its time and length. Long videos get several |
| `timeline.png` | Cuts, beats, loudness and motion strength on one time axis |
| `moments/*.png` | Consecutive frames from the ten busiest moments, so movement and effects can be followed |
| `text/text.png` | Frames where text appears, changes or leaves |
| `transitions/*.png` | The frames around each cut that is not a plain hard cut |
| `study.json` | All measurements |

Measurements in `study.json`:

- Cut times, shot lengths, cuts per second, and how pacing changes from start to end.
- Tempo, and the share of cuts that land on a beat.
- Motion strength and main direction, with likely punch-ins, whips, shakes and speed ramps marked.
- Dominant colours, contrast, saturation, black level, grain and the closest built-in look.
- Flash frames, black frames and freeze frames.
- Aspect ratio, and the area where text usually appears.

For a folder, it also writes `common.json`, which separates what the videos share from what differs between them. Shared traits describe the style. Differences are free choices.

Results are cached per file. Adding one video studies only that video.

The measurements are estimates made from pixels, so look at the images before relying on them. Cuts, tempo, colour and flashes are dependable. Camera moves are only likely ones, and a move can be missed. Text is found by its shape, not read: it takes three or more separate letters, so joined scripts such as Devanagari, handwriting and very soft titles are often missed, and rows of similar shapes such as windows can be mistaken for it.

## STYLE.md

The tool measures. The agent interprets. After looking at the images, it writes `STYLE.md`:

1. **In one sentence:** what kind of video this is and how it feels.
2. **Opening:** what happens in the first second to hold attention.
3. **Structure:** how the energy builds, drops and ends.
4. **Pacing:** shot lengths and how cuts relate to the music.
5. **Camera and motion:** which moves, how strong and how often.
6. **Transitions:** which ones, and when a plain cut is used instead.
7. **Text:** type style, size, position, animation and time on screen.
8. **Colour and texture.**
9. **Sound:** music, sound effects and how they line up with the picture.
10. **Recipe:** the cai calls that produce each trait, with parameter values.
11. **Missing:** effects seen in the references that cai cannot make yet.
12. **Never:** things absent from every reference that would feel wrong.

Rules for writing it:

- Every claim points to evidence, as a file and a time, such as `two.mp4 at 0:03.4`.
- Separate what was measured, what was seen and what is a guess.
- Say so when the references disagree, or appear to be two different styles.
- Ask the user at most three short questions, and only when the answer would change the edit.

Show the one-sentence summary and the recipe to the user before the first full edit. When the user corrects something, add it under a "User corrections" heading. That section is never rewritten or removed by the agent, and it outranks everything else in the file.

When new videos are added to a folder, `cai study` reports that `STYLE.md` is out of date, and the agent updates it.

## Checking the result

```bash
cai compare out/final.mp4 --style fast-montage
```

Without `--style`, it uses the project's `reference/` folder, or else the style named by the edit the video was rendered from. Shared styles are looked up in the folder named by `CAI_REFERENCES`. Without it, that is `references/` in a source checkout of cai, or in the current folder when cai was installed as a package.

This studies the finished video the same way and lists where it falls outside the range of the references, for example:

```text
Pacing   average shot 1.40s, references 0.45s to 0.70s   too slow
Beats    82% of cuts on a beat, references 75% to 95%    ok
Motion   strength 0.31, references 0.55 to 0.80          too still
```

It also writes a sheet with frames from the video and the references side by side. The numbers catch large misses. The agent still has to look at the sheet and judge whether it feels right. Differences the user asked for are fine.

References guide rhythm and style. Their footage, music and artwork are not copied into a project unless the user supplied them as assets. The media files in `references/` are ignored by git, while `notes.md` and `STYLE.md` are kept.
