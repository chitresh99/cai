# API

Everything an edit can use. `cai list` prints every effect, look, transition, generator, style and font with its parameters.

## Core API

### Project

```python
p = Project(size=(1080, 1920), fps=30, background="#000000", seed=0)
```

It also takes `loudness=`, `safe_area=` (see [Checks](checks.md)) and `style=`: a [`Style`](#style), or the name of a studied [reference](references.md).

Size presets: `"reel"` (1080x1920), `"square"` (1080x1080), `"portrait"` (1080x1350) and `"wide"` (1920x1080). Frame rate can be 24, 25, 30, 50, 60 or an exact `Fraction` such as `Fraction(30000, 1001)`.

### Layers

| Method | Makes |
| --- | --- |
| `p.video(path, at, until, start=0)` | A clip. `start` is the position inside the source |
| `p.image(path, at, until)` | A still, with the methods of a clip |
| `p.text(string, at, until, ...)` | Text |
| `p.solid(color, at, until)` | A flat colour |
| `p.draw(what, at, until, ...)` | A picture made by a generator, or by your own code |
| `p.captions(words, style)` | A text layer for each spoken phrase |
| `p.boxes(clip, find="faces")` | Boxes that follow what is in a clip |
| `p.adjust(at, until)` | Effects applied to everything beneath |
| `p.audio(path, at=0, until=None, start=0, gain=0)` | Sound from an audio or video file |
| `p.sfx(name, at, anchor="peak", gain=0)` | A built-in sound effect |
| `p.music(sections, bpm=120)` | Music made from code |
| `p.say(text, at, voice="af_heart")` | A line read by a voice |

Later layers draw on top. Set `z=` to override. Every layer accepts `name=`, which is used in errors.

### Placing and compositing

```python
layer.fit("cover")                  # cover (default), contain, stretch, blur_fill
layer.place("center", dx=0, dy=-120)
layer.move(x=[(0, -400), (0.3, 0)], ease=ease.out_expo)
layer.scale([(0, 1.0), (2.0, 1.15)])
layer.rotate(-4)
layer.opacity([(0, 0), (0.2, 1)])
layer.crop(x=0.1, y=0.0, w=0.8, h=1.0)
layer.blend("screen")               # normal, add, screen, multiply, overlay, difference, darken, lighten, contrast
layer.window(x=0.5, w=0.5, slant=40) # seen through part of the frame, and fitted to it
layer.mask(title, invert=False)     # seen only inside text or a drawing
clip.focus(0.4, 0.3)                # the point to keep in view when the source is cropped
clip.pin(0.47, 0.64, 0.09, radius=215)  # something round, at one place and size on every cut
clip.level(0.34)                    # measured and corrected, so that mixed sources sit together
layer.cutout()                      # keep the subject, needs the cutout extra
layer.cutout("person")              # made for people: keeps hands and feet, drops everything else
```

```python
title.behind(clip)                  # the subject of the clip is drawn over the title
```

`behind()` puts text, or any other layer, behind a person or a car. It keeps every setting of the clip, and finds the subject only while the layer is shown. `cutout()` is for a subject by itself, such as on another background. The subject is whatever stands out most, such as people, a car or a product, so look at a few frames before relying on it.

For people use `cutout("person")`, or `title.behind(clip, "person")`. It looks at the whole frame, then again closely, and keeps only the largest part, at twice the time. It needs one person who stands clear of others. In a crowd neither model knows whom to keep.

Finding the subject takes about 0.3 seconds for each source frame, the first time a frame is drawn or checked. The masks are kept, so checks, previews and renders after that are fast. Use it on short moments. Each frame is judged by itself, so an edge can flicker a little.

A window is given in shares of the frame, each a number or keyframes. The picture is fitted to the window at its largest, moves inside it, and never shows its edge. Windows that share an upright edge leave no gap. `blend("contrast")` draws the shape of a layer in black or white, whichever can be seen.

### Time

- `at` and `until` are in seconds on the output timeline. Beats are plain numbers in seconds, so they work anywhere a time does.
- Keyframe times are relative to the start of their layer. Every `at=` is on the output timeline, including those of `punch`, `freeze` and `stutter`, so a beat can be passed to any of them.
- Internally, every time is rounded once to an output frame index, and only integers are used after that. Two layers that meet at the same time never leave a gap or overlap.
- `until` is exclusive.

### Speed

```python
clip.speed(2.0)
clip.speed([(0, 2.5), (0.6, 0.3), (1.2, 2.0)], ease=ease.in_out_cubic)
clip.reverse()
clip.freeze(at=1.2, hold=0.4)
clip.stutter(at=2.0, frames=3, repeats=4)
```

A speed curve is integrated to find the source time for each output frame. The table is computed once when the edit is compiled, not during rendering. If the curve runs past the end of the source, `cai check` reports the exact shortfall.

Slow motion holds the nearest frame.

## Scenes

Whole scenes in one call. Start from these, not from a script that draws its own frames.

```python
from cai import Card, Pic, Project

jump = Pic("assets/jump.jpg", focus=(0.52, 0.35))
moon = Pic("assets/moon.jpg", circle=(0.50, 0.48, 0.13), reach=False)

p.shot(jump, at=beat[0], until=beat[2])
p.match([moon, sun, eye], times=beat[2:5], until=beat[5], radius=300)
p.split([a, b, c], at=beat[5], until=beat[8], slant=90)
p.poster([(0.4, Card("1–0", "The final", "19 July")), (0.6, jump)], at=beat[8], until=beat[12])
p.mark("26", at=0, until=beat[8])
```

| Method | Makes |
| --- | --- |
| `p.pic(pic, at, until)` | A picture or clip as one layer, with the settings of its `Pic` |
| `p.shot(...)` | One picture that lands hard and keeps coming |
| `p.split(...)` | Tall panels whose edges arrive from the sides |
| `p.strips(sets, times, until)` | Slanted strips whose pictures change one after another |
| `p.match(pics, times, until)` | The same shape in the same place, in one picture after another |
| `p.kaleido(...)` | A picture folded into a turning rose window |
| `p.lines(...)` | A picture cut out of bars or discs in one colour |
| `p.collage(parts, at, until)` | Photographs and sheets of colour laid over each other |
| `p.poster(panels, at, until)` | Pages that slide in: photographs, and a `Card` with one thing said large |
| `p.page(words, times, until)` | Words that fill the frame, with a picture inside them if you like |
| `p.performer(clip, at, until, ...)` | One person who holds the shot while the words, colours and copies behind them change |
| `p.frames(back, pics, times, until)` | Sharp small frames that jump about over a soft large shot. `keep=2` lets them pile up |
| `p.rows(text, at, until)` | One title in rows that slide opposite ways, most of them outlines |
| `p.bars(at, until, moves)` | Black bars that snap to a new height, and shut at 0.5 |
| `p.wall(files, at, until, text)` | A pull back from one photograph until a folder of them spells a word |
| `p.mark(text, at, until)` | Letters in a ring that never move |
| `p.solid(color, at, until)`, `p.surface(...)` | A flat colour, or a real wall or metal in that colour |
| `p.rush(pics, at, until)` | Columns of pictures that fly past, every other one the opposite way, and brake hard |
| `p.slices(pics, times, until)` | Pieces of pictures that shoot into new places on each of `times` |
| `p.pile(pics, at, until)` | Small frames that pile up along a path |
| `p.word(text, at, until)` | A word that lands as an upright streak of light |
| `p.letters(text, pics, at, until)` | Pictures that rush past inside very large letters |
| `p.nave(pics, at, until)` | A flight through pointed arches, with a picture in each. `jerk=1` jumps from one to the next |
| `p.arches(pics, times, until)` | Pictures in gothic windows, each rising from its foot |

A `Pic` holds what every use of a file has to know: `focus`, `circle`, `start` and `speed` for clips, `crop`, `cut` (`"person"` or `"anything"`, to keep only the subject), `tint` (`blood`, `ultra`, `gold`, `violet`, `mono` or a list of colours), `look`, and `level`, which is on unless it is 0. A path works anywhere a `Pic` does.

Every method returns its ordinary layers, so anything can be changed afterwards. A poster covers what is beneath it as it arrives, so let the shot before it run on for a quarter of a second.

### A performer

```python
p.performer(
    Pic("assets/dance.mp4", start=2.9, crop=(0.15, 0.16, 0.66, 0.66)),
    at=beat[0], until=beat[8],
    back=None,                                  # where it was filmed, or a #colour, or a picture
    words=[(beat[0], "HOLD"), (beat[4], "ON")],  # huge, and behind them
    flips=[beat[2], beat[4], beat[7]],           # the whole world changes colour for `hold` seconds
    copies=2, spread=0.19, lag=0.1,              # more of them at each side, a moment later
)
```

The person stays, and everything else changes. Use few flips, on the hits that matter. Fast flashes can harm people with epilepsy, so keep to three a second, and say so where the film is shown if it goes past that. Leave room above their head, because every hit zooms in.

A photograph of a statue works as well as a film of a person, and cuts out more cleanly. Give its `Pic` a `circle` around the face, and pass `radius=300, to=(0.5, 0.5)`. `title.hollow(3)` draws only the edges of letters.

### Style

One look for a whole film, in one place. Design it first, from one still frame, then make the scenes.

```python
from cai import Flip, Project, Style

style = Style(
    dark="#07070C", light="#F3EADB", accent="#FF3D17",
    flips=(Flip("#FF3D17", "#07070C #F3EADB"), Flip("#F3EADB", "#07070C #1D2BE0", ink="#1D2BE0")),
    font="Archivo", weight=900,
    level=0.3, look="", glow=0.1, halation=0.25, vignette=0.25, grain=0.09,
    texture="assets/plastic.jpg", wear=0.2, blend="screen",
)
p = Project(size="wide", style=style)
```

Every scene, and `p.text()`, takes its colours and lettering from it, unless told otherwise. The light, grain and texture lie over everything, words included. A `Flip` is what `performer()` turns into: the colour behind, the colours of the person from dark to light, and the colour of the words. `p.design` is the style of a project, so `p.design.accent` works in an edit. Without a style nothing changes.

Twelve are ready, each with colours, lettering, a surface and effects that belong together: `Style.named("blood")`. `cai list styles` lists them, and [styles.md](styles.md) shows them and says how to choose. Start there.

- `surface="rust"` puts a real wall or metal in place of flat colours. `p.surface(color, at, until, "marble")` does it once. `cai list surfaces` has the names.
- `letters="steel"`, `"gold"` or `"worn"` is what large words are made of. `performer()`, `page()` and `rows()` take their own `letters=`, and `""` is plain.
- `shadow=0.7` is cast by performers on what is behind them.

## Motion

Any numeric parameter accepts a number or a list of `(time, value)` keyframes:

```python
clip.scale(1.2)
clip.scale([(0, 1.0), (0.4, 1.2)])
clip.scale([(0, 1.0), (0.4, 1.2, ease.out_back)])   # easing for the move into this key
```

Easings: `linear`, `hold`, and the `in_`, `out_` and `in_out_` forms of `sine`, `quad`, `cubic`, `quart`, `expo`, `circ`, `back`, `elastic` and `bounce`. Also `ease.bezier(x1, y1, x2, y2)` and `ease.spring(stiffness, damping)`. Springs use the closed-form solution, so any frame can be computed directly.

Presets for movements that come up constantly:

| Method | Effect |
| --- | --- |
| `punch(at, amount, decay)` | Fast zoom in that settles |
| `shake(at, amount, decay)` | Camera shake from smooth noise, seeded |
| `drift(amount)` | Slow handheld movement |
| `push(amount)` | Steady zoom over the whole clip |
| `pulse(beats, amount)` | Small scale hit on each beat |
| `spin(at, degrees, duration)` | Fast rotation with blur, always landing upright |
| `whip(direction, duration, at)` | Fast directional pan with blur |

`at` defaults to the start of the clip.

Transforms on the same layer are combined into one matrix and sampled once. Zoom, shake, drift and rotation together cost one resample, not four, and stay sharper.

Moves that would show the edge of a clip automatically scale it up just enough to cover the frame, easing in and out of the extra size. Turn this off with `clip.fit("cover", edges="show")`, or fill the gap with a reflection using `edges="mirror"`. A clip that you place, move or shrink so that its edge shows is treated as a picture in the frame, and is left alone.

Motion blur: `layer.motion_blur(samples=8, shutter=180)`. It is applied only on frames where the layer moves more than two pixels.

## Text

```python
t = p.text("WAIT FOR IT", at=1.0, until=2.5, font="Anton", size=180, color="#FFFFFF")
t.stroke("#000000", 14)
t.shadow(dx=0, dy=12, blur=20, color="#00000088")
t.box("#FFE600", pad=(28, 14), radius=12)
t.wrap(width=900, align="center", leading=0.95)
t.tracking(-0.02)
t.animate("slam", by="word", stagger=0.05)
t.exit("drop", by="char", duration=0.2)
```

- `at` and `until` work as they do for clips, and so do `place`, `move`, `scale`, `rotate`, `opacity`, `punch`, `shake` and the other moves. `size` is in pixels.
- Text is centred on its capitals, from the top of the first line's to the last baseline. `place("bottom")` puts that edge on the frame's edge, so add a `dy`.
- `stroke(color, width)` reaches `width` pixels out from the letters and is drawn behind all of them.
- `by` is `"block"`, `"line"`, `"word"` or `"char"`. Each animation has a usual one. A `stagger` that is left out is fitted to the time on screen, and one that does not fit is an error.
- An exit continues in the direction of its animation, so `exit("drop")` falls away. The last unit is gone as the layer ends.
- Animations: `fade`, `rise`, `drop`, `slam`, `pop`, `slide`, `type`, `scramble`, `flip`, `stretch`, `blur_in`, `wave`, `outline_fill` and `glitch_in`.
- `t.fit(width=900, max_lines=2)` picks the largest size that fits.
- `font=` takes the name of a bundled or installed family, or a path to a font file. Missing fonts are an error with the closest matches listed. There is never a silent fallback.
- Variable fonts accept `weight` and `width` keyframes: `p.text(..., font="Archivo", weight=[(0, 100), (0.5, 900)])`.
- Text in scripts that join or reorder letters, such as Devanagari and Arabic, must be shaped correctly. Those scripts animate by word or grapheme cluster, never by code point: Devanagari by cluster, Arabic by word. `tracking` is an error for them, because it would pull the writing apart.

Twelve open-licensed families are bundled, each with its licence file beside it:

| Style | Families |
| --- | --- |
| Heavy condensed | Anton, Bebas Neue |
| Clean sans | Inter, Archivo (weight and width) |
| Serif | Playfair Display, DM Serif Display |
| Mono | JetBrains Mono |
| Handwritten | Caveat |
| Rounded | Fredoka |
| Display | Unbounded |
| Devanagari, with Latin | Baloo 2 (rounded), Anek Devanagari (weight and width) |

### Captions

```python
words = p.transcribe("assets/talk.mp4")          # cached, needs the speech extra
p.captions(words, style="pop", max_words=3, highlight="#FFE600")

# Only part of the recording: give the captions the same times as the sound.
p.audio("assets/talk.mp4", at=2.0, start=14.5, until=9.0)
for line in p.captions(words, "box", at=2.0, start=14.5, until=9.0):
    line.place("center", dy=300)
```

| Style | Looks like |
| --- | --- |
| `pop` | The word being said jumps and changes colour |
| `karaoke` | Words take the colour as they are said |
| `box` | A coloured box on the word being said |
| `minimal` | Plain and small |
| `single_word` | One large word at a time |
| `typed` | Writes itself: each word is a solid block just before it is said |

- Captions can also be given as the path of an `.srt` file or a list of `(start, end, word)`. The times of words within a subtitle are estimated from their lengths.
- `p.captions(words, clip=clip)` and `p.audio(clip)` take their times from a clip, so a talk can be cut into pieces and each piece keeps its own sound and words. The clip has to play at its own speed.
- A phrase ends after `max_words`, at the end of a sentence, or at a pause. It stays until the next one begins.
- `font`, `size` and `color` override the style. The text layers are returned, one for each phrase, and take the same methods as any other text apart from `animate` and `exit`.
- `transcribe()` returns a plain list of `(start, end, text)`, so correct a misheard name in it before it is used: `words[4] = words[4]._replace(text="Asha")`.
- `transcribe(path, language="hi", model="medium")` sets the language, which is otherwise detected, and the model: `tiny`, `base`, `small` (the default), `medium`, `large-v3` or `large-v3-turbo`. Larger ones hear better and take longer.
- Hindi needs a font that has it: `p.captions(words, font="Baloo 2")`.

## Effects, looks and transitions

All are available by name, take keyframes on numeric parameters and appear in `cai list`. `cai list effects` shows every parameter.

### Effects: `layer.fx(name, ...)`

| Group | Names |
| --- | --- |
| Space | `tilt`, `planet`, `droste`, `iris`, `eyelids` |
| Blur and light | `blur`, `directional_blur`, `radial_blur`, `zoom_blur`, `glow`, `halation`, `light_leak`, `flash`, `strobe` |
| Glitch | `rgb_split`, `slice_shift`, `block_glitch`, `scanlines`, `vhs`, `crt`, `pixel_sort`, `noise_displace` |
| Film | `grain`, `dust`, `scratches`, `gate_weave`, `vignette`, `film_burn`, `pixel_grid` |
| Lens | `fisheye`, `chromatic_edges`, `ripple`, `wave`, `mirror`, `kaleidoscope`, `tilt_shift` |
| Graphic | `posterize`, `threshold`, `halftone`, `line_screen`, `dither`, `pixelate`, `duotone`, `gradient_map`, `edges`, `invert`, `ascii`, `patch` |
| Time | `echo`, `trails`, `frame_hold`, `slit_scan` |
| Layout | `grid`, `split_screen`, `tile`, `picture_frame`, `torn_paper`, `sticker_outline` |
| Material | `steel`, `drip`, `worn`, `extrude`, `cast_shadow` |
| Dark | `solarize`, `woodcut`, `xerox`, `hellfire`, `melt`, `scan_drag`, `possess`, `shatter`, `smoulder` |
| Gothic | `only_color`, `vitrail` |

Effects run in the order they are added. One lasts as long as its layer, unless `at=` or `until=`, on the output timeline, say less. Its keyframes are timed from where it starts:

```python
clip.fx("flash", at=beat[8])                              # one flash, on a beat
clip.fx("rgb_split", at=beat[8], amount=[(0, 24), (0.3, 0)])
p.adjust(at=beat[4], until=beat[8]).fx("vhs")             # everything beneath
p.grain(0.08)                                             # the whole video, on top of everything
p.vignette(0.25)
```

`echo`, `trails`, `frame_hold` and `slit_scan` can look back at most 8 frames. Each keeps those frames in memory, so cai starts fewer workers when they are used. `strobe` runs at 3 flashes a second unless told otherwise, because faster can be unsafe to watch.

### Looks: `layer.look(name, strength=1.0)`

`clean`, `bleach`, `teal_orange`, `warm_film`, `cold_night`, `faded`, `high_contrast_bw`, `soft_bw`, `cross_process`, `neon`, `sepia` and `y2k`.

`layer.look("path/to/file.cube")` loads any standard LUT. `layer.grade(exposure, contrast, saturation, temperature, tint, lift, gamma, gain)` allows manual correction.

Neighbouring looks, tables and grades are merged into a single table, computed in float, so any number of them costs one lookup.

### Transitions: `p.cut(time, name, duration=...)`

`hard`, `dissolve`, `dip`, `flash`, `whip`, `zoom_through`, `spin`, `slide`, `push`, `wipe`, `luma_wipe`, `glitch`, `film_burn`, `shape_reveal`, `ink`, `mask_match` and `stretch`.

A transition is centred on its cut and needs spare source footage on both sides. If there is not enough, error `E003` says how much is missing and suggests a new `start` or a shorter duration.

`luma_wipe` follows the brightness of the outgoing clip. `mask_match` opens in the shape of whatever stands out in it, such as a ship against the sky. `p.cut()` joins the topmost clips that end and start at that time, and layers above them stay in place.

## Audio and beats

```python
song = p.audio("assets/track.mp3", start=12.0, gain=-3)
song.fade(in_=0.05, out=0.8)
beat = song.beats()              # beat[0] is the first beat at or after the start
bar = song.downbeats()
hit = song.hits(min_gap=0.12)    # strong onsets, for accents
level = song.level(band="bass")  # an envelope that can drive any parameter

clip.scale(level.map(1.0, 1.12))
song.duck(under=voice, amount=-10)
p.sfx("whoosh", at=beat[8], anchor="peak")
```

- Beat tracking uses spectral flux, a tempo estimate and dynamic programming, written in numpy. It reports a confidence value. Below 0.6, `cai beats` says so, and the agent should set the grid with `song.beats(bpm=128, offset=0.21)`.
- Loud music can fit half or double its tempo equally well. `beat[::2]` halves the grid, and `beats(bpm=...)` sets it.
- A video layer is silent. `p.audio(clip)` adds its sound, at the same times. A file can also be given with times of its own.
- Sound is cut where the video ends, and `fade(out=...)` finishes there.
- `anchor="peak"` places a sound so its loudest point lands on the given time, not its first sample.
- A line from `p.say()` is a sound like any other, and `line.words` has the times of its words: `p.captions(line.words, "typed", at=line.at)`. The first letter of a voice is its language, so `hf_alpha` reads Hindi. The words need the speech extra too.
- Built-in sound effects are synthesised from code: `whoosh`, `impact`, `riser`, `sub_drop`, `click`, `glitch`, `shutter` and `tape_stop`.
- All mixing happens in 32-bit float at 48 kHz. The final mix is normalised to a loudness target (-14 LUFS by default, or `Project(loudness=...)`) with a true peak limit of -1 dBTP.
- Audio placement is accurate to the sample. It is never rounded to a video frame.

### Music from code

```python
song = p.music("drone:8 build:8 silence:1 drop:32 end:8", bpm=150, chords="Em C G D", drums="breaks")
p.sfx("impact", at=song.section("drop"))
for n, at in enumerate(song.beats()):
    ...
```

Each section has a length in beats: `drone`, `calm`, `pulse`, `groove`, `build`, `drop`, `silence` or `end`. A chord lasts four beats. `drums` is `four`, `breaks` or `half`. The beats are known and not measured, so cuts land exactly. The same line always makes the same track.

## Boxes that follow

```python
crew = p.video("assets/crew.mp4", at=0, until=3).push(0.3)
p.boxes(crew, label="human #", most=4)                     # every face, numbered from the left
p.boxes(crew, (0.40, 0.10, 0.12, 0.20), shape="circle")    # one thing, marked where the boxes begin
```

A marked box is given as shares of the source: left, top, width and height. Boxes go wherever the clip goes, through crops, zooms and shakes, but not through effects that bend the picture. `small=True` finds the faces of a crowd and is slower. What is found is cached.

## Assets made from code

When the brief asks for something that was not supplied, make it with code.

```python
import math

import skia

def burst(canvas, frame):
    paint = skia.Paint(AntiAlias=True, Color=skia.Color(255, 230, 0), StrokeWidth=8)
    length = 500 * frame.progress
    for i in range(24):
        angle = i / 24 * math.tau
        canvas.drawLine(
            540, 960, 540 + math.cos(angle) * length, 960 + math.sin(angle) * length, paint
        )

p.draw(burst, at=2.0, until=2.6)
```

`frame` provides `index`, `time`, `progress` (0 to 1), `size`, `fps` and `rng`, a random generator seeded from the project seed, the layer and the frame index. `frame.fixed("name")` is one whose numbers stay the same for the whole layer. The canvas and `frame.size` are in project pixels, in a draft too. To write pixels directly, use `frame.pixels`, the canvas's own memory, and `frame.ctx`, which is what an effect is given.

Parameters after `canvas` and `frame` need defaults, and take keyframes like those of an effect: `p.draw(burst, at=2.0, until=2.6, reach=[(0, 0), (0.4, 500)])`.

Ready-made generators are used by name. `cai list generators` shows every parameter.

```python
p.draw("mesh_gradient", at=0, until=8, colors="#FF5F6D #FFC371 #6A3093")
p.draw("confetti", at=6, until=9, count=250)
p.draw("counter", at=1, until=4, last=12500, prefix="₹", font="Inter").move(y=-300)
p.draw("waveform", at=0, until=8, file="assets/voice.mp3")
```

| Kind | Generators |
| --- | --- |
| Backgrounds | `gradient`, `mesh_gradient`, `noise`, `paper`, `grid_lines`, `rays` |
| Many small things | `particles`, `starfield`, `confetti` |
| Single figures | `blob`, `waveform`, `counter`, `glint`, `button`, `ring_text` |
| Charts | `world_map`, `line_graph` |
| Typing | `typed_wall`: one line typed until it fills the frame, and goes wrong |
| Gothic | `arch`: a pointed window, and `nave_flight`, which `p.nave()` uses |
| Rush | `photo_rush`: columns or rows of photographs that fly past in opposite directions and brake |
| Walls | `screen_wall` and `photo_wall` of your own files, `light_wall` of lamps that spell a word |
| Small marks | `mark`: a few letters in a ring |

Particle positions are computed directly from time, not stepped frame by frame. A picture made by code is the size of the frame, and can be moved, scaled, faded, blended and given effects like a clip. `gradient` with one colour is a flat background.

A layer that does not change is drawn once and reused, even while it moves.

Put draw functions in `effects.py` when the edit is still changing. A segment's cache key includes the whole file that defines its draw function, so a function kept in `edit.py` makes its segments render again after any change to the edit.

## Writing a new effect

```python
import cv2
import numpy as np

from cai import effect

@effect(name="ghost", version=1)
def ghost(frame, ctx, shift: float = 12.0, mix: float = 0.4):
    """Offset copy of the frame, mixed over the original."""
    matrix = np.float32([[1, 0, shift], [0, 1, 0]])
    moved = cv2.warpAffine(
        frame, matrix, ctx.size, dst=ctx.scratch(), borderMode=cv2.BORDER_REFLECT
    )
    return cv2.addWeighted(frame, 1 - mix, moved, mix, 0, dst=ctx.out())
```

The contract:

- Input and output are `uint8` BGRA arrays with premultiplied alpha, height by width by 4.
- Never modify `frame`. Write to `ctx.out()`.
- Take working memory from `ctx.scratch()`. Do not allocate full frames.
- Do not use global state, the clock or unseeded randomness. Use `ctx.rng`.
- Distances are in pixels at full project size. Multiply by `ctx.scale` so drafts match the final.
- The type hints, defaults and docstring become the entry in `cai list`. `Annotated[float, (0, 1)]` sets limits and `Literal["left", "right"]` a set of names.
- Say `opaque=True` if it never makes a solid picture see-through. What is beneath is then not drawn.
- Say `pointwise=True` if each pixel depends only on itself. See-through layers then arrive with their real colours, not premultiplied.
- Use `ctx.time`, `ctx.index`, `ctx.progress` or `ctx.rng` only if it moves. An effect that never asks for them is run once for a layer that stands still.
- `ctx.keep(key, make)` keeps a table or texture. It may depend only on the key and the frame size.

Effects that need earlier frames must say how many:

```python
@effect(name="ghost_trail", version=1, history=6)
def ghost_trail(frame, ctx, fade: float = 0.6):
    """Fading copies of the previous frames."""
    out = ctx.out()
    out[:] = frame
    for age in range(1, 7):
        cv2.addWeighted(out, 1.0, ctx.past(age), fade**age * 0.3, 0, dst=out)
    return out
```

`history` must have a fixed limit, at most 24. It tells a worker how many frames to prepare before its segment starts, so the result is the same however the video was divided. Feedback without a limit is not allowed.

Transitions are written the same way, and `t` runs from 0 to 1:

```python
@transition(name="fade", version=1)
def fade(before, after, ctx, t):
    """One clip fades into the other."""
    return cv2.addWeighted(before, 1 - t, after, t, 0, dst=ctx.out())
```

Effects are loaded by module and name so that workers can import them. Lambdas and nested functions are rejected with a message explaining this.
