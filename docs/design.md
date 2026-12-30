# Design

How cai is built, and why.

## The idea

Without cai, an agent asked for a video writes the decoding, compositing, easing, text layout and encoding from scratch every time. That is slow, and most of the bugs live there.

cai keeps all of that in one package. Each project then contains only what is specific to that video:

1. `edit.py`, the edit itself.
2. `effects.py`, optional, for effects that do not exist in cai yet.
3. `assets/`, given by the user or generated from code.
4. `reference/`, videos or images showing the target style for this video.

A shared `references/` folder holds the styles the user likes in general. See [References](references.md).

Five rules drive every design decision:

- **The common case is one line.** A beat-synced punch-in should not need a custom function.
- **The agent can see.** Any frame, cut or transition can be inspected as an image in well under a second, without rendering the video.
- **Every frame is a pure function of its index.** Frame 412 looks the same whether it is rendered alone, in order, or on another worker. Caching, parallelism and instant previews all depend on this.
- **Only changed parts render again.**
- **Errors say how to fix the problem.** The reader is a model, so messages are specific and include the correction.

## Dependencies

There are four runtime dependencies. Adding a fifth needs a measured reason written in this section.

| Package | Used for | Why this one |
| --- | --- | --- |
| `av` (PyAV) | Decode, encode, mux, audio | Direct access to packets and timestamps, no subprocess pipes |
| `opencv-python-headless` | Every operation on full frames | About 20 times faster than Skia for rotation in our test |
| `skia-python` | Text, shapes, paths, masks | Excellent type and vector quality, very fast on small areas |
| `numpy` | Shared frame memory, audio analysis | Everything above already speaks it |

Together they take roughly 400 MB on disk, nearly all of it compiled codecs and image libraries. "Lightweight" here means fast startup, low memory and very little Python code. It does not mean a small install.

Optional extras are never imported unless used:

| Extra | Adds | Command |
| --- | --- | --- |
| `speech` | Word-level transcription for captions, using `faster-whisper` | `uv sync --extra speech` |
| `cutout` | Subject masks, using `onnxruntime` and a segmentation model | `uv sync --extra cutout` |
| `voice` | A voice that reads lines, using `kokoro-onnx`; a 350 MB download | `uv sync --extra voice` |

They run on the CPU. Their models are downloaded once, the first time they are needed, to `~/.cache/cai/models` or the folder named by `CAI_MODELS`: 480 MB for speech and 5 MB for cutouts, with another 26 MB for `cutout("person")`. Nothing is ever uploaded. The model that finds faces for `cai check` is 230 KB and comes with cai.

cai needs no API keys.

## Engine design

### Stages

1. **Load.** Import `edit.py` and call `edit()`. The API only records what was asked. No media is decoded here, except a track whose beats, hits or levels the edit reads, and that analysis is cached.
2. **Compile.** Resolve times to frames, evaluate speed curves, combine transforms, merge colour operations, remove hidden layers and split the video into segments. The result is a `Plan`: frozen dataclasses that can be pickled and hashed.
3. **Schedule.** Look up each segment in the cache and send the missing ones to workers, most expensive first.
4. **Render.** Each worker decodes, composites and encodes its own segment.
5. **Join.** Copy the encoded packets into one file without encoding again, add the audio and write the file.

The Plan is the boundary. Nothing after stage 2 knows about `edit.py`, and nothing before stage 3 touches a pixel.

### Frame format

One format everywhere: `uint8` BGRA, premultiplied alpha, 1080x1920 uses 8.3 MB. OpenCV and Skia can both work on the same memory with no copy.

This is the most important performance rule in the project. In our test, drawing a full-size image whose format did not match the target took 20 ms. With matching formats it took under 1 ms. Convert once on decode, once on encode and never in between.

8-bit is the default because it is several times faster. Colour chains that would cause banding are combined into one table computed in float. Grain added at the end hides what remains.

### Who does what

| Work | Library |
| --- | --- |
| Scale, rotate, perspective, displacement on frames | OpenCV `warpAffine`, `warpPerspective`, `remap` |
| Colour | OpenCV `LUT`, `transform`, precomputed tables |
| Blending full frames | OpenCV, or numpy with `out=` |
| Text, shapes, paths, masks | Skia |
| Decode, encode, mux | PyAV |

Skia never transforms or filters a full frame. OpenCV never draws text.

### Compositing rules

- A single opaque clip with no effects skips compositing.
- Layers under an opaque full-frame layer are not decoded.
- Each layer tracks its bounding box, and only that area is blended.
- Blurs with a radius above 8 px run at quarter size.
- The colours of a still picture are changed once for each size it is shown in, not on every frame.
- A layer whose look and effects are the same as on the frame before is not drawn again.
- Text is rasterised once per piece that moves and stored as a sprite. Animating position or opacity moves the sprite and does not draw the text again. Growing text is drawn at a few fixed sizes, half an octave apart, so it is sharp at every size and exact at rest. When every piece is at rest, whole lines are drawn instead, shaped as one.
- Frame memory comes from a fixed pool. No full-frame allocation is allowed inside the frame loop, and a test enforces it for Python, numpy and OpenCV results. PyAV still allocates the frames it decodes and converts, because it cannot write into memory it is given.

### Decoding

- Each worker keeps one decoder open per source and reads forward. It seeks only when the target is behind it, or further ahead than the next keyframe.
- Frames are selected by timestamp, never by counting. Phone footage often has a variable frame rate.
- Rotation metadata is applied on decode.
- HDR footage is detected and refused with an error, because cai cannot convert it yet.
- Reversed clips decode one group of frames at a time and play it backwards, so memory stays flat.

### Segments and workers

- The video is split at hard cuts first, then long shots are divided so each segment is 1 to 4 seconds.
- Workers are processes started with `spawn`, so behaviour is the same on macOS, Linux and Windows. They stay alive for the whole render.
- Each worker sets OpenCV and the encoder to one thread. Parallelism comes from the number of workers. Letting both multiply makes rendering slower. The default is one worker per core, or fewer when free memory would not hold them with 1 GB to spare. Override it with `--workers`.
- Files of pictures no longer on screen are closed once 256 MB of them are open, so an edit can use hundreds of photographs.
- Every segment uses identical encoder settings, starts on a keyframe and has closed groups of pictures. This is what makes joining without encoding again safe.
- Files are written under a temporary name and renamed when complete, so an interrupted render never leaves a broken file and always resumes from the cache.

### Cache

A segment's key is a hash of:

- Its part of the Plan, including parameters and seeds.
- Each source file's path, size, modified time and a hash of its first and last 64 KB.
- The source code and version of each effect it uses. For project effects, the whole of `effects.py`.
- For each `p.draw()` layer in the segment, the whole file that defines its function.
- Font files.
- Output size, frame rate, encoder settings and the cai engine version, which is a hash of the engine's own source so it never has to be raised by hand.

Changing one title renders only the segments where that title appears. Changing only the audio renders no video.

The cache also stores probe results, beat data, transcripts, masks, tracks, music, voices and sheets of small pictures.

### Encoding

| Mode | Size | Encoder |
| --- | --- | --- |
| `--draft` | Half | x264 `ultrafast`, CRF 28 |
| default | Full | x264 `veryfast` without partitions and with `subme=1`, CRF 17 |
| `--best` | Full | x264 `slow`, CRF 16 |

Grain is the most expensive thing to encode. On the typical fast edit, those two settings took encoding from 82 ms to 34 ms a frame, and CRF 17 brought the quality back to what it was (PSNR 42.1 against 41.8), for a quarter more bytes.

The same frames always encode to the same bytes. On CPUs with AVX-512, x264 is held to AVX2 to keep that true: its AVX-512 code gave differing packets in our tests.

Output is H.264 High, `yuv420p`, BT.709 with correct colour tags, AAC at 48 kHz, constant frame rate and the index at the front of the file.

### Errors

- Every error raised on purpose is a `CaiError` with a code, the location in `edit.py` and a suggested fix.
- A failing effect reports its name, layer, frame index and parameters, plus a `cai look` command that reproduces it.
- No bare `except`. Nothing falls back silently.

## Performance

### Measured before building

Small standalone tests on a 2-core cloud Linux machine with no GPU, Python 3.13, PyAV 19.1, skia-python 144.1. Frames are 1080x1920 and synthetic, so real footage will decode and encode more slowly. These numbers justify the design. They are not cai benchmarks.

| Operation | Slow way | Chosen way |
| --- | --- | --- |
| Draw a full-frame image | 20 ms, formats differ | 0.8 ms, formats match |
| Rotate and scale a frame | 69 ms, Skia | 3.4 ms, OpenCV |
| Large blur | 148 ms, Skia at full size | 3.9 ms, OpenCV at quarter size |
| RGB split | 20 ms, Skia shader on CPU | 1.8 ms, numpy slices |
| Headline text with stroke | | 0.4 ms, Skia |
| Colour curve | | 1.1 ms, OpenCV LUT |
| Zooming clip with text, encoded | 45 fps, one process | 67 fps, two workers and packet join |

The joined file had the correct frame count and evenly spaced timestamps. Import times were 46 ms for numpy, 45 ms for PyAV, 97 ms for OpenCV and 19 ms for Skia, which is why imports must be lazy.

### Budgets

Targets on the same class of machine. `cai bench` measures them and fails when one is missed by more than 15 percent.

| Metric | Target |
| --- | --- |
| `import cai` | Under 30 ms, no heavy imports |
| `cai --help` | Under 100 ms |
| Compile a 30 second, 60 layer edit | Under 50 ms |
| `cai look --at` with a warm cache | Under 500 ms |
| `cai check` on a 30 second edit | Under 3 s |
| Full-quality render of a typical fast edit | At least 30 fps, which is real time |
| Draft render | At least 90 fps |
| Render with nothing changed | Under 1 s |
| Render after changing one title | Only the affected segments |
| Peak memory per worker | Under 500 MB |
| Full-frame allocations inside the frame loop | 0 |

A "typical fast edit" is defined by `benchmarks/fast_edit.py`: 30 seconds, 40 cuts, shake and punch on every cut, one look, three titles, two blurs and grain. Never make that file easier in order to meet a target. `cai bench` also measures `benchmarks/cuts.py`, which has the same cuts and nothing else, and `benchmarks/motion.py`, which adds a punch and a shake to every cut, so that a slowdown can be placed.

### Working on speed

1. Measure first with `cai bench`, or with Python's own `cProfile`.
2. Remove work before speeding work up: skip layers, shrink areas, combine operations.
3. Then use OpenCV or numpy with `out=`.
4. Only then consider compiled code, with the measurement written down.

## Package layout

| Folder | What is in it |
| --- | --- |
| `src/cai/` | The API, which only records: `project.py`, `layer.py`, `scenes.py`, `rushes.py`, `naves.py`, `sound.py`, `style.py`, `styles.py`. Then `compile*.py`, which turn it into the `Plan` of `plan.py` |
| `src/cai/engine/` | Workers, frames, compositing, cache and join |
| `src/cai/media/` | Decoding, encoding, probing and following things in a clip |
| `src/cai/audio/` | Beats, mixing, loudness, music, sound effects, speech and voices |
| `src/cai/text/` | Fonts, layout, animations and captions |
| `src/cai/fx/`, `looks/`, `transitions/`, `generate/` | Effects, looks, transitions and generators |
| `src/cai/check/` | Every check, one module for each kind |
| `src/cai/study/` | Measuring references, and comparing with them |
| `src/cai/preview/` | The preview window and its server |
| `src/cai/fonts/`, `surfaces/` | Bundled fonts and surfaces, with their licences |
| `src/cai_cli/` | The `cai` command, and films made with commands. The engine never imports it |
| `tests/`, `benchmarks/`, `examples/`, `docs/` | What they say |

## Testing

The only media in the tests are the reference stills in `tests/stills`. Tests make their own small clips, with the frame number encoded in the pixels so that the exact frame shown can be verified.

The tests that matter most:

- **Order does not matter.** Frames rendered forwards, backwards, alone and on different workers are byte-identical before encoding. Runs for every registered effect.
- **Joins are invisible.** One worker and many workers produce the same frame count, timestamps and pre-encode pixels.
- **Timing is exact.** Adjacent clips leave no gap or repeated frame at 24, 29.97, 30 and 60 fps.
- **Sound stays in sync.** A clip with a flash and a click at the same moment stays within half a frame after ten minutes.
- **The cache is honest.** Changing any input changes the key. Changing nothing renders nothing.
- **Awkward sources work.** Variable frame rate, rotation metadata, odd dimensions, no audio track, mono audio and a non-zero start time.
- **Effects look right.** Small reference stills compared with a tolerance. Updating one, with `CAI_UPDATE_STILLS=1`, requires looking at the new image.
- **Drawings obey the same rules.** Every generator passes the order, still, draft and allocation tests of the effects.
- **Models are replaced.** Tests of captions and cutouts use stand-ins, so nothing is downloaded. The real mask model is tested only on machines that have it.
- **Study is accurate.** Generated videos with known cuts, tempo, zooms and text positions are measured correctly.
- **The loop does not allocate.** Tracked with `tracemalloc` over 100 frames.

```bash
uv run pytest
uv run cai bench
```

## Out of scope

- A graphical editor. The preview window only shows the work.
- Generating footage with AI models. Bring the results in as assets.
- Uploading or posting.
- 3D scenes. Render them elsewhere and import with alpha.
- Live or streaming video.
- A stable API, for now. Before 1.0, any release may change it, and the changelog says how.
