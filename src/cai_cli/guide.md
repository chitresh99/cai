# Making a film with cai commands

    cai new my-film --size wide --bpm 150 --font "JetBrains Mono" --accent F02020
    cd my-film                       # put pictures, clips and sound in assets/
    cai do <<'END'
    add audio assets/drop.mp3 --start 4.19 --until 20b
    pic woman assets/faust.mp4 --start 0.8 --focus 0.5,0.35 --tint "@dark 5B5856 @light"
    add rush assets/stills --at 0b --for 2b --columns 4 --accent blood
    add word "I CAN'T SLEEP" --at 0.1 --until 2b --size 150
    add shot woman --at 2b --for 2b --push 0.12
      + fx woodcut --rough 0.6 --at 3b
      + punch --at 3b
    END
    cai look --at 0.5 1.2            # stills in out/look. Look at them
    cai render --draft               # then cai render, and cai check out/film.mp4

**Send many commands at once with `cai do`.** It applies all of them or none. A line that starts with `+` belongs to the item above it. Every command is checked against the whole film, and one that breaks it changes nothing.

## Commands
- `add KIND ...` adds a scene, a picture, text or sound. `--id NAME` names it, or it becomes `shot1`, `shot2`.
- `on ID CHANGE ...` changes how it looks or moves: `fx`, `punch`, `scale`, `mask`. `fx ID EFFECT` is short for `on ID fx EFFECT`.
- `set ID --option value` corrects an item, `set ID 2 --option value` its second change, `set film ...` the film. `--unset option` takes one out.
- `move ID ... --by 1b` or `--to 4b` moves items with everything on them. `--before ID` draws them beneath that one.
- `remove ID`, `remove ID 2` for its second change, `undo`, `show`, `show ID`. `show --script` prints the film as commands.
- `help` lists all kinds and changes. `help rush woodcut` shows their options. `list effects` lists every effect.
- They work on `film.json` in this folder. Elsewhere, add `--film my-film`.

## Values
- **Times** are seconds, beats or frames: `1.5`, `2b`, `4f`, `6b+3f`. `--for 2b` can stand for `--until`. On a change, `--at +0.1` counts from where the item begins; otherwise times are those of the film.
- **Lists** have spaces between: `--times 0b 1b 2b`. `0b..4b/0.5b` is every half beat, without the last.
- **Places** are shares of the frame: `--places 0.1,0,0.3,1` is left, top, width, height.
- **Keyframes** are `time:value`, counted from where the item or effect begins: `--value 0:1 0.4:1.2:out_expo`.
- **Sound can drive a number**: `--value audio1~bass~1~1.2` goes from 1 to 1.2 with the bass.
- **Pictures** are files, folders (`rush`, `letters`), patterns such as `"assets/*.jpg"`, or names made with `pic`. Options can follow: `woman:tint=blood:focus=0.5,0.3`.
- **Colours** are `F02020`, or `@dark @light @accent @deep @second` from the film. A tint is two or more from dark to light, or `blood`, `ultra`, `gold`, `violet`, `mono`.
- **On or off**: `--sideways`, `--no-settle`.
- **Items made of several layers** can be changed one at a time: `on frames1.0 grade --exposure -1`.

## Fast scenes
`rush` (columns flying past), `slices` (pieces in new places), `pile` (frames that stack up), `frames` (a sharp frame over a soft one), `word` (type that lands as a streak), `letters` (pictures inside large letters), `rows` (a title in rows), `shot` (one picture that lands hard).

## Good habits
- Later items are drawn on top, unless `--z` says otherwise.
- Look at stills after every few scenes, and fix with `set`. Do not add everything first.
- Open `cai preview` so that the person can watch and press Stop. On error `E014`, stop working and ask them.
- Errors from the engine can show Python, such as `radius=30`. Here that is `--radius 30`.
- An effect that does not exist yet can be written once in `effects.py` beside `film.json`, and used by name.
