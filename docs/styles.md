# Catalogue of styles

Colours, lettering, surfaces and effects that belong together. **Choose one before making any scene**, so that nothing is picked by instinct halfway through.

The same list is in the code (`src/cai/styles.py`), so a film can use it by name:

```python
from cai import Project, Style

p = Project(size="wide", style=Style.named("blood"))             # as it is
p = Project(size="wide", style=Style.named("blood", grain=0.1))  # with a change
```

`cai list styles` prints it. After changing a style, run `python docs/styles/sheet.py` to draw the pictures again, and correct this page.

## Choose by mood

| Style | For | Font | Large words | Surface |
| --- | --- | --- | --- | --- |
| `blood` | Dark and violent: rap, horror, sport, anything that hits | Anton | steel, or black worn ink on red | `rust` |
| `noir` | Quiet and serious: crime, memory, portraits, grief | Archivo | plain, or thin and hollow | `plaster` |
| `cathedral` | Gothic and holy: faith, history, fantasy, luxury | DM Serif Display | gold | `marble` |
| `ultra` | Pure ultramarine and black: art, fashion, technology, statements | Anton | near-black worn ink straight on the blue | `concrete` |
| `ember` | Fire and heat: ritual, desert, struggle, summer nights | Anton | worn, or gold | `earth` |
| `frost` | Cold and distant: space, science, loneliness, machines | Archivo | steel, or thin and hollow | `metal` |
| `acid` | Toxic and loud: raves, hackers, skating, warnings | Unbounded | black worn ink on acid green | `scraped` |
| `thermal` | Abstract heat: music visuals, feelings, dreams, no story needed | Unbounded | soft and glowing, or the picture inside the letters | `leather` |
| `paper` | Print on pale paper: essays, history, documentary, museums | Playfair Display | worn ink | `plaster` |
| `street` | Concrete and hazard yellow: city, protest, work, streetwear | Bebas Neue | black worn stencil on yellow | `asphalt` |
| `jungle` | Deep green and orange: nature, travel, animals, myth | Anton | worn, in cream | `paint` |
| `chrome` | Clean silver: cars, products, the future, the year 2000 | Unbounded | steel | `slabs` |

Each row below shows a title in rows, a colour flip, a tinted photograph and a page of type.

![blood, noir, cathedral, ultra](styles/1.jpg)
![ember, frost, acid, thermal](styles/2.jpg)
![paper, street, jungle, chrome](styles/3.jpg)

## Rules for colour

1. **Five colours and no more:** dark, deep, accent, second, light.
2. **About 60 / 30 / 10.** Most of the frame is dark and deep, a third is light or the pictures, and the accent is the hit. A full screen of accent is for a drop, not for a verse.
3. **Never plain black behind something cut out.** Use `p.surface(deep, ...)` and a `cast_shadow`, so that it stands somewhere.
4. **Photographs join the film.** Tint any whose own colours fight the style: `Pic(..., tint=f"{dark} {deep} {accent} {light}")`, or dark to `second` to light for a quiet one. Skin, stone and old paintings can stay natural.
5. **One exception, once.** Keep a colour out of the whole film, then use it for the shot that matters.
6. **Do not mix two styles** in one film. If a chapter must differ, change the surface or the tint and keep the colours.

## What goes with what

| Pair | Feels | Style |
| --- | --- | --- |
| Red and black | Danger, power | `blood` |
| Red, black and steel | The same, but heavier and more expensive | `blood` with `letters="steel"` |
| Gold and deep violet | Holy, rich | `cathedral` |
| Ultramarine and black | Art, certainty | `ultra` |
| Orange and near-black | Heat, struggle | `ember` |
| Pale blue and steel | Cold, far away | `frost` |
| Acid green and black | Poison, screens | `acid` |
| Violet, pink and amber | Dream, heat camera | `thermal` |
| Yellow and black | Warning, street | `street` |
| Deep green and burnt orange | Wild, old | `jungle` |
| Red ink on cream | Print, history | `paper` |

Usually wrong together: red with teal or green, two bright accents of the same size, warm brown with acid colours, pure white with film grain.

## Effects by what they are for

| To make | Use |
| --- | --- |
| Steel or gold words | `letters="steel"`, or `line.fx("steel")`, with `colors=` for another metal |
| Words that bleed | `line.fx("drip", amount=[(0, 0), (0.6, 1)])`. Best on plain words with flat feet |
| Paint running down a picture | `clip.fx("drip", color="#070405")` |
| Stencil, old print | `letters="worn"`, or `fx("worn", amount=0.2)`. Above 0.4 it is hard to read |
| Thick, solid words | `fx("extrude", depth=60, color=...)` |
| A cut-out that belongs in its place | `fx("cast_shadow")` |
| A real wall in any colour | `p.surface("#4A0507", at, until, "rust")` |
| Old film | `grain`, `scratches`, `gate_weave`. `dust` draws hairs that look like dirt on faces |
| Heat and light | `halation`, `glow`, `film_burn`, `light_leak` |
| A broken signal | `slice_shift` keeps the colours. `block_glitch` and `rgb_split` add their own |
| Poster print | `halftone`, `threshold`, `posterize`, `p.lines()` |
| Abstract | `gradient_map`, `noise_displace`, `pixel_sort`, `kaleidoscope`, `trails` |
| Horror, madness | `hellfire` (edges burn), `woodcut` (black ink on red), `solarize`, `xerox`, `possess`, `scan_drag`. One for each shot, never one for the film |
| Letters or pictures that come apart | `melt` and `shatter`, with `amount=` from 0. `smoulder` burns a hole |

Three effects at a time is plenty: one for the words, one for the surface, one for the whole film.

## Surfaces

Real scanned walls and metal from Poly Haven (CC0, no credit needed). They are grey, and take any colour.

| Name | What it is |
| --- | --- |
| `rust` | Metal that has rusted through its paint |
| `streaks` | Painted metal with long dark runs |
| `concrete` | A stained concrete wall |
| `slabs` | Clean concrete slabs with bolt holes |
| `earth` | Dry earth, cracked open |
| `paint` | A painted wall that peels |
| `plaster` | Smooth plaster, almost flat |
| `scraped` | A floor scraped down through its paint |
| `marble` | Split marble |
| `leather` | Worn hide, soft and cloudy |
| `metal` | Scratched metal plates |
| `flaking` | A wall that falls off in flakes |
| `crackle` | Fine deep cracks all over |
| `asphalt` | A road with cracks |

## Every style

### blood

Dark and violent: rap, horror, sport, anything that hits.

- **Colours:** dark `#070405`, deep `#4A0507`, accent `#D8120C`, second `#9AA3AD`, light `#EFE7DC`
- **Large words:** Anton, steel, or black worn ink on red
- **Behind things:** `rust`
- **Effects:** `steel`, `drip`, `worn`, `cast_shadow`, `halation`, `slice_shift`
- **Cuts:** `hard`, `flash`, `glitch`
- **Keep out:** blue, green and teal, which turn it into Christmas or a superhero

### noir

Quiet and serious: crime, memory, portraits, grief.

- **Colours:** dark `#060607`, deep `#1E1F22`, accent `#C9C7C2`, second `#6B6C70`, light `#F2F0EB`
- **Large words:** Archivo, plain, or thin and hollow
- **Behind things:** `plaster`
- **Effects:** `grain`, `dust`, `scratches`, `gate_weave`, `light_leak`
- **Cuts:** `hard`, `dissolve`, `dip`
- **Keep out:** any colour at all, except one thing in red, once

### cathedral

Gothic and holy: faith, history, fantasy, luxury.

- **Colours:** dark `#08060D`, deep `#2A1238`, accent `#C9962F`, second `#7A2130`, light `#F2E4C6`
- **Large words:** DM Serif Display, gold
- **Behind things:** `marble`
- **Effects:** `steel`, `glow`, `light_leak`, `kaleidoscope`, `dust`
- **Cuts:** `dissolve`, `luma_wipe`, `dip`
- **Keep out:** neon, and any sans serif letters

### ultra

Pure ultramarine and black: art, fashion, technology, statements.

- **Colours:** dark `#05050C`, deep `#0E0E8C`, accent `#2222F0`, second `#8E93FF`, light `#F5F6FF`
- **Large words:** Anton, near-black worn ink straight on the blue
- **Behind things:** `concrete`
- **Effects:** `worn`, `halftone`, `threshold`, `gradient_map`
- **Cuts:** `hard`, `push`, `wipe`
- **Keep out:** a second bright colour

### ember

Fire and heat: ritual, desert, struggle, summer nights.

- **Colours:** dark `#0A0503`, deep `#5A1C06`, accent `#F0670F`, second `#B3260B`, light `#FFE3B5`
- **Large words:** Anton, worn, or gold
- **Behind things:** `earth`
- **Effects:** `halation`, `film_burn`, `light_leak`, `noise_displace`
- **Cuts:** `film_burn`, `flash`, `hard`
- **Keep out:** cold white, and clean flat backgrounds

### frost

Cold and distant: space, science, loneliness, machines.

- **Colours:** dark `#05080C`, deep `#12303D`, accent `#6FB9CF`, second `#8794A0`, light `#EDF5F7`
- **Large words:** Archivo, steel, or thin and hollow
- **Behind things:** `metal`
- **Effects:** `steel`, `scanlines`, `chromatic_edges`, `tilt_shift`, `glow`
- **Cuts:** `hard`, `zoom_through`, `dissolve`
- **Keep out:** warm brown, and anything that looks handmade

### acid

Toxic and loud: raves, hackers, skating, warnings.

- **Colours:** dark `#060803`, deep `#1D3307`, accent `#B8FF14`, second `#FF2E7E`, light `#F6FFE0`
- **Large words:** Unbounded, black worn ink on acid green
- **Behind things:** `scraped`
- **Effects:** `block_glitch`, `dither`, `pixel_sort`, `rgb_split`, `crt`, `threshold`
- **Cuts:** `glitch`, `hard`, `stretch`
- **Keep out:** pink over more than a tenth of the frame

### thermal

Abstract heat: music visuals, feelings, dreams, no story needed.

- **Colours:** dark `#0C0420`, deep `#5A0F8C`, accent `#FF3D6E`, second `#FFA51F`, light `#FFF6C9`
- **Large words:** Unbounded, soft and glowing, or the picture inside the letters
- **Behind things:** `leather`
- **Effects:** `gradient_map`, `noise_displace`, `trails`, `pixel_sort`, `glow`, `kaleidoscope`
- **Cuts:** `ink`, `luma_wipe`, `dissolve`
- **Keep out:** natural photographs without gradient_map, which look like mistakes here

### paper

Print on pale paper: essays, history, documentary, museums.

- **Colours:** dark `#15120F`, deep `#B9AC93`, accent `#B8261C`, second `#2F4A5C`, light `#EBE1CE`
- **Large words:** Playfair Display, worn ink
- **Behind things:** `plaster`
- **Effects:** `worn`, `halftone`, `torn_paper`, `cast_shadow`
- **Cuts:** `hard`, `slide`, `push`
- **Keep out:** glow, neon and metal

### street

Concrete and hazard yellow: city, protest, work, streetwear.

- **Colours:** dark `#0C0C0D`, deep `#3A3B3D`, accent `#FFC400`, second `#8C8E90`, light `#EEEDE8`
- **Large words:** Bebas Neue, black worn stencil on yellow
- **Behind things:** `asphalt`
- **Effects:** `worn`, `halftone`, `sticker_outline`, `vhs`, `drip`
- **Cuts:** `hard`, `whip`, `push`
- **Keep out:** blue, and more than one yellow

### jungle

Deep green and orange: nature, travel, animals, myth.

- **Colours:** dark `#060D08`, deep `#14361F`, accent `#E4672A`, second `#6E9A4B`, light `#EFE6C4`
- **Large words:** Anton, worn, in cream
- **Behind things:** `paint`
- **Effects:** `halation`, `light_leak`, `dust`, `worn`, `noise_displace`
- **Cuts:** `hard`, `luma_wipe`, `ink`
- **Keep out:** pure red, and greens brighter than the leaves

### chrome

Clean silver: cars, products, the future, the year 2000.

- **Colours:** dark `#0A0C10`, deep `#39465A`, accent `#4D6BFF`, second `#AEBFD0`, light `#F5F8FB`
- **Large words:** Unbounded, steel
- **Behind things:** `slabs`
- **Effects:** `steel`, `chromatic_edges`, `fisheye`, `glow`
- **Cuts:** `zoom_through`, `whip`, `flash`
- **Keep out:** grain, dust and worn edges: here everything is new

## Fast scenes

`p.rush` (columns of pictures flying past), `p.slices` (pieces in new places on black), `p.pile` (small frames that stack up), `p.word` (type that lands as a streak of light) and `p.letters` (pictures inside large letters). As commands: `cai add rush ...` and so on.

## Gothic scenes

| To make | Use |
| --- | --- |
| A flight through cathedral arches, a picture in each | `p.nave(pics, at, until, travel=4, jerk=0.8)`. With `jerk`, `travel` equal to the number of beats lands one arch on each |
| An altarpiece of pictures in pointed windows | `p.arches(pics, times, until)` |
| Black and white with one colour left | `fx("only_color", color="#D0101A")`. Raise `least` if skin is caught |
| Stained glass that lights up from the middle | `fx("vitrail", lit=[(0, 0.4), (1, 1)])` |

Keep `nave` to about one arch a beat: twice that flashed more than 3 times a second. `rgb_split` brings in blue and cyan, so leave it out of a film with one colour.
