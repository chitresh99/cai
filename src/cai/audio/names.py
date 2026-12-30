"""Built-in sounds and their usual lengths in seconds. Light, so an edit can check names."""

SOUNDS = {
    "whoosh": 0.6,
    "impact": 1.2,
    "riser": 2.0,
    "sub_drop": 1.5,
    "click": 0.03,
    "glitch": 0.35,
    "shutter": 0.16,
    "tape_stop": 0.8,
}
SECTIONS = {  # of music made by p.music()
    "drone": "A low hum and a clock",
    "calm": "Soft chords and single notes",
    "pulse": "A quiet beat with bass",
    "groove": "A steady beat with chords",
    "build": "A beat that grows, with a riser and a roll",
    "drop": "A hit, then everything at once",
    "silence": "Nothing at all, which makes what follows larger",
    "end": "A hit that rings out",
}
DRUMS = ("four", "breaks", "half")
BANDS = {"all": (20, 16000), "bass": (20, 160), "mid": (160, 2500), "high": (2500, 16000)}

# Speech models, smallest first. Larger ones hear better, and are slower.
WHISPERS = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo")
WORD_EDGE = 0.06  # seconds by which the times of a word may be wrong
