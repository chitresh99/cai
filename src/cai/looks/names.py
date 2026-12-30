"""The names of looks and the limits of grading, light to import."""

LOOKS = {
    "clean": "A little more contrast and colour",
    "bleach": "Bleach bypass: hard contrast, little colour",
    "teal_orange": "Teal shadows and orange highlights",
    "warm_film": "Warm, with soft highlights and lifted blacks",
    "cold_night": "Dark, blue and quiet",
    "faded": "Raised blacks and pale colour",
    "high_contrast_bw": "Black and white with deep blacks",
    "soft_bw": "Black and white with gentle greys",
    "cross_process": "Green shadows, yellow highlights and strong colour",
    "neon": "Vivid colour pushed towards magenta and cyan",
    "sepia": "Brown and cream, like an old print",
    "y2k": "Bright, cool and a little blown out",
}
# default, lowest and highest
GRADE = {
    "exposure": (0.0, -8.0, 8.0),
    "contrast": (1.0, 0.0, 4.0),
    "saturation": (1.0, 0.0, 4.0),
    "temperature": (0.0, -1.0, 1.0),
    "tint": (0.0, -1.0, 1.0),
    "lift": (0.0, -1.0, 1.0),
    "gamma": (1.0, 0.1, 10.0),
    "gain": (1.0, 0.0, 8.0),
}
NEUTRAL = {name: limits[0] for name, limits in GRADE.items()}
