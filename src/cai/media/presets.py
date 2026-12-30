"""Encoder settings. Kept apart from the encoder so that planning does not import PyAV."""

# x264 uses one thread because rendering is already parallel, one segment per worker.
PRESETS = {
    "draft": {"preset": "ultrafast", "crf": "28", "profile": "high", "threads": "1"},
    # These two save half the time on grain. At 17 it measures as well as 18 does without them.
    "default": {
        "preset": "veryfast",
        "crf": "17",
        "profile": "high",
        "threads": "1",
        "x264-params": "partitions=none:subme=1",
    },
    "best": {"preset": "slow", "crf": "16", "profile": "high", "threads": "1"},
}
