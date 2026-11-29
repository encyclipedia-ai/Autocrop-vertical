"""Wall-clock seconds per step of one run, printed as a single line.

A caller that only sees stdout can tell when a step started. It cannot tell
YOLO from the face cascade inside the people pass, or face tracking from
speaker scoring. Each step adds its seconds here and the CLI prints them
once, as `phase-timing: detect=2.8s people=18.3s people.yolo=4.2s ...`.

A dotted name is a part of the step before the dot. The parts of a step do
not have to add up to it.
"""
import time
from contextlib import contextmanager

LINE_PREFIX = "phase-timing:"

# The order steps run in. Names missing from here print after these.
ORDER = (
    "normalize",
    "detect",
    "people",
    "people.load",
    "people.read",
    "people.yolo",
    "people.faces",
    "speaker",
    "speaker.track",
    "speaker.audio",
    "speaker.crops",
    "speaker.score",
    "plan",
    "count",
    "encode",
    "mux",
)

_seconds = {}


def reset():
    _seconds.clear()


def add(name, seconds):
    _seconds[name] = _seconds.get(name, 0.0) + max(0.0, float(seconds))


@contextmanager
def timed(name):
    """Add the time spent inside the block, or inside a decorated function."""
    start = time.perf_counter()
    try:
        yield
    finally:
        add(name, time.perf_counter() - start)


def seconds():
    """A copy of the totals so far, in the order they print."""
    known = [name for name in ORDER if name in _seconds]
    extra = [name for name in _seconds if name not in ORDER]
    return {name: _seconds[name] for name in known + extra}


def line(total=None):
    parts = [f"{name}={value:.1f}s" for name, value in seconds().items()]
    if total is not None:
        parts.append(f"total={float(total):.1f}s")
    return " ".join([LINE_PREFIX] + parts)
