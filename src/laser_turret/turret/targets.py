"""Typed YOLO-World target prompts for the live turret.

The operator types what to track, for example ``apple`` or
``apple, tennis ball:0.067``. Each entry is a YOLO-World text prompt with an
optional diameter in metres; the diameter turns the detected box size into a
range estimate. People, faces, body parts, and animals are refused as targets,
whatever the spelling around them. ``person`` and ``face`` are always detected
as veto classes instead.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Any target prompt containing one of these words is refused.
BLOCKED_WORDS = frozenset(
    {
        "person",
        "persons",
        "people",
        "human",
        "humans",
        "man",
        "men",
        "woman",
        "women",
        "child",
        "children",
        "kid",
        "kids",
        "boy",
        "boys",
        "girl",
        "girls",
        "baby",
        "babies",
        "adult",
        "pedestrian",
        "player",
        "crowd",
        "someone",
        "somebody",
        "guy",
        "lady",
        "face",
        "faces",
        "head",
        "heads",
        "eye",
        "eyes",
        "hand",
        "hands",
        "arm",
        "arms",
        "body",
        "selfie",
        "portrait",
        "animal",
        "animals",
        "pet",
        "pets",
        "dog",
        "dogs",
        "puppy",
        "cat",
        "cats",
        "kitten",
        "bird",
        "birds",
        "horse",
        "cow",
        "sheep",
    }
)
VETO_CLASSES = ("person", "face")
"""Always detected; the fire gate refuses to emit near them."""

DEFAULT_DIAMETERS_M: Mapping[str, float] = {
    "apple": 0.08,
    "orange": 0.075,
    "lemon": 0.06,
    "lime": 0.05,
    "tennis ball": 0.067,
    "baseball": 0.074,
    "softball": 0.097,
    "ball": 0.1,
    "balloon": 0.25,
    "plush toy": 0.2,
    "cup": 0.08,
    "bottle": 0.07,
}
FALLBACK_DIAMETER_M = 0.08
_ALLOWED_CHARACTERS = re.compile(r"^[a-z0-9][a-z0-9 \-']*$")


@dataclass(frozen=True, slots=True)
class TargetClass:
    prompt: str
    """Text sent to YOLO-World."""
    diameter_m: float
    """Physical size used to estimate range from the box; provisional unless measured."""


def validate_prompt(prompt: str) -> str:
    """Normalize one prompt, or raise ``ValueError`` if it may not be a target."""

    text = " ".join(prompt.strip().lower().split())
    if not text:
        raise ValueError("an empty target name is not allowed")
    if len(text) > 40 or not _ALLOWED_CHARACTERS.match(text):
        raise ValueError(f"target {prompt!r} must be 1-40 letters, digits, spaces, - or '")
    words = set(re.split(r"[ \-']+", text))
    words |= {word.removesuffix("s") for word in words}
    blocked = words & BLOCKED_WORDS
    if blocked:
        raise ValueError(
            f"target {prompt!r} refers to people, body parts, or animals ({min(blocked)}), "
            "which are never targets"
        )
    return text


def parse_targets(
    text: str, *, diameters: Mapping[str, float] = DEFAULT_DIAMETERS_M
) -> tuple[TargetClass, ...]:
    """Parse ``"apple, tennis ball:0.067"`` into validated target classes."""

    targets: list[TargetClass] = []
    for entry in text.split(","):
        if not entry.strip():
            continue
        name, separator, size = entry.partition(":")
        prompt = validate_prompt(name)
        if separator:
            try:
                diameter = float(size)
            except ValueError as error:
                raise ValueError(f"diameter for {prompt!r} must be a number in metres") from error
        else:
            diameter = diameters.get(prompt, FALLBACK_DIAMETER_M)
        if not math.isfinite(diameter) or not 0.01 <= diameter <= 1.0:
            raise ValueError(f"diameter for {prompt!r} must be between 0.01 and 1.0 m")
        if any(existing.prompt == prompt for existing in targets):
            continue
        targets.append(TargetClass(prompt, diameter))
    if not targets:
        raise ValueError("type at least one object to track, for example: apple")
    if len(targets) > 8:
        raise ValueError("track at most 8 kinds of object at once")
    return tuple(targets)


def detector_classes(targets: Iterable[TargetClass]) -> list[str]:
    """Target prompts followed by the veto classes, without duplicates."""

    classes = [target.prompt for target in targets]
    return classes + [name for name in VETO_CLASSES if name not in classes]


def format_targets(targets: Iterable[TargetClass]) -> str:
    return ", ".join(f"{target.prompt}:{target.diameter_m:g}" for target in targets)
