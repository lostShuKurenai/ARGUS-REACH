"""Bounded Assist gaze transition history. Contains scalars and labels only."""

from collections import deque
import json
import os
from pathlib import Path
from typing import Any


class GazeTransitions:
    """Retain context for the first post-focus failure and report state changes."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.history: deque[dict[str, Any]] = deque(maxlen=24)
        self.first_failure: dict[str, Any] | None = None
        self._signature = None
        self._profile: str | None = None
        self._last_print_s = float("-inf")
        self._working = False
        self._failed_since: float | None = None

    def observe(self, sample: dict[str, Any], *, expected: bool = True) -> None:
        now = sample["monotonic_s"]
        allowed = sample["approved"]
        tracking = sample["tracking"]
        if sample["profile"] != self._profile:
            self._profile = sample["profile"]
            self._working = False
            self._failed_since = None
        if allowed and sample["hovered"] and tracking == "ACTIVE" and expected:
            self._working = True
        problem = expected and (not allowed or tracking in {"TRACKING_LOST", "UNACCEPTED", "STALE"}
                                or sample.get("observation_age_ms", 0) > 200)
        if problem:
            if self._failed_since is None:
                self._failed_since = now
        else:
            self._failed_since = None
        signature = tuple(sample[k] for k in ("profile", "layout", "approved", "approval_reason", "tracking",
                                              "selection", "release_lock", "mouse", "worker"))
        if signature != self._signature:
            self._signature = signature
            self.history.append(sample)
            if self.path and now - self._last_print_s >= .25:
                self._last_print_s = now
                print("[GAZE_TRANSITION]", json.dumps(sample), flush=True)
        if (
            self._working and self.first_failure is None and self._failed_since is not None
            and (not allowed or now - self._failed_since >= .6)
        ):
            self.first_failure = {"event": sample, "preceding_transitions": list(self.history)}
            print("[GAZE_FIRST_BLOCK]", json.dumps(sample), flush=True)

    def snapshot(self) -> dict[str, Any]:
        return {"first_failure": self.first_failure, "recent_transitions": list(self.history)}

    def save(self) -> None:
        if self.path is not None:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self.snapshot(), stream, indent=2)
                stream.write("\n")


def screen_geometry_label(size: tuple[int, int], rect: tuple[int, int, int, int] | None) -> str:
    width, height = size
    if rect is None:
        return f"{width}x{height}"
    x, y, width, height = rect
    # Encode the signs explicitly because registry filenames discard punctuation.
    return f"{width}x{height}_{'n' if x < 0 else 'p'}{abs(x)}_{'n' if y < 0 else 'p'}{abs(y)}"


def window_changed(previous: tuple[int, int, int, int] | None,
                   current: tuple[int, int, int, int] | None) -> bool:
    """An unavailable compositor reading cannot prove a geometry change."""
    return current is not None and (previous is None or any(abs(a - b) > 8 for a, b in zip(previous, current)))
