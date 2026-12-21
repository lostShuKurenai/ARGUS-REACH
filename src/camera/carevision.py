"""Optional, disabled-by-default secondary IP camera client (ARGUS CareVision).

Uses an independent daemon worker thread with latest-frame buffering so
RTSP/HTTP latency never blocks Eye Gaze or Hand V2 inference.
Credentials are masked in all logs and telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import numpy as np

_CRED_RE = re.compile(r"(https?|rtsp)://([^:@/\s]+):([^@/\s]+)@")


def mask_stream_url(url: str) -> str:
    """Mask embedded credentials in RTSP/HTTP URLs before logging or displaying."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    return _CRED_RE.sub(r"\1://\2:****@", raw)


def is_supported_stream_url(url: str) -> bool:
    """Allow only explicit rtsp://, http://, or https:// stream URLs."""
    try:
        parsed = urlparse(str(url or "").strip())
    except Exception:
        return False
    return parsed.scheme.lower() in ("rtsp", "http", "https") and bool(parsed.netloc)


@dataclass(frozen=True)
class CareVisionStatus:
    enabled: bool = False
    connected: bool = False
    active_indicator: str = "DISABLED"  # DISABLED | CONNECTING | STREAMING | UNAVAILABLE
    masked_url: str = ""
    protocol: str = "NONE"
    fps: float = 0.0
    last_error: Optional[str] = None


class CareVisionClient:
    """Isolated, opt-in secondary IP camera reader (never used for primary gaze or sole safety)."""

    def __init__(
        self,
        *,
        capture_factory: Optional[Callable[[str], Any]] = None,
        open_timeout_ms: int = 2000,
        read_timeout_ms: int = 1500,
    ) -> None:
        self._capture_factory = capture_factory
        self._open_timeout_ms = int(open_timeout_ms)
        self._read_timeout_ms = int(read_timeout_ms)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stream_url: str = ""
        self._latest_frame: Optional[np.ndarray] = None
        self._status = CareVisionStatus()

    @property
    def status(self) -> CareVisionStatus:
        with self._lock:
            return self._status

    def latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_frame

    def enable(self, stream_url: str) -> bool:
        """Explicitly opt in to CareVision streaming for an authorized RTSP/HTTP URL."""
        url = str(stream_url or "").strip()
        if not is_supported_stream_url(url):
            with self._lock:
                self._status = CareVisionStatus(
                    enabled=False,
                    connected=False,
                    active_indicator="UNAVAILABLE",
                    masked_url=mask_stream_url(url),
                    protocol="UNSUPPORTED",
                    last_error="Unsupported or empty stream URL (use rtsp:// or http://)",
                )
            return False

        self.disable()
        proto = urlparse(url).scheme.upper()
        masked = mask_stream_url(url)
        with self._lock:
            self._stream_url = url
            self._latest_frame = None
            self._status = CareVisionStatus(
                enabled=True,
                connected=False,
                active_indicator="CONNECTING",
                masked_url=masked,
                protocol=proto,
                fps=0.0,
                last_error=None,
            )
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, args=(url, proto, masked), daemon=True, name="argus-carevision")
        self._thread.start()
        return True

    def disable(self) -> None:
        """Disable CareVision, stop its worker thread, and clear buffered frames."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        with self._lock:
            self._stream_url = ""
            self._latest_frame = None
            self._status = CareVisionStatus(
                enabled=False,
                connected=False,
                active_indicator="DISABLED",
                masked_url="",
                protocol="NONE",
                fps=0.0,
                last_error=None,
            )

    close = disable

    def _open_capture(self, url: str) -> Any:
        if self._capture_factory is not None:
            return self._capture_factory(url)
        import cv2

        cap = cv2.VideoCapture(url)
        for prop, val in (("CAP_PROP_OPEN_TIMEOUT_MSECS", self._open_timeout_ms), ("CAP_PROP_READ_TIMEOUT_MSECS", self._read_timeout_ms)):
            if hasattr(cv2, prop):
                try:
                    cap.set(getattr(cv2, prop), float(val))
                except Exception:
                    pass
        return cap

    def _worker_loop(self, url: str, proto: str, masked: str) -> None:
        cap = None
        try:
            cap = self._open_capture(url)
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._status = CareVisionStatus(
                        enabled=True,
                        connected=False,
                        active_indicator="UNAVAILABLE",
                        masked_url=masked,
                        protocol=proto,
                        last_error=f"Unable to open stream {masked}",
                    )
                return

            frames = 0
            t0 = time.monotonic()
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    with self._lock:
                        self._status = CareVisionStatus(
                            enabled=True,
                            connected=False,
                            active_indicator="UNAVAILABLE",
                            masked_url=masked,
                            protocol=proto,
                            last_error="Stream read failed or disconnected",
                        )
                    self._stop_event.wait(0.15)
                    continue
                frames += 1
                dt = max(1e-3, time.monotonic() - t0)
                with self._lock:
                    self._latest_frame = frame
                    self._status = CareVisionStatus(
                        enabled=True,
                        connected=True,
                        active_indicator="STREAMING",
                        masked_url=masked,
                        protocol=proto,
                        fps=round(frames / dt, 1),
                        last_error=None,
                    )
                self._stop_event.wait(0.03)
        except Exception as exc:
            with self._lock:
                self._status = CareVisionStatus(
                    enabled=True,
                    connected=False,
                    active_indicator="UNAVAILABLE",
                    masked_url=masked,
                    protocol=proto,
                    last_error=f"CareVision error: {type(exc).__name__}",
                )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
