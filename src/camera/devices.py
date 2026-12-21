"""Linux V4L2 discovery without opening a video stream."""

import argparse
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

from src.camera.base import CameraFrame

_NODE = re.compile(r"video(\d+)$")
_QUERYCAP = 0x80685600  # _IOR('V', 0, struct v4l2_capability), Linux x86-64 and ARM64
_CAPABILITY = struct.Struct("=16s32s32s6I")
_VIDEO_CAPTURE = 0x00000001 | 0x00001000
_META_CAPTURE = 0x00800000
_DEVICE_CAPS = 0x80000000
_STABLE_FOLDERS = ("by-id", "by-path")
DEFAULT_PREFERRED_CAMERA_HINTS: Tuple[str, ...] = (
    "Logitech Webcam C930e",
    "C930e",
    "046d:0843",
    "Logitech",
)


@dataclass(frozen=True)
class CameraDevice:
    index: int
    node: str
    name: str
    stable_path: Optional[str]
    bus: str
    status: str
    usb_vendor_id: str = ""
    usb_product_id: str = ""

    @property
    def source(self) -> str:
        return self.stable_path or self.node

    @property
    def identity(self) -> str:
        return self.stable_path or f"{self.bus}|{self.name}|{self.node}"

    @property
    def usb_id(self) -> str:
        if self.usb_vendor_id and self.usb_product_id:
            return f"{self.usb_vendor_id}:{self.usb_product_id}"
        return ""


def _decode(value: bytes) -> str:
    return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def _read_sysfs_usb_ids(video_name: str) -> Tuple[str, str]:
    """Read USB vendor/product IDs from sysfs when available on Linux."""
    if not video_name.startswith("video"):
        return "", ""
    sys_dev = Path("/sys/class/video4linux") / video_name / "device"
    try:
        for parent in (sys_dev, sys_dev.parent, sys_dev.resolve().parent):
            vid_path = parent / "idVendor"
            pid_path = parent / "idProduct"
            if vid_path.is_file() and pid_path.is_file():
                vid = vid_path.read_text(encoding="utf-8").strip().lower()
                pid = pid_path.read_text(encoding="utf-8").strip().lower()
                return vid, pid
    except OSError:
        pass
    return "", ""


def inspect_camera(source: str, *, stable_path: Optional[str] = None) -> CameraDevice:
    """Classify one local V4L2 node using its per-device capabilities."""
    import fcntl

    path = Path(source)
    resolved = path.resolve()
    match = _NODE.fullmatch(resolved.name)
    index = int(match.group(1)) if match is not None else -1
    name, bus = resolved.name, ""
    usb_vid, usb_pid = _read_sysfs_usb_ids(resolved.name)
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as device:
            buffer = bytearray(_CAPABILITY.size)
            fcntl.ioctl(device.fileno(), _QUERYCAP, buffer, True)
        _, card, bus_info, _, capabilities, device_caps, *_ = _CAPABILITY.unpack(buffer)
        name, bus = _decode(card).strip(), _decode(bus_info).strip()
        flags = device_caps if capabilities & _DEVICE_CAPS else capabilities
        status = "CAPTURE" if flags & _VIDEO_CAPTURE else (
            "METADATA_ONLY" if flags & _META_CAPTURE else "NOT_CAPTURE"
        )
    except OSError as error:
        status = {
            errno.ENOENT: "MISSING", errno.ENODEV: "MISSING",
            errno.EACCES: "PERMISSION_DENIED", errno.EPERM: "PERMISSION_DENIED",
            errno.EBUSY: "BUSY", errno.ENOTTY: "NOT_CAPTURE",
        }.get(error.errno, f"V4L2_ERROR_{error.errno}")
    return CameraDevice(index, str(resolved), name, stable_path, bus, status, usb_vid, usb_pid)


def enumerate_cameras(dev_root: Path = Path("/dev")) -> list[CameraDevice]:
    """Return capture and non-capture nodes, keeping aliases on the same device."""
    if not sys.platform.startswith("linux"):
        return []
    aliases = {}
    for folder in _STABLE_FOLDERS:
        for link in sorted((dev_root / "v4l" / folder).glob("*")):
            if link.is_symlink() and link.exists():
                aliases.setdefault(link.resolve(), str(link))
    paths = [path for path in dev_root.glob("video*") if _NODE.fullmatch(path.name)]
    paths.sort(key=lambda path: int(path.name[5:]))
    return [inspect_camera(str(path), stable_path=aliases.get(path.resolve())) for path in paths]


def camera_status_message(device: CameraDevice, selection: str) -> str:
    """Translate V4L2 diagnostics into an operator-actionable message."""
    guidance = {
        "MISSING": "Reconnect the webcam or select a listed capture device.",
        "METADATA_ONLY": "Select this webcam’s video capture node, usually video-index0.",
        "NOT_CAPTURE": "Select a node with V4L2 Video Capture capability.",
        "PERMISSION_DENIED": "Check your session's device ACL or video group access and reconnect.",
        "BUSY": "Close other camera applications and retry.",
    }
    return f"{selection}: {device.status}. {guidance.get(device.status, 'Inspect the V4L2 device and driver.')}"


def _device_matches_hint(device: CameraDevice, hint: str) -> bool:
    needle = hint.strip().lower()
    if not needle:
        return False
    hay = f"{device.name} {device.stable_path or ''} {device.bus} {device.usb_id}".lower()
    return needle in hay


def choose_camera(
    index: Optional[int],
    device_path: Optional[str],
    *,
    preferred_name_hint: Optional[str] = None,
    prefer_external: bool = True,
    preferred_hints: Sequence[str] = DEFAULT_PREFERRED_CAMERA_HINTS,
) -> CameraDevice:
    """Resolve one camera. An explicit failing selection never falls back to another.

    When neither index, device_path, nor preferred_name_hint is specified, automatically
    prefers Logitech Webcam C930e (via /dev/v4l/by-id/ when available) and falls back
    to the first accessible V4L2 CAPTURE device (e.g., internal webcam).
    """
    if device_path is not None:
        path = Path(device_path)
        if not (path.is_absolute() and (not path.exists() or path.resolve().parent == Path("/dev")) and (
            _NODE.fullmatch(path.name) or path.parent in tuple(Path("/dev/v4l") / d for d in _STABLE_FOLDERS)
        )):
            raise ValueError("Use a local /dev/videoN or /dev/v4l/by-id or by-path entry")
    devices = enumerate_cameras()
    if index is None and device_path is None:
        if preferred_name_hint:
            for device in devices:
                if device.status == "CAPTURE" and _device_matches_hint(device, preferred_name_hint):
                    return device
            raise OSError(
                f"Explicitly preferred external camera matching {preferred_name_hint!r} is unavailable; "
                "refusing silent fallback to another camera."
            )
        capture_devices = [device for device in devices if device.status == "CAPTURE"]
        if prefer_external and capture_devices:
            for hint in preferred_hints:
                for device in capture_devices:
                    if _device_matches_hint(device, hint):
                        return device
        if capture_devices:
            return capture_devices[0]
        detail = ", ".join(f"{device.node}={device.status}" for device in devices)
        raise OSError("No accessible V4L2 capture camera" + (f" ({detail})" if detail else " (/dev/video* absent)"))
    selected = device_path if device_path is not None else f"/dev/video{index}"
    path = Path(selected)
    camera = next((candidate for candidate in devices if candidate.node == str(path.resolve())), None)
    if camera is None:
        camera = inspect_camera(selected, stable_path=device_path if path.is_symlink() else None)
    if camera.status != "CAPTURE":
        raise OSError(camera_status_message(camera, selected))
    return camera


def _camera_index(value: str) -> int:
    try:
        index = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a nonnegative camera index") from exc
    if index < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative camera index")
    return index


def add_camera_arguments(parser: argparse.ArgumentParser) -> None:
    """Install the same mutually exclusive camera options on each live command."""
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--camera-index", type=_camera_index, help="Exact /dev/videoN capture number")
    selector.add_argument("--camera-device", help="Exact stable /dev/v4l/by-id or by-path entry")


def camera_label(camera: Any) -> str:
    """Describe the selected capture and negotiated stream for operator displays."""
    if camera is None:
        return "Camera unavailable or disabled"
    device = getattr(camera, "device", None)
    if device is None:
        return "CAMERA OFFLINE" if getattr(camera, "last_error", None) else "Injected camera source"
    width = camera.actual_width or camera.requested_width
    height = camera.actual_height or camera.requested_height
    cfg_fps = float(getattr(camera, "reported_fps", 0.0) or getattr(camera, "requested_fps", 0.0) or 0.0)
    meas_fps = float(getattr(camera, "measured_fps", 0.0) or 0.0)
    status = "CAPTURING" if camera.connected else "OFFLINE"
    return f"{status} | {device.name} {width}x{height} cfg {cfg_fps:.1f} / meas {meas_fps:.1f} FPS | {device.source}"


def camera_diagnostics(camera: Any, *, inference_fps: float = 0.0) -> Dict[str, Any]:
    """Return structured diagnostics for active camera name, resolution, capture FPS, and inference FPS."""
    if camera is None:
        return {
            "active_name": "Disabled",
            "source": "none",
            "resolution": "0x0",
            "fourcc": "NONE",
            "capture_fps": 0.0,
            "configured_fps": 0.0,
            "inference_fps": round(float(inference_fps), 1),
            "connected": False,
        }
    device = getattr(camera, "device", None)
    width = int(getattr(camera, "actual_width", 0) or getattr(camera, "requested_width", 0) or 0)
    height = int(getattr(camera, "actual_height", 0) or getattr(camera, "requested_height", 0) or 0)
    cfg_fps = float(getattr(camera, "reported_fps", 0.0) or getattr(camera, "requested_fps", 0.0) or 0.0)
    meas_fps = float(getattr(camera, "measured_fps", 0.0) or 0.0)
    return {
        "active_name": device.name if device is not None else "Injected camera source",
        "source": device.source if device is not None else "injected",
        "resolution": f"{width}x{height}",
        "fourcc": str(getattr(camera, "reported_fourcc", "UNKNOWN")),
        "capture_fps": round(meas_fps, 1),
        "configured_fps": round(cfg_fps, 1),
        "inference_fps": round(float(inference_fps), 1),
        "connected": bool(getattr(camera, "connected", False)),
    }


def capture_is_recent(capture_s: Optional[float], now_s: float) -> bool:
    """Use the same freshness window for the gaze cursor and capture indicator."""
    return capture_s is not None and 0.0 <= now_s - capture_s <= 0.20


def camera_capture_indicator(
    frame: Optional[CameraFrame], *, enabled: bool, opened: bool, now_s: float,
    last_invalid_s: Optional[float] = None,
) -> str:
    """Describe capture independently of whether gaze inference found a face."""
    if not enabled:
        return "CAMERA DISABLED"
    if not opened or (frame is not None and not frame.is_valid):
        return "CAMERA OFFLINE"
    if last_invalid_s is not None and (frame is None or frame.timestamp_s <= last_invalid_s):
        return "CAMERA OFFLINE"
    if frame is not None and capture_is_recent(frame.timestamp_s, now_s):
        return "CAMERA ACTIVE"
    return "CAMERA WAITING"
