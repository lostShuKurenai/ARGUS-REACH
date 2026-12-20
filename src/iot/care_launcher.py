"""P4 Automatic Caregiver IoT Demo Server & Brave Browser Launcher."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, Optional, Tuple


def detect_brave_executable() -> Optional[str]:
    """Locate installed Brave browser executable without launching duplicates."""
    for name in ("brave", "brave-browser", "brave-browser-stable"):
        found = shutil.which(name)
        if found:
            return found
    return None


def verify_server_health(
    host: str,
    port: int,
    *,
    auth_token: Optional[str] = None,
    timeout_s: float = 2.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify Care server HTTP health endpoint responds cleanly."""
    deadline = time.monotonic() + max(0.2, float(timeout_s))
    last_err = "health_timeout"
    while time.monotonic() < deadline:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=0.6)
            headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
            conn.request("GET", "/api/health", headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                data = json.loads(raw) if raw else {}
                if bool(data.get("ok")):
                    return True, data
            last_err = f"http_{resp.status}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        time.sleep(0.05)
    return False, {"ok": False, "error": last_err}


def wait_for_server_ready(host: str, port: int, *, timeout_s: float = 4.0) -> bool:
    """Poll loopback HTTP server until it responds cleanly."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=0.5)
            conn.request("GET", "/login")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status in (200, 302, 401):
                return True
        except Exception:
            time.sleep(0.05)
    return False


def open_url_in_brave_once(url: str) -> Tuple[bool, str]:
    """Open localhost dashboard URL in Brave once, returning (launched, message)."""
    exe = detect_brave_executable()
    if not exe:
        return False, f"Brave browser not found on PATH. Open manually: {url}"
    try:
        subprocess.Popen(
            [exe, "--new-window", url],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )
        return True, f"Opened Caregiver dashboard in Brave ({Path(exe).name}): {url}"
    except Exception as exc:
        return False, f"Failed to launch Brave ({exc}). Open manually: {url}"
