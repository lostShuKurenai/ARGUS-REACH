# ARGUS REACH — Optional Secondary IP Camera (`ARGUS CareVision`)

- **Module:** `src/camera/carevision.py` (`CareVisionClient`)
- **Default State:** **Disabled by default** (`active_indicator = "DISABLED"`).
- **Supported Protocols:** Explicit opt-in `rtsp://`, `http://`, or `https://` streams (never undocumented endpoints or cloud-only proprietary feeds).

## Security & Performance Guarantees
- **Credential Masking:** `mask_stream_url()` replaces passwords with `****` (`rtsp://user:****@host/...`) in all UI labels, logs, and diagnostics. Never commit camera credentials to Git.
- **Independent Worker Thread:** Captures latest frame in a daemon thread with bounded open/read timeouts (`2000 ms` / `1500 ms`), preventing IP camera latency from blocking Eye Gaze or Hand V2 inference.
- **Strict Scope Boundaries:** CareVision is **never** used as the primary gaze camera, **never** automatically records or uploads video, and is **never** the sole collision-prevention mechanism.
