#!/usr/bin/env python3
"""Guide a consenting operator through backend comparison and Assist acceptance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = {"v1": "gazenet_ds_cnn_onnx", "v4": "gazenet_v4_onnx", "geometry": "geometric"}


def yes(prompt: str) -> bool:
    return input(prompt + " [y/N] ").strip().casefold() in {"y", "yes"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--camera-device")
    camera.add_argument("--camera-index", type=int)
    parser.add_argument("--patient-profile", default="p001")
    parser.add_argument("--gaze-backend", choices=tuple(BACKENDS.values()))
    parser.add_argument("--sync-gaze", action="store_true", help="Test the synchronous Assist scheduler")
    parser.add_argument("--skip-comparison", action="store_true", help="Use an independently validated backend from a prior session")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("Run validation in an interactive terminal on the desktop.")
    if not yes("Has the participant consented to local camera processing?"):
        return 2
    camera_args = []
    if args.camera_device:
        camera_args = ["--camera-device", args.camera_device]
    elif args.camera_index is not None:
        camera_args = ["--camera-index", str(args.camera_index)]
    output = Path(tempfile.mkdtemp(prefix="argus-live-validation-"))
    comparison = output / "comparison.json"
    trace = output / "gaze-transitions.json"
    backend = args.gaze_backend
    if not args.skip_comparison:
        print("Phase 1. Shared-frame backend comparison. Rest between passes. Esc exits.", flush=True)
        proc = subprocess.run(
            [sys.executable, "scripts/run_live_gaze_comparison.py", "--camera-consent",
             "--output", str(comparison), *camera_args],
            cwd=ROOT, check=False,
        )
        if proc.returncode:
            return proc.returncode
        result = json.loads(comparison.read_text())
        candidate = result["selected_on_fit"]
        if result["selected_passed_validation"]:
            recommended = BACKENDS.get(candidate.split("_")[0])
            print(f"Selected candidate passed held-out validation: {candidate}. Assist will calibrate its own classifier.")
            if backend is None and recommended and yes(f"Use {recommended} for Assist?"):
                backend = recommended
        else:
            print(f"Selected candidate {candidate} failed four-target validation. Use H if quick Assist calibration rejects.")
    if not yes("Continue to Assist and start a fresh Care session?"):
        return 2
    print(
        "\nPhase 2. Open the printed Care URL on a phone on the same Wi-Fi. Keep the page in front.\n"
        "Press 4 then Enter on FOUR-TARGET READY. If rejected use T, or H then Enter at HORIZONTAL MODE READY.\n"
        "Confirm Food on the lower left in four-target mode or on the right in horizontal mode. Acknowledge the card.\n"
        "Attempt Food, Water, Washroom, Medicine, Pain, Help, Yes, No, Family, then Food again. Acknowledge each card.\n"
        "Also Cancel one selection, navigate Next/Home, Pause/Resume, and look away briefly then reacquire.\n"
        "Keep the approved session running for about five minutes. Press J at an interruption to show recent transitions.\n"
        "Record target, highlight, confirmation, phone card, acknowledgement, and seconds or rejection for each attempt.\n"
        "Use Q after the session to return here. Use only deliberate gaze for gaze acceptance.\n",
        flush=True,
    )
    assist = ["bash", "scripts/launch_argus.sh", "assist", "--camera-consent", "--patient-profile",
              args.patient_profile, "--gaze-trace", str(trace), *camera_args]
    if backend:
        assist += ["--gaze-backend", backend]
    if args.sync_gaze:
        assist.append("--sync-gaze")
    rc = subprocess.run(assist, cwd=ROOT, check=False).returncode
    if rc:
        print(f"Assist exited with code {rc}. Validation incomplete. Session files: {output}")
        return rc
    print("Enter one line per attempt: intended / highlighted / confirmed / phone / ack / seconds or rejection.")
    attempts = [input(f"Attempt {i + 1} (blank if unrecorded): ").strip() for i in range(10)]
    summary = {
        "source": "operator self-report",
        "profile": args.patient_profile,
        "attempts": attempts,
        "five_minute_stability": yes("Did gaze remain usable through five minutes, including tracking reacquisition?"),
        "zero_unintended_confirmations": yes("Were there zero unintended confirmed requests?"),
        "navigation_pause_resume_cancel": yes("Did Next/Home, Pause/Resume, and Cancel work as intended?"),
        "reported_mode": input("Mode used (four-target, horizontal, mouse, or none): ").strip(),
    }
    (output / "operator-results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Operator entries and runtime trace: {output}")
    print("Review the attempt record and Care outcomes before assigning a live validation status.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(130)
