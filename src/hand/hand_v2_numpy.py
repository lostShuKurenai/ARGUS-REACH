"""Hand gesture recognition using MediaPipe HandLandmarker and Hand V2 104D MLP."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
import numpy as np

DEFAULT_HAND_LANDMARKER_PATH = Path("models/hand/hand_landmarker.task")
DEFAULT_HAND_MLP_NPZ_PATH = Path("models/hand/hand_mlp_v2_selected.npz")
DEFAULT_HAND_MLP_META_PATH = Path("models/hand/hand_mlp_v2_selected.json")

NUM_HAND_LANDMARKS = 21
MIN_SCALE_EPS = 1e-6

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

_FINGERTIP_INDICES: Tuple[int, ...] = (4, 8, 12, 16, 20)
_PALM_MCP_INDICES: Tuple[int, ...] = (5, 9, 13, 17)
_MCP_FLEX_CHAINS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 5, 6),
    (0, 9, 10),
    (0, 13, 14),
    (0, 17, 18),
)
_TIP_TO_MCP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2, 4),
    (5, 8),
    (9, 12),
    (13, 16),
    (17, 20),
)
_FINGER_CHAINS: Tuple[Tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
_FINGER_TRIPLETS: Tuple[Tuple[int, int, int], ...] = (
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
)

_COMMAND_INTENT_MAP: Dict[str, str] = {
    "open_palm": "STOP",
    "closed_fist": "EMERGENCY_STOP",
    "point_up": "UP",
    "point_down": "DOWN",
    "point_left": "LEFT",
    "point_right": "RIGHT",
    "other_hand": "NONE",
    "unknown": "NONE",
    "no_hand": "STOP",
}


@dataclass(frozen=True)
class HandGesturePrediction:
    """Single-frame hand gesture prediction with safety and rejection diagnostics."""

    valid: bool
    hand_detected: bool
    raw_label: str
    stable_label: str
    command_intent: str
    emergency_stop: bool
    confidence: float
    margin: float
    handedness: str
    handedness_score: float
    geometric_label: str
    landmark_ms: float
    infer_ms: float
    rejected_reason: Optional[str] = None
    landmarks_norm: Optional[np.ndarray] = None
    all_hands_landmarks: Optional[Tuple[np.ndarray, ...]] = None


def _extract_landmark_array(landmarks: Any) -> np.ndarray:
    """Convert 21 MediaPipe landmarks or array-like points to a (21, 3) float32 array."""
    if isinstance(landmarks, np.ndarray):
        coords = np.asarray(landmarks, dtype=np.float32)
    else:
        pts = list(landmarks)
        if len(pts) != NUM_HAND_LANDMARKS:
            raise ValueError(f"Expected {NUM_HAND_LANDMARKS} landmarks, got {len(pts)}")
        first = pts[0]
        if hasattr(first, "x") and hasattr(first, "y") and hasattr(first, "z"):
            coords = np.array([[float(lm.x), float(lm.y), float(lm.z)] for lm in pts], dtype=np.float32)
        else:
            coords = np.asarray(pts, dtype=np.float32)
    if coords.shape != (NUM_HAND_LANDMARKS, 3) or not np.all(np.isfinite(coords)):
        raise ValueError(f"Invalid hand landmark array shape or non-finite values: {coords.shape}")
    return coords


def _unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= MIN_SCALE_EPS:
        return np.zeros(3, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _joint_cosine(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= MIN_SCALE_EPS or n2 <= MIN_SCALE_EPS:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def compute_104d_flex_geometry_features(
    landmarks: Any,
    *,
    image_width: int = 640,
    image_height: int = 480,
) -> np.ndarray:
    """Compute 104D aspect-corrected geometric features matching v3_isotropic_flex_geom_104d."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")

    raw = _extract_landmark_array(landmarks)
    aspect_y = float(image_height) / float(image_width)
    iso = raw.copy()
    iso[:, 1] *= aspect_y

    shifted = iso - iso[0]
    distances = np.linalg.norm(shifted, axis=1)
    max_dist = float(np.max(distances))
    if not np.isfinite(max_dist) or max_dist <= MIN_SCALE_EPS:
        raise ValueError(f"Degenerate hand landmarks (max_distance={max_dist})")

    norm_coords = (shifted / max_dist).astype(np.float32)
    flat_63 = norm_coords.reshape(63)

    tip_dists = np.array(
        [float(np.linalg.norm(norm_coords[idx])) for idx in _FINGERTIP_INDICES],
        dtype=np.float32,
    )

    cosines = []
    for j0, j1, j2, j3 in _FINGER_CHAINS:
        cosines.append(_joint_cosine(norm_coords[j0], norm_coords[j1], norm_coords[j2]))
        cosines.append(_joint_cosine(norm_coords[j1], norm_coords[j2], norm_coords[j3]))
    joint_cos = np.array(cosines, dtype=np.float32)

    index_dir = _unit_vector(norm_coords[8] - norm_coords[5])
    palm_normal = _unit_vector(np.cross(norm_coords[5], norm_coords[17]))

    geom_84 = np.concatenate([flat_63, tip_dists, joint_cos, index_dir, palm_normal]).astype(np.float32)

    palm_scale = float(np.mean([np.linalg.norm(shifted[idx]) for idx in _PALM_MCP_INDICES]))
    if not np.isfinite(palm_scale) or palm_scale <= MIN_SCALE_EPS:
        palm_scale = max_dist

    mcp_cos = np.array(
        [_joint_cosine(shifted[a], shifted[b], shifted[c]) for a, b, c in _MCP_FLEX_CHAINS],
        dtype=np.float32,
    )
    palm_tip_ratios = np.array(
        [float(np.linalg.norm(shifted[tip])) / palm_scale for tip in _FINGERTIP_INDICES],
        dtype=np.float32,
    )
    tip_mcp_dists = np.array(
        [float(np.linalg.norm(shifted[tip] - shifted[mcp])) / palm_scale for mcp, tip in _TIP_TO_MCP_PAIRS],
        dtype=np.float32,
    )
    adj_spread = np.array(
        [
            float(np.linalg.norm(shifted[ _FINGERTIP_INDICES[i + 1] ] - shifted[ _FINGERTIP_INDICES[i] ]))
            / palm_scale
            for i in range(len(_FINGERTIP_INDICES) - 1)
        ],
        dtype=np.float32,
    )
    thumb_pinky_ratio = np.array(
        [float(np.linalg.norm(shifted[4] - shifted[17])) / palm_scale],
        dtype=np.float32,
    )

    vec = np.concatenate(
        [geom_84, mcp_cos, palm_tip_ratios, tip_mcp_dists, adj_spread, thumb_pinky_ratio]
    ).astype(np.float32)
    if vec.shape != (104,) or not np.all(np.isfinite(vec)):
        raise ValueError("Computed 104D feature vector failed shape/finiteness check")
    return vec


def classify_hand_geometric(
    landmarks: np.ndarray,
    *,
    image_width: int = 640,
    image_height: int = 480,
) -> Tuple[str, float]:
    """Deterministic geometric cross-check for 7-class assistive hand gestures."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return "unknown", 0.0

    scaled = pts.copy()
    scaled[:, 0] *= float(image_width)
    scaled[:, 1] *= float(image_height)
    wrist = scaled[0, :2]

    def _ext(m: int, p: int, t: int) -> bool:
        d_tip = float(np.linalg.norm(scaled[t, :2] - wrist))
        d_pip = float(np.linalg.norm(scaled[p, :2] - wrist))
        d_mcp = float(np.linalg.norm(scaled[m, :2] - wrist))
        return d_tip > max(d_pip * 1.06, d_mcp * 1.25)

    ext = [_ext(m, p, t) for m, p, t in _FINGER_TRIPLETS]
    ext_count = sum(1 for v in ext if v)
    palm_span = float(np.linalg.norm(scaled[9, :2] - wrist))
    thumb_ext = float(np.linalg.norm(scaled[4, :2] - scaled[5, :2])) > 0.65 * max(palm_span, 1e-4)

    idx_vec = scaled[8, :2] - scaled[5, :2]
    norm = float(np.linalg.norm(idx_vec))
    ux, uy = (float(idx_vec[0] / norm), float(idx_vec[1] / norm)) if norm > 1e-4 else (0.0, 0.0)

    if ext_count == 0 and not thumb_ext:
        return "closed_fist", 0.85
    if ext_count >= 4:
        return "open_palm", 0.85
    if ext[0] and not ext[1] and not ext[2] and not ext[3] and norm > 1e-4:
        if abs(ux) >= abs(uy):
            # Unmirrored camera: user's LEFT = +x in raw image, user's RIGHT = -x in raw image.
            lbl = "point_left" if ux > 0 else "point_right"
        else:
            lbl = "point_up" if uy < 0 else "point_down"
        conf = min(0.92, 0.68 + 0.25 * abs(abs(ux) - abs(uy)))
        return lbl, float(conf)
    return "other_hand", 0.72


class HandGestureEngine:
    """MediaPipe HandLandmarker + pure-NumPy Hand V2 MLP with safety & stability gating."""

    def __init__(
        self,
        landmarker_path: Path = DEFAULT_HAND_LANDMARKER_PATH,
        mlp_npz_path: Path = DEFAULT_HAND_MLP_NPZ_PATH,
        mlp_meta_path: Path = DEFAULT_HAND_MLP_META_PATH,
        *,
        min_confidence: Optional[float] = None,
        min_margin: Optional[float] = None,
        stability_window: int = 4,
        stability_required: int = 3,
        min_handedness_confidence: float = 0.65,
        hysteresis_mode: str = "original",
    ) -> None:
        self.landmarker_path = Path(landmarker_path)
        self.mlp_npz_path = Path(mlp_npz_path)
        self.mlp_meta_path = Path(mlp_meta_path)
        self.stability_window = max(1, int(stability_window))
        self.stability_required = max(1, min(int(stability_required), self.stability_window))
        self.min_handedness_confidence = float(min_handedness_confidence)
        if hysteresis_mode not in ("original", "stabilized"):
            raise ValueError(f"Unsupported hysteresis_mode: {hysteresis_mode!r}")
        self.hysteresis_mode = hysteresis_mode
        self._last_stable_directional: Optional[str] = None

        if not self.landmarker_path.is_file():
            raise FileNotFoundError(f"Missing hand landmarker model: {self.landmarker_path}")
        if not self.mlp_npz_path.is_file() or not self.mlp_meta_path.is_file():
            raise FileNotFoundError(
                f"Missing hand MLP weights/metadata: {self.mlp_npz_path}, {self.mlp_meta_path}"
            )

        meta = json.loads(self.mlp_meta_path.read_text(encoding="utf-8"))
        self.class_names: Tuple[str, ...] = tuple(str(c) for c in meta["class_names"])
        self.standardization_enabled: bool = bool(meta.get("standardization_enabled", True))
        thresholds = meta.get("rejection_thresholds", {})
        self.min_confidence = float(min_confidence if min_confidence is not None else thresholds.get("min_confidence", 0.75))
        self.min_margin = float(min_margin if min_margin is not None else thresholds.get("min_margin", 0.15))

        weights = np.load(self.mlp_npz_path)
        self._w0 = weights["w0"].astype(np.float32)
        self._b0 = weights["b0"].astype(np.float32)
        self._w1 = weights["w1"].astype(np.float32)
        self._b1 = weights["b1"].astype(np.float32)
        self._w2 = weights["w2"].astype(np.float32)
        self._b2 = weights["b2"].astype(np.float32)
        self._feat_mean = weights["feat_mean"].astype(np.float32)
        self._feat_std = weights["feat_std"].astype(np.float32)

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.landmarker_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._last_ts_ms: int = 0
        self._history: Deque[str] = deque(maxlen=self.stability_window)

    def reset(self) -> None:
        """Clear temporal stability buffer."""
        self._history.clear()
        self._last_stable_directional = None

    def _next_ts_ms(self, timestamp_ms: Optional[int]) -> int:
        if timestamp_ms is None:
            candidate = int(time.perf_counter() * 1000.0)
        else:
            candidate = int(timestamp_ms)
        if candidate <= self._last_ts_ms:
            candidate = self._last_ts_ms + 1
        self._last_ts_ms = candidate
        return candidate

    def predict_from_landmarks(
        self,
        landmarks_norm: np.ndarray,
        *,
        image_width: int = 640,
        image_height: int = 480,
        handedness: str = "UNKNOWN",
        handedness_score: float = 0.0,
        landmark_ms: float = 0.0,
    ) -> HandGesturePrediction:
        """Run 104D feature extraction, MLP inference, and safety gating on (21, 3) landmarks."""
        pts = _extract_landmark_array(landmarks_norm)
        palm_span = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
        geom_label, _ = classify_hand_geometric(pts, image_width=image_width, image_height=image_height)

        if palm_span < 0.015 or palm_span > 0.70:
            self.reset()
            return HandGesturePrediction(
                valid=False,
                hand_detected=True,
                raw_label="unknown",
                stable_label="unknown",
                command_intent="NONE",
                emergency_stop=False,
                confidence=0.0,
                margin=0.0,
                handedness=handedness,
                handedness_score=handedness_score,
                geometric_label=geom_label,
                landmark_ms=landmark_ms,
                infer_ms=0.0,
                rejected_reason=f"ood_palm_span:{palm_span:.3f}",
                landmarks_norm=pts,
            )

        t0 = time.perf_counter()
        feat = compute_104d_flex_geometry_features(pts, image_width=image_width, image_height=image_height)
        if self.standardization_enabled:
            feat = (feat - self._feat_mean) / np.where(self._feat_std > 1e-6, self._feat_std, 1.0)

        h1 = np.maximum(0.0, feat @ self._w0.T + self._b0)
        h2 = np.maximum(0.0, h1 @ self._w1.T + self._b1)
        logits = h2 @ self._w2.T + self._b2
        logits_shift = logits - np.max(logits)
        exp_l = np.exp(logits_shift)
        probs = exp_l / np.sum(exp_l)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        sorted_idx = np.argsort(probs)[::-1]
        top1_idx = int(sorted_idx[0])
        top1_conf = float(probs[top1_idx])
        top2_conf = float(probs[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
        margin = top1_conf - top2_conf
        raw_label = self.class_names[top1_idx]

        rejected_reason: Optional[str] = None
        if top1_conf >= self.min_confidence and margin >= self.min_margin:
            accepted = raw_label
        elif (
            raw_label == geom_label
            and raw_label != "other_hand"
            and top1_conf >= 0.55
            and margin >= 0.10
        ):
            # Independent geometric cross-check confirms Left/Right hand parity
            accepted = raw_label
        elif top1_conf < self.min_confidence:
            rejected_reason = f"low_conf:{top1_conf:.2f}<{self.min_confidence:.2f}"
            accepted = "unknown"
        else:
            rejected_reason = f"low_margin:{margin:.2f}<{self.min_margin:.2f}"
            accepted = "unknown"

        # Immediate safety response for STOP (open_palm) and E-STOP (closed_fist).
        if accepted in ("open_palm", "closed_fist"):
            self._history.append(accepted)
            self._last_stable_directional = None
            stable_label = accepted
        else:
            self._history.append(accepted)
            req = self.stability_required
            if (
                self.hysteresis_mode == "stabilized"
                and self._last_stable_directional is not None
                and accepted != self._last_stable_directional
                and accepted in ("point_up", "point_down", "point_left", "point_right")
            ):
                req = min(self.stability_window, self.stability_required + 1)
            if accepted != "unknown" and self._history.count(accepted) >= req:
                stable_label = accepted
                if accepted in ("point_up", "point_down", "point_left", "point_right"):
                    self._last_stable_directional = accepted
            else:
                stable_label = "unknown"
                if rejected_reason is None:
                    rejected_reason = "awaiting_stability"

        return HandGesturePrediction(
            valid=True,
            hand_detected=True,
            raw_label=raw_label,
            stable_label=stable_label,
            command_intent=_COMMAND_INTENT_MAP.get(stable_label, "NONE"),
            emergency_stop=(stable_label == "closed_fist"),
            confidence=top1_conf,
            margin=margin,
            handedness=handedness,
            handedness_score=handedness_score,
            geometric_label=geom_label,
            landmark_ms=landmark_ms,
            infer_ms=infer_ms,
            rejected_reason=rejected_reason,
            landmarks_norm=pts,
            all_hands_landmarks=(pts,),
        )

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> HandGesturePrediction:
        """Detect hand landmarks from a BGR frame and classify with safety gating."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._next_ts_ms(timestamp_ms)

        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        landmark_ms = (time.perf_counter() - t0) * 1000.0

        hand_count = len(result.hand_landmarks) if result.hand_landmarks else 0
        if hand_count == 0:
            self.reset()
            return HandGesturePrediction(
                valid=True,
                hand_detected=False,
                raw_label="no_hand",
                stable_label="no_hand",
                command_intent="STOP",
                emergency_stop=False,
                confidence=0.0,
                margin=0.0,
                handedness="UNKNOWN",
                handedness_score=0.0,
                geometric_label="no_hand",
                landmark_ms=landmark_ms,
                infer_ms=0.0,
                rejected_reason="no_hand",
            )

        if hand_count > 1:
            self.reset()
            return HandGesturePrediction(
                valid=False,
                hand_detected=True,
                raw_label="unknown",
                stable_label="unknown",
                command_intent="STOP",
                emergency_stop=False,
                confidence=0.0,
                margin=0.0,
                handedness="UNKNOWN",
                handedness_score=0.0,
                geometric_label="unknown",
                landmark_ms=landmark_ms,
                infer_ms=0.0,
                rejected_reason="multi_hand_ambiguity",
                landmarks_norm=None,
                all_hands_landmarks=None,
            )

        handedness = "UNKNOWN"
        handed_score = 0.0
        if result.handedness and result.handedness[0]:
            cat = result.handedness[0][0]
            h_name = str(getattr(cat, "category_name", "") or "")
            h_score = float(getattr(cat, "score", 0.0) or 0.0)
            handed_score = h_score
            if h_name in ("Left", "Right") and h_score >= self.min_handedness_confidence:
                handedness = h_name

        pts = _extract_landmark_array(result.hand_landmarks[0])
        return self.predict_from_landmarks(
            pts,
            image_width=w,
            image_height=h,
            handedness=handedness,
            handedness_score=handed_score,
            landmark_ms=landmark_ms,
        )

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandGestureEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
