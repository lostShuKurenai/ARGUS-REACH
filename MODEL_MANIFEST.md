# ARGUS REACH — Active Runtime Model Manifest

This manifest documents the exact active AI models, weights, metadata, and SHA-256 checksums used by the ARGUS REACH runtime (`argus-reach-v1.0-prototype`). No models were retrained, quantized, or modified during release packaging.

## Active Runtime Models

| Model Name & Version | Relative Path | Size (Bytes) | SHA-256 Checksum | Purpose | Runtime Dependencies | Source & License |
|---|---|---:|---|---|---|---|
| **GazeNet V4 DS-CNN ONNX** (`argus_gazenet_v4`, 97,146 params) | `models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx` | `420,446` (`~411 KB`) | `78fe9393e6b095b815a7cfe7a72a32a1971d8c36d4238535365b66f651b7ad8f` | Neural binocular gaze estimation (`yaw_rad`, `pitch_rad`) from `(1,3,64,96)` eye crops + 8D face geometry, combined into 7D hybrid screen calibration | `onnxruntime`, `numpy`, `opencv-python` | Project-trained checkpoint (`MPIIFaceGaze`-derived; academic/non-commercial dataset terms) |
| **MediaPipe FaceLandmarker** (`float16`, 478 landmarks + iris) | `models/eye/face_landmarker.task` | `3,758,596` (`~3.6 MB`) | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` | Real-time face mesh, eye contour EAR, head pose, and iris center extraction | `mediapipe` | Google MediaPipe (`Apache-2.0`) |
| **MediaPipe HandLandmarker** (`float16`, 21 landmarks/hand, max 2 hands) | `models/hand/hand_landmarker.task` | `7,819,105` (`~7.5 MB`) | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` | 21-point hand skeleton detection & multi-hand ambiguity rejection for `DRIVE` | `mediapipe` | Google MediaPipe (`Apache-2.0`) |
| **Hand V2 NumPy MLP** (`v3_104d_std_mlp128_64`) | `models/hand/hand_mlp_v2_selected.npz` | `91,372` (`~90 KB`) | `97b78787c37de9e5ca9ddbef08e5979af16117a049921b4320eeea028527ccec` | 104D isotropic flex + geometry gesture classifier (`open_palm`, `closed_fist`, `point_up`, `point_left`, `point_right`, `point_down`, `other_hand`) | `numpy` (no PyTorch runtime dependency) | Project-trained NumPy weights |
| **Hand V2 Contract Metadata** | `models/hand/hand_mlp_v2_selected.json` | `491` (`491 B`) | `c70f3721a3efbff37bf9c9c31fc123e551a712a5c419b76d5a8940b1f436d767` | Class ordering, `v3_isotropic_flex_geom_104d` schema, `min_confidence=0.75`, `min_margin=0.15` | `json` (stdlib) | Project configuration |

## Supporting Model Registry & Calibration Contracts (Tracked Text)
- `configs/gaze_model_registry.json` — Active model registry, ImageNet normalization (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`), eye ordering, and validation metadata.
- `configs/desktop_ui_settings.example.json` — Sanitized factory UI/filter/dwell defaults.

## Excluded Private & Non-Redistributable Artifacts
- `models/gaze/registry/` and `models/gaze/backups/` — Personal participant calibration profiles (excluded from GitHub; preserved locally in `_safe_backups/`).
- `reports/demo_sessions/`, `*.db`, `*.sqlite` — Local SQLite request databases (excluded from GitHub).
- Experimental/training-only checkpoints (`models/gaze_net/ds_cnn_full/argus_gazenet_best.pt`, `models/gaze_net_exp/`, `models/mobilegaze/`, `models/hand_v3/`) — Excluded from runtime release; only the active ONNX/Task/NPZ runtime artifacts above are packaged.
