# ARGUS REACH — Installation Guide

## 1. Prerequisites
- **OS:** Linux (`x86_64` desktop tested on Arch Linux; ARM64 Raspberry Pi deployment uses `requirements_pi.txt`)
- **Python:** 3.11+ (tested on Python 3.14 in `.venv`)
- **Git & Git LFS:** Required to download active binary model weights (`git lfs install && git lfs pull`)
- **Webcam:** V4L2/OpenCV-compatible webcam (e.g. `/dev/video0`, 640×480 MJPG)
- **Browser & Audio (Optional):** Brave browser for Caregiver Dashboard (`CARE`); `espeak` / `espeak-ng` for offline TTS

## 2. Clone & Fetch Model Weights
```bash
git lfs install
git clone https://github.com/lostShuKurenai/ARGUS-REACH.git
cd ARGUS-REACH
git lfs pull
```
Verify model integrity against `MODEL_MANIFEST.md`:
```bash
sha256sum models/gaze_net/ds_cnn_full/argus_gazenet_best.onnx \
          models/eye/face_landmarker.task \
          models/hand/hand_landmarker.task \
          models/hand/hand_mlp_v2_selected.npz \
          models/hand/hand_mlp_v2_selected.json
```

## 3. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install onnxruntime pillow
```
> **Note:** `requirements.txt` uses CPU PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`) and `opencv-contrib-python` bundled with `mediapipe`. Avoid installing duplicate `opencv-python` wheels or CUDA packages. For Raspberry Pi ARM64 deployment, use `requirements_pi.txt`.

## 4. Configuration Setup
Copy the sanitized default configuration if `configs/desktop_ui_settings.json` does not exist:
```bash
cp -n configs/desktop_ui_settings.example.json configs/desktop_ui_settings.json
```

## 5. Launch ARGUS REACH
```bash
bash scripts/launch_final_integration_test.sh
```
- **Eye Gaze (`ASK`):** Starts in live mode (`Direct Four Cards` when calibrated, `Guided Four Cards` / `Horizontal Two Cards` fallback otherwise). Press `[C]` (16-pt), `[4]` (4-card), or `[H]` (horizontal) to calibrate.
- **Hand Simulation (`DRIVE`):** Switch to `DRIVE` tab; physical wheelchair motors remain unconditionally locked to `STOP`.
- **Caregiver Dashboard (`CARE`):** Automatically starts the local/LAN Caregiver server and opens Brave after `/api/health` verification.
