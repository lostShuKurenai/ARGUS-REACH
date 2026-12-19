# P27 live backend comparison

```bash
.venv/bin/python scripts/run_live_gaze_comparison.py --camera-consent
```

The tool uses one C930e frame and one MediaPipe landmark pass per observation for V1 DS-CNN ONNX, V4 ONNX, and head-compensated iris. It also evaluates V1-plus-geometry and V4-plus-geometry with the lightweight personalized classifiers already used by ARGUS. Pure neural and geometric candidates use their own two angular features. Fusion candidates also use iris and head pose. Per-backend model hashes are included in the output.

The comparison uses three shuffled FIT visits and two fresh validation visits per target. It freezes both the backend and classifier ranking before presenting validation targets. Missing observations count as rejections in both scoring stages. Nonselected candidates are evaluated descriptively on the same held-out data. Their scores cannot promote a candidate or override the selected candidate's gate. A running Assist session should be closed first to release the camera.

The JSON includes joint accuracy, marginal horizontal and vertical accuracy before joint rejection, accepted coverage, wrong accepted counts, rejection rate, and a four-target confusion matrix in top-left, top-right, bottom-left, bottom-right order. Per-target summaries report EAR, canthal span, quality rejection counts, yaw/pitch, iris and head-pose distributions, median absolute within-visit jitter and the range of visit medians. Transition timing measures from dot onset to two consecutive correct stabilized updates and includes the participant's reaction time. Visits without that event are counted separately. Six settled observation slots per visit keep the denominator comparable.

Output goes to stdout by default. Optional `--output` writes a new private aggregate JSON file. The tool retains no images or raw landmark recordings and changes no Assist profile, model or Care state. Press **P** to rest and restart the current visit. **Esc** exits. The diagnostic is independent of Assist's production timing and does not qualify as Care acceptance.

**Results in this session.** V1, V4 and geometric engines initialized with their requested backends. Synthetic fixtures passed independent selection, missing-sample rejection and incorrect-acceptance accounting. The camera probe reported that the C930e was unavailable, so there is no new live backend ranking or latency measurement. Keep explicit Assist backend selection and recalibrate that backend. The comparison does not install its fitted classifier into Assist.
