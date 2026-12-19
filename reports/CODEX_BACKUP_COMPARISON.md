# Backup and implementation comparison

| Snapshot | Source comparison |
|---|---|
| P14 and P14.1 | P14.1 unified loop has 1,126 lines. It runs face/gaze in the loop, samples eight FIT and six VAL observations per target and uses Ridge-family screen mapping, continuous/large-target approvals and optional four-quadrant snapping. Its UI uses earlier Focus4/Horizontal2 layouts. |
| P15 interrupted | 1,144-line unified loop. The sample counts and synchronous gaze path remain. Patient/Care behaviors and the UI evolved. |
| Pre-Antigravity and P20 | Both copies have byte-identical 1,193-line `scripts/run_argus.py`. Their patient UI files differ. Both retain synchronous inference and the eight/six schedule. |
| Git baseline `59310bd` | 1,508-line unified loop already compares screen calibrators and has per-layout approval gates. Stronger evidence that calibration complexity predates P26.1. No async worker in this runtime. |
| P25/P26 recovery and pre-audit snapshots | Already contain a latest-frame inference worker, participant profiles, Reach pages, a discrete classifier and confirmation release handling. The current P26.1 source adds two shuffled FIT passes and separate diagnostics but counts the visits as eight unique targets and retains frame-split fallback and partial validation reuse. |
| Current recovery | Retains Reach pages, Care, profiles, explicit backend selection and asynchronous inference. Uses actual capture age and episode IDs. Quick mode uses a simple linear auxiliary fit. Full mode compares within FIT, then checks the winning model on untouched VAL. |

The `src/eye/features.py` SHA-256 is identical across P14.1, P15, pre-Antigravity/P20, the P25/P26 snapshots and current source (`da946d59…`). The smoother, mapping, approval policy, dwell clock and confirmation changed around the same underlying geometry extractor. Async introduced the possibility of multiple UI updates per inference result and a destructive slot read during worker startup or a stale observation. This explains a reproducible timing defect. The earlier subjective experience cannot be ranked without comparable fixation traces.

All eight listed archives were inspected. Source, launchers, notebooks and configs were extracted selectively under `/tmp/codex-argus-history-nb6j_9mu` after member review and free-space checks. The P25/P26 copies in `/tmp` were compared against `NRL_Backups`. The older project copy and its zip contain the early training notebooks and hand/face assets. `ARGUS_PI4_READY` contains an older deployment. No archived tree was applied to the current project.

A concurrent P26.2 edit and its pre-edit archive appeared during the audit. The merged tree retains its visual-only diagnostic mode and four-target candidate in the full wizard. Model ranking was moved to FIT to preserve independent approval. Its reported live history remains separate from the tests run here.
