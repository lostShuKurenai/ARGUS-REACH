# P27 interaction recovery

- **Calibration.** Full remains 16 points by default. Quick uses settled independent visits, and **T** refits weak regions followed by fresh validation. The summary shows per-target correct and accepted rates when available, separates range and horizontal/resume failures, and distinguishes **FOUR-TARGET READY**, **HORIZONTAL MODE READY**, and **CALIBRATION REQUIRED**. Press **P** during calibration to rest.
- **Mode choice.** **Enter** explicitly applies the approved recommendation. **L** switches between approved Reach modes only. Horizontal approval now also requires an independent Resume hit, including when loading an older profile. All nine requests and the Controls item remain available in horizontal mode, with Next and Home navigation.
- **Dwell.** The production vote still uses recent target identities. A new observation must itself be accepted and agree with the vote to drive dwell. Existing confidence margins, boundary gap, natural-blink pause and capture-time freshness were kept. Tracking loss cancels pending confirmation. The **D** presets remain 1.0, 1.5 and 2.5 seconds.
- **Confirmation.** Four-target mode places Confirm and Cancel on the opposite validated row. Food therefore confirms on the lower-left tile. Horizontal mode presents Confirm on the right after the request was selected on the left. To cancel horizontally, move right briefly to clear the original fixation, then dwell left. Holding the original fixation cannot send a request. Next and Home remain navigation.
- **Preservation.** Hand V2, Motion V4, model artifacts and launch commands were preserved. The verified archive and SHA-256 manifests are in `../NRL_Backups/P27_PRE_RECOVERY.7RhZX1Bh/`. It includes the code, Git state, models and calibration registry. The virtual environment, caches, data directory and live Care session databases were excluded. Physical output stayed STOP.

The automated production-loop tests inject landmarks, exercise Assist's wizard and dwell state, and use the actual Care handlers in memory. See the live guide for separate webcam and phone acceptance.

The standard V4 Assist command also completed a headless no-camera smoke run with physical output STOP.

Final regression executed 257 tests. 240 passed, and the same 17 socket-dependent cases stalled at sandbox socket creation (EPERM) as the merged P26.2 baseline. Compile, shell syntax and Git whitespace checks passed.
