# C_5 — Stage and speed-bin comparisons

Extend C_5 with stage-wise comparisons and a retrospective three-bin speed analysis across P1–P12.

The stage-wise view uses the existing verified pure-stage scores. Compare each stage specialist with its full pooled architecture and its stage training mean on identical held-out targets. Show available participant counts and keep the balanced common-stage summary available.

For speed, compute total 3D wrist speed with the existing 41-sample cubic Savitzky–Golay derivative separately inside each recording series. Define Slow, Middle and Fast by the one-third and two-thirds quantiles of that participant's eligible pure-stage training-window target speeds in series 1–6. Use the same cutoffs across stages and apply them unchanged to test series 8–9. Bins describe relative speed within a participant. The Slow bin is a low-speed group.

Use the original four models, 256 ms EEG input, 2 ms lead, training-only scalers, stage eligibility, Ridge penalty, seed 42, CNN 15 epochs, batch 64 and GPU training routine. Reproduce full pooled and specialist fits because the original C_5 archive retained aggregate metrics only. Save predictions and model artifacts locally. Record every refitted stage MSE alongside its archived value. A first P1 Ridge fit used the same 5,102 windows and settings but differed from the archived scores, including solver iteration counts. Treat the speed-bin results as fresh seeded fits with numerical provenance. The stage-only report uses the archived results. Verify fresh scores directly from saved predictions and retain numerical comparisons to the original archive.

Partition each fitted decoder's evaluation samples by stage and speed bin. Fit a new Stage/bin training mean using only training windows of that stage and bin. Also retain the original stage training mean and a pooled/bin training mean. Means average training windows, matching C_5's original constant-baseline convention. A supported cell requires a fitted original specialist, at least one relevant training window for its conditional mean, and at least five test trials. Report all coverage, including unsupported cells. Every compared model uses identical target indices within a supported cell.

Average errors over windows within each contributing trial, then average trials equally. Report XYZ MSE and per-axis R² with a held-out trial-weighted mean reference. Average participants equally within each stage/bin. Restrict comparisons across architectures to shared participant support. Report training and test windows/trials and cutoff values. Keep R² in tables and MSE in charts.

Observed speed and event boundaries serve as retrospective evaluation labels. The speed estimate has centered 40 ms support and therefore uses future kinematics. EEG decoders receive EEG history. Measured position/velocity inputs belong to the separate proposed T_5 experiment.
