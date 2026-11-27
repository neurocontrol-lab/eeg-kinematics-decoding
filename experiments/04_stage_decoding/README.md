# Stage decoding

**Interactive results:** [Stage-specific decoding](https://htmlpreview.github.io/?https://github.com/neurocontrol-lab/eeg-kinematics-decoding/blob/main/outputs/reports/stage-decoding/index.html) · [Decoder error dynamics](https://htmlpreview.github.io/?https://github.com/neurocontrol-lab/eeg-kinematics-decoding/blob/main/outputs/reports/decoder-error-dynamics/index.html)

Describe existing decoder errors by movement stage and timing, then assess the need for stage-specific training.

Saved-model diagnostics, trial averages and the first R6 dynamics analysis have reports below. The shared registry maintains execution status and priority.

Run commands from the repository root, with dependencies installed and data paths configured:

```bash
python experiments/04_stage_decoding/saved_model_analysis/analyze_saved_decoders.py
python experiments/04_stage_decoding/saved_model_analysis/average_saved_trials.py outputs/saved-decoder-analysis-p1-20261013T172654Z
python experiments/04_stage_decoding/saved_model_analysis/verify_saved_decoder_analysis.py outputs/saved-decoder-analysis-p1-20261013T172654Z
python experiments/04_stage_decoding/saved_model_analysis/verify_trial_averages.py outputs/saved-decoder-analysis-p1-20261013T172654Z
```

For fresh executions, choose a new output directory. Verification tools accept `--report-dir` to keep existing published verification records unchanged.

Methods: [documentation index](../../documentation/README.md). Data paths: [reproducibility guide](../../documentation/reproducibility/PROJECT_LAYOUT.md).

Saved results:
- [saved-decoder-analysis-p1-20261013T172654Z](../../outputs/saved-decoder-analysis-p1-20261013T172654Z/RESULTS.md)

## R6: movement dynamics and error

[Protocol](../../documentation/methods/ERROR_DYNAMICS.md) · [Commands and results](error_dynamics/README.md)

## C_5 stage and speed-bin comparisons

[Stage/pooled architecture results](../../outputs/c5-stage-specific-models-20261114/RESULTS.md) ·
[Stage and speed-bin results](../../outputs/c5-stage-speed-bins-20261126/RESULTS.md) ·
[Speed-bin protocol](../../outputs/c5-stage-speed-bins-20261126/PROTOCOL.md)

The interactive report provides a stage selector for the archived comparisons and three training-defined speed bins for fresh fits across P1–P12. Compare specialists, pooled decoders and a separate training mean in each stage/bin. Coverage and participant counts accompany the scores.

Run from the repository root with the existing TensorFlow GPU environment for fitting:

```bash
python experiments/04_stage_decoding/motion_comparison/run_motion_comparison.py outputs/c5-stage-speed-new-run
python experiments/04_stage_decoding/motion_comparison/summarize.py outputs/c5-stage-speed-new-run
python experiments/04_stage_decoding/motion_comparison/verify.py outputs/c5-stage-speed-new-run
```

Saved predictions and CNN weights support checkpoint resume and further analysis. The web-report generator reads the verified run under outputs/c5-stage-speed-bins-20261126.
