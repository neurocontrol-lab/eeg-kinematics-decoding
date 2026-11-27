# R_6 — Aligned population movement, dynamics and decoder error

[Interactive report](../reports/decoder-error-dynamics/index.html) ·
[Protocol](../../documentation/methods/R6_ALIGNED_TRACES.md) ·
[Verification](verification.json)

P1–P12, 804 eligible trials and 36,811 original saved prediction targets from
series 8–9. Ridge, three CNN + ELU seeds, and single-seed EEGNet/CNN–BiLSTM use matched verified 2 ms references.
No decoder was trained, reselected or regenerated.

## Views

- Individual trial blocks show real seconds from LED-on and audited current/
  previous weight, surface, and repeat/switch history.
- Condition averages select a weight and trial-history subset within a series.
- Series, participant and cohort averages use 12 relative-time bins per stage.
  Actual saved target samples are averaged within each trial/bin, then trials,
  series and participants receive equal weight at the corresponding levels.
  Empty bins remain missing; they are not interpolated.
- Aligned panels show observed/predicted XYZ, signed or absolute axis errors,
  Euclidean error, XYZ velocity/acceleration/jerk and their norms, and 3D curvature.
- Nested heatmaps use three observed-magnitude bins by three Euclidean-error
  bins. Every block contains nine correlations for observed XYZ against error
  XYZ. Colour-only cells show mean within-trial Spearman coefficients; values
  and support are available on hover and in the table. Bin thresholds are
  participant-specific descriptive tertiles over both saved series, fixed
  before filtering conditions or stages. Conditioning on magnitude restricts
  the range; block differences are descriptive. Unsupported cells are hatched.

## Interpretation

The heatmaps are descriptive association summaries, not neural-distance
matrices or independent tests of physiological mechanisms. No p-values treat
overlapping windows as independent repetitions. A positive coefficient means
larger movement-quantity values accompany larger values of the chosen error
quantity. Signed error can reflect directional bias, whereas absolute and
Euclidean errors describe error magnitude. Their interpretations differ.

The three CNN seeds are processed separately before averaging derived errors
and coefficients. The displayed predicted trajectory is a seed mean; the mean
error magnitude is not the distance between displayed mean trajectories.

Series 8–9 vary weight at fixed sandpaper. There is no surface-switch comparison
in this data subset. First trials have no preceding-trial condition.

## Curvature

Curvature is the inverse local turning radius, computed from three-dimensional
velocity and acceleration. See the [space-curve formula](https://web.ma.utexas.edu/users/m408m/LM13-4-3.html).
It is undefined for display when observed speed is <= 0.02 reduced units/s.
These normalized coordinates do not provide a physical radius in metres;
unequal upstream scaling of axes can alter the curve geometry.

## Reproduction

Run from the repository root in the existing NumPy/SciPy environment:

```bash
python experiments/04_stage_decoding/error_dynamics/build_aligned_report.py outputs/<new-run>
python experiments/04_stage_decoding/error_dynamics/verify_aligned_report.py outputs/<new-run>
```

The interactive report generator includes this verified snapshot. Model arrays
and source files are checked without modifying historical predictions.

[Added decoder verification](additional_decoder_verification.json) checks all
24 EEGNet/CNN–BiLSTM arrays against the original target indices and truth.
The report now has dedicated timeline, heatmap and error-model tabs, defaulting
to equal-participant cohort views for the first two.

All five observed quantities remain visible in the timeline tab. Each panel
shows one quantity component and one error component, defaulting to the pair
with the strongest absolute within-trial correlation for the current filters. Dropdowns support cross-axis and magnitude choices;
position also supports choosing the observed or predicted signal. Each panel
shows its within-trial Spearman correlation and support. Cohort coefficients
average trial correlations across series and participants, rather than
correlating the displayed average curves.

Automatic pairing considers XYZ/magnitude versus XYZ/Euclidean error (four
pairs for scalar curvature), retaining both strong positive and negative
relationships. The viewed-data selection is exploratory; support counts and
manual overrides are available. Independent checks reproduce all ten selected
pairs in the cohort-Ridge and single-trial-CNN reference cases.
