# R_6 extension: aligned traces and cross-axis correlations

This retrospective extension reuses the verified population R6 inputs: P1–P12,
series 8–9, ridge, CNN + ELU, EEGNet and CNN–BiLSTM at a fixed 2 ms prediction lead. No decoder is
trained or selected. Each of the three CNN seeds remains separate until derived
errors and correlations have been computed, then seeds receive equal weight.

Observed reduced wrist positions and saved predictions retain their original
128 ms cadence. Signed error is prediction minus observation; Euclidean error
is calculated before seed/trial averaging. Dynamics are calculated separately
on each complete 500 Hz observed series using the existing 41-sample cubic
Savitzky–Golay derivatives. No differentiation of decoded or averaged curves.
The original R6 40-sample edge exclusion and verified event clocks are retained.

Curvature uses ||v cross a|| / ||v||^3 in three dimensions. It is undefined for
this display at speed <= 0.02 reduced units/s (the existing R6 low-speed rule).
It describes the reduced-coordinate trajectory, not physical curvature in
inverse metres. Unequal upstream axis scaling can change its geometry. Jerk
and curvature are exploratory; results do not establish neural mechanisms.

Single trials use seconds since LED-on. Average profiles use 12 bins within
each of the eight event-defined stages. A trial contributes the mean of its
actual saved target samples to each bin; empty bins remain missing. No
interpolation invents decoder samples. Trials are averaged equally within
series, series equally within participant, and participants equally within
cohort. Condition and history filters are applied before these averages.
Observed/predicted averages and error averages are computed separately.
The magnitude of an average residual is not the reported mean error magnitude.

Timeline panels keep position, velocity, acceleration, jerk and curvature visible
together. Each panel selects one quantity component and one error component,
with automatic strongest-|rho| selection as the default. Curvature is scalar. XYZ and magnitude choices
are available where applicable, and the error selector includes Euclidean error.
Position has an Observed/Predicted selector; exactly one position signal is drawn.
Quantity values use the labelled left-hand scale and error uses the right-hand
scale. Choices persist while switching report tabs.

Automatic selection compares every available quantity component (XYZ and
magnitude, or scalar curvature) against XYZ error and Euclidean error, using
the current position signal, error representation, decoder and selected trials.
It maximizes absolute correlation, treating negative and positive relationships
equally. Up to 16 pairs are compared per panel (four for curvature); equal
values within 1e-12 retain the first pair in the displayed component order.
This selection is descriptive and uses the viewed data, so its coefficient is
not an independent confirmation. Support remains visible for the selected pair.
Changing either component switches that panel to Manual. Selecting Strongest
|rho| again restores automatic selection when filters change.

Each panel reports its selected pair's zero-lag whole-trial Spearman correlation
and contributing trial, participant and paired-target counts. These statistics
use original target samples, not the displayed stage-normalized average curves.
For each trial, every CNN + ELU seed must have a defined coefficient before seed
coefficients are averaged. Trials, series and participants follow the existing
equal-weight hierarchy. At least six finite paired targets and nonconstant
variables are required; unsupported correlations are marked unavailable. The
correlations are descriptive, with no independent-window p-values. Magnitudes
and errors are computed seed-wise before averaging displayed values.

Condition controls use audited current/previous weight and surface metadata,
within each recording series. First trials have no preceding-trial condition.
Held-out series 8–9 have fixed sandpaper: no surface-switch comparison is
available. Stage labels describe event intervals, not presumed neural routines.

Heatmaps use a nested 9×9 layout. The outer 3×3 blocks are Low/Middle/High
observed-quantity magnitude against Low/Middle/High Euclidean error magnitude.
Each block has three observed XYZ rows and three error XYZ columns. Choose
velocity, acceleration, jerk or position as the observed quantity. Signed or
absolute axis error is available. Cells use a fixed diverging −1 to +1 colour
scale without printed coefficients. Values and support are in tooltips and the
expandable table. Hatched cells lack support or have constant variables.

Bin boundaries are fixed descriptive tertiles within participant, calculated
from all original targets in both saved series before stage or condition
filtering. Error cutoffs are model-specific; CNN + ELU uses the mean of the
three seed-wise Euclidean errors, not the norm of the ensemble residual.
These are descriptive evaluation bins, not a training-time selection rule.
Observed and error magnitude conditioning restricts the range and can change
correlations. Block differences do not independently establish mechanisms.

Correlations use original samples within each trial, selected stage and bin
pair, with at least six paired observations and nonconstant variables. Each
CNN + ELU seed is evaluated on the same bin mask; all three seed coefficients
must be defined before averaging them. Trial, series and participant means
follow the same hierarchy as the time series. Each cell has its own support.
Whole-trial correlations can reflect stage composition. No independent-window
p-values are reported. Curvature remains a scalar time-series diagnostic.

The added EEGNet and CNN–BiLSTM each use one saved seed, with original targets,
series identifiers, truth arrays and file hashes checked against the verified
fixed 2 ms held-out evaluation. They are included through a separate aggregate
prediction payload; historical model outputs are unchanged. The pre-existing
error-explainer fits still cover only ridge and CNN + ELU.

The standalone interactive report embeds its data and performs no network fetch
for traces or charts. These familiar held-out data are used descriptively.
