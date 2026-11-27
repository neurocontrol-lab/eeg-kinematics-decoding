"""Generate the standalone experiment reports from saved aggregate results."""
import argparse
import base64
import csv
import html
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/neurocontrol-lab/eeg-kinematics-decoding/blob/main/"
CAT = [
    ("dataset-audits", "Dataset audits", "Trial conditions, split coverage and coordinate checks."),
    ("continuous-decoding", "Continuous kinematics decoding", "Original and corrected P1 baselines."),
    ("model-comparison", "Model comparison", "Four wrist-position decoders evaluated across P1–P12 at a fixed 2 ms prediction lead."),
    ("participant-transfer", "Cross-participant decoding", "Frozen P1 fits evaluated across P2–P12."),
    ("stage-decoding", "Stage-specific decoding", "Does stage specialization improve wrist prediction beyond pooled decoders and training means?"),
    ("decoder-error-dynamics", "Movement dynamics and decoder error", "When does prediction error increase, and what movement accompanies it?"),
    ("condition-decoding", "Condition decoding", "Weight decoding across stages, repeats and switches."),
    ("inference-latency", "Inference benchmark", "Warmed CPU and GPU model-call latency."),
    ("timing-alignment", "Timing alignment", "Prediction leads and paired held-out results."),
    ("history-duration", "EEG history duration", "Matched 256, 512 and 1,024 ms EEG histories."),
    ("movement-targets", "Movement targets", "Wrist position compared with signed velocity."),
]
# Header navigation points at public documents, not local workspace paths.
RESOURCES = [
    ("Registry and roadmap", "Completed, active and planned experiments, priorities and findings.",
     "https://docs.google.com/spreadsheets/d/1Q2nJqr66ftuz7CP9dMiYRdE2RGwavmGbMGDkOS7yiWg/edit"),
    ("Slide decks", "Meeting presentations grouped by the experiments they report.", GITHUB + "presentations/README.md"),
    ("Project ideas", "Research questions, proposed extensions and discussion context.", GITHUB + "documentation/PROJECT_IDEAS.md"),
    ("Methods", "Protocols, data definitions, split rules and reproducibility guidance.", GITHUB + "documentation/README.md"),
    ("Dataset paper", "The WAY-EEG-GAL dataset paper: participants, task, conditions and event markers.",
     "https://doi.org/10.1038/sdata.2014.47"),
    ("GitHub", "Code, setup instructions, saved evidence and change history.",
     "https://github.com/neurocontrol-lab/eeg-kinematics-decoding"),
]
HOMEPAGE_EVIDENCE = {
    "dataset-audits": ("outputs/condition-audit-20261014T115618Z/RESULTS.md", None,
                       "outputs/condition-audit-20261014T115618Z/results.json"),
    "continuous-decoding": ("outputs/pipeline-v2-corrected-baseline-p1-gpu-20260929T173627Z/RESULTS.md",
                            "documentation/methods/PIPELINE_V2_CORRECTED_BASELINE.md",
                            "outputs/pipeline-v2-corrected-baseline-p1-gpu-20260929T173627Z/results.json"),
    "model-comparison": ("outputs/timing-decoder-preferences-p1-p12-20261111T113206Z/RESULTS.md",
                         "documentation/methods/T1_DECODER_GAP_PREFERENCES.md",
                         "outputs/timing-decoder-preferences-p1-p12-20261111T113206Z/heldout/population_summary.json"),
    "participant-transfer": ("outputs/frozen-p1-cross-participant-gpu-20260930T125956Z/RESULTS.md",
                             "documentation/methods/FROZEN_P1_TRANSFER.md",
                             "outputs/frozen-p1-cross-participant-gpu-20260930T125956Z/participant_metrics.csv"),
    "stage-decoding": ("outputs/c5-stage-speed-bins-20261126/RESULTS.md",
                        "outputs/c5-stage-speed-bins-20261126/PROTOCOL.md",
                        "outputs/c5-stage-speed-bins-20261126/comparison_scores.csv"),
    "decoder-error-dynamics": ("outputs/r6-aligned-dynamics-population-20261127/RESULTS.md",
                               "documentation/methods/R6_ALIGNED_TRACES.md",
                               "outputs/r6-aligned-dynamics-population-20261127/verification.json"),
    "condition-decoding": ("outputs/c10-stage-weight-full-stage-20261114/RESULTS.md",
                          "outputs/c10-stage-weight-full-stage-20261114/PROTOCOL.md",
                          "outputs/c10-stage-weight-full-stage-20261114/summary.json"),
    "inference-latency": ("outputs/inference-benchmark-p1-20261014/RESULTS.md", None,
                          "outputs/inference-benchmark-p1-20261014/gpu_results.json"),
    "timing-alignment": ("outputs/timing-decoder-preferences-p1-p12-20261111T113206Z/RESULTS.md",
                         "documentation/methods/T1_DECODER_GAP_PREFERENCES.md",
                         "outputs/timing-decoder-preferences-p1-p12-20261111T113206Z/validation_scores.csv"),
    "history-duration": ("outputs/history-duration-p1-p12-gpu-20261028T132600Z/RESULTS.md",
                         "documentation/methods/HISTORY_DURATION.md",
                         "outputs/history-duration-p1-p12-gpu-20261028T132600Z/group_summary.json"),
    "movement-targets": ("outputs/position-velocity-p1-p12-20261110T171409Z/RESULTS.md",
                        "documentation/methods/POSITION_VELOCITY.md",
                        "outputs/position-velocity-p1-p12-20261110T171409Z/population_summary.json"),
}


NAMES = {
    "training_mean": "Training mean", "training_majority": "Training majority", "cnn": "CNN",
    "cnn_elu": "CNN + ELU", "cnn_bilstm": "CNN–BiLSTM", "eegnet_regression": "EEGNet",
    "ridge": "Ridge", "shrinkage_lda": "Shrinkage LDA", "logistic": "Logistic regression",
    "timing_only": "Duration only", "logistic_plus_duration": "EEG + duration",
    "previous_weight": "Previous weight", "schedule": "Schedule lookup",
}
def label(code):
    return NAMES.get(code, code.replace("_", " ").capitalize())


def build_data(root):
    outputs = root / "outputs"
    def data(run, file="results.json"):
        return json.loads((outputs / run / file).read_text(encoding="utf-8-sig"))
    def rows(run, file):
        with (outputs / run / file).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    def study(title, summary, sources, views, figures=(), limits="", terms=()):
        return dict(title=title, summary=summary, sources=[(title, GITHUB + "outputs/" + path)
                    for title, path in sources], views=views,
                    figures=[(caption, "data:image/png;base64," + base64.b64encode((outputs / path).read_bytes()).decode("ascii"))
                             for caption, path in figures], limits=limits, terms=terms)
    def view(title, headers, records, filters=(), chart=None, reference=None, description="", order=None, initial=None, selectors=(), metrics=(), matrix_row=None, table_note=None):
        records = list(records)
        if not records or any(len(row) != len(headers) for row in records):
            raise ValueError(f"Missing data or mismatched columns: {title}")
        return dict(title=title, headers=headers, rows=records, filters=list(filters), chart=chart,
                    reference=reference, description=description, order=order, initial=initial or {},
                    selectors=list(selectors), **({"metrics": metrics} if metrics else {}),
                    **({"matrixRow": matrix_row} if matrix_row is not None else {}),
                    **({"tableNote": table_note} if table_note else {}))
    def ci(values, mult=1):
        return tuple(float(x)*mult for x in values)
    def pct(value):
        return 100 * float(value)
    def source(run, filename="RESULTS.md", caption="Detailed report"):
        return caption, f"{run}/{filename}"

    audit = "condition-audit-20261014T115618Z"
    axes = "vertical-axis-audit-20261020"
    counts = {}
    for r in rows(audit, "trial_conditions.csv"):
        key = tuple(r[k] for k in ("participant","run","v2_split","series_type","weight_grams","surface_label"))
        counts[key] = counts.get(key, 0) + 1
    audit_records = [(p,int(s),sp,kind,int(w),surface,n) for (p,s,sp,kind,w,surface),n in counts.items()]
    assert sum(row[-1] for row in audit_records) == 3528
    axis_records = [(p,target.capitalize(),axis.upper(),r["hold_minus_prelift_cm_median"],
                     r["postreplace_minus_hold_cm_median"],r["dominant_lift_displacement_count"],val["trials"])
                    for p,val in data(axes)["participants"].items() for target in ("object","wrist")
                    for axis,r in val[target].items()]
    audits = [
        study("Trial-condition coverage", "Inspect the distribution of weight and surface across participants, series and the corrected decoding split.",
              [source(audit)], [view("Trial counts",["Participant","Series","Split","Series type","Weight (g)","Surface","Trials"],
              audit_records,[0,2,3,4,5],description="Counts are grouped by participant, series and current weight/surface. Series type comes from BlockType.")]),
        study("Vertical-axis audit", "Raw object and wrist trajectories rise most along Z during lift. Force sensors use a different axis convention.",
              [source(axes,"REPORT.md")], [view("Lift and lowering displacement",["Participant","Target","Axis","Median lift (cm)","Median lowering (cm)","Dominant lift trials","Trials"],axis_records,[0,1,2])],
              [("Example lift and lowering traces",f"{axes}/axis_check_example.png")]),
    ]

    def model_scores(run):
        return {name: val.get("test", val) for name, val in data(run)["models"].items()}

    def model_view(run):
        rec = []
        for name, score in model_scores(run).items():
            for i, axis in enumerate("XYZ"):
                rec.append((label(name),axis,score["r2"][i],score["mse"][i],score["mae"][i]))
            rec.append((label(name),"Mean XYZ",mean(score["r2"]),mean(score["mse"]),mean(score["mae"])))
        return view("Axis metrics",["Model","Axis","R²","MSE","MAE"],rec,[0,1],default_chart(0,2,1),0,
                    "The mean is the arithmetic mean of the three axis scores.", ["Mean XYZ","X","Y","Z"])

    original = "original-p1-gpu"
    correct = "pipeline-v2-corrected-baseline-p1-gpu-20260929T173627Z"
    six = "six-model-comparison-p1-gpu-20260930T095506Z"
    baseline = [
        study("Original P1 baseline", "The original CNN and CNN–BiLSTM are retained for reproduction.", [source(original)], [model_view(original)],
              limits="This original evaluation protocol differs from the corrected run. Compare scores within a protocol."),
        study("Corrected P1 baseline", "Whole-series splits, training-only scaling and windows kept within recording series.", [source(correct)], [model_view(correct)],
              [("Training and validation learning curves",f"{correct}/learning_curves.png")],
              "The displayed errors use training-standardized targets."),
    ]
    frozen = "frozen-p1-cross-participant-gpu-20260930T125956Z"
    r_transfer = [(r["participant"],label(r["model"]),{"all_evaluated_runs":"All evaluated series","primary_runs_8_9":"Test series 8–9"}[r["scope"]],int(r["windows"]),
                   *(float(r[f"r2_{a}"]) for a in "xyz"),mean(float(r[f"r2_{a}"]) for a in "xyz"))
                  for r in rows(frozen,"participant_metrics.csv")]
    transfer = [study("Frozen P1 transfer", "The P1 models and scalers were reused across participants without adaptation.",
                     [source(frozen)], [view("Per-participant transfer",["Participant","Model","Scope","Windows","R² X","R² Y","R² Z","Mean R²"],r_transfer,[0,1,2],default_chart(0,7,1),0,initial={"Scope":"Test series 8–9"})],
                     limits="P1 is the source reference. The two evaluation scopes cover different recording series.")]

    saved = "saved-decoder-analysis-p1-20261013T172654Z"
    r6 = "r6-population-error-models-20261111"
    r6follow = "t1-r6-followup-20261110"
    r6_errors = [(r["participant"],label(r["model"]),int(r["window_ms"]),label(r["features"]),int(r["trials"]),
                  float(r["mse"]),float(r["r2"]) if r["r2"] else None) for r in rows(r6,"participant_error_models.csv")]
    r6_corr = [(r["participant"],label(r["model"]),label(r["stage"]),int(r["trials"]),float(r["rho"]))
               for r in rows(r6,"participant_stage_correlations.csv")]
    stages = [
        study("Population error explanation", "Compare the fit of retrospective error models and the within-stage association between speed and decoder error.",
              [source(r6), source(r6follow, caption="Population streak follow-up"),
               source(saved, caption="Archived P1 decoder errors and trial timing")], [
                  view("Error models",["Participant","Decoder","Smoothing (ms)","Features","Trials","Error-model MSE","Error-model R²"],r6_errors,[0,1,2,3]),
                  view("Speed–error correlation",["Participant","Decoder","Stage","Trials","Spearman ρ"],r6_corr,[0,1,2],default_chart(2,4,1),0,initial={"Participant":"P1"})],
              [("Population smoothing sensitivity",f"{r6}/smoothing_comparison.png")],
              "These scores describe how well observed kinematics and stages explain saved decoder errors.",
              terms=(("Error norm", "The three-dimensional distance between the predicted and observed wrist position."),)),
    ]

    aligned_run = "r6-aligned-dynamics-population-20261127"
    if (outputs / aligned_run / "verification.json").is_file():
        if data(aligned_run, "verification.json")["status"] != "passed":
            raise ValueError("Aligned R6 report requires verification.")
        traces = study("R_6 · Aligned movement, dynamics and error",
            "Inspect individual trials or condition, series, participant and cohort averages, then compare dynamics with decoder errors across axes.",
            [source(aligned_run), ("Protocol", "../documentation/methods/R6_ALIGNED_TRACES.md"),
             source(aligned_run, "verification.json", "Verification")], [],
            limits="Retrospective associations on familiar held-out series; no new decoder fitting. Observed dynamics and event labels do not establish neural mechanisms.",
            terms=(("Decoder scope", "The timeline and heatmap decoders are participant-specific models trained across stages at a fixed 2 ms lead. "
                    "CNN + ELU averages three saved seeds; EEGNet and CNN–BiLSTM each use one saved seed. The stage-specific decoding report contains the specialist comparisons."),
                   ("Averages", "Single trials use real seconds. Average profiles divide each event stage into 12 relative-time bins. "
                    "Trials contribute equally within series, series within participants, and participants within the cohort. Empty bins remain missing."),
                   ("Errors and CNN seeds", "Signed error is predicted minus observed position. Absolute errors and Euclidean norms are computed separately for each CNN seed before averaging. "
                    "Mean error is not the distance between the displayed mean trajectories."),
                   ("Condition and history", "Repeat/switch compares a trial’s weight with the preceding trial in the same series. "
                    "These series vary weight and keep sandpaper fixed, so surface-switch trials are unavailable."),
                   ("3D curvature", "How sharply the reduced-coordinate path bends: ||velocity × acceleration|| / speed³, the inverse local turning radius. "
                    "It is hidden at speed ≤ 0.02 reduced units/s. It is not a physical curvature in inverse metres.")))
        traces["traceExplorer"] = data(aligned_run, "report_data.json")
        trace_data = traces["traceExplorer"]
        trace_data["decoders"] = [dict(label="Ridge",offsets=[6],seeds=1),dict(label="CNN + ELU",offsets=[9,12,15],seeds=3)]
        added_path = outputs / aligned_run / "additional_predictions.json"
        if added_path.is_file():
            verification = data(aligned_run, "additional_decoder_verification.json")
            if verification["status"] != "passed":
                raise ValueError("Additional R6 decoders require verification.")
            import hashlib
            if hashlib.sha256(added_path.read_bytes()).hexdigest() != verification["payload_sha256"]:
                raise ValueError("Additional R6 prediction payload hash differs.")
            added = data(aligned_run, "additional_predictions.json")
            trace_data["decoders"].extend(added["decoders"])
            trace_data["fields"].extend([f"{model}_{axis}" for model in ("eegnet", "cnn_bilstm") for axis in "xyz"])
            traces["sources"].append(("Additional decoder verification", GITHUB + "outputs/" + aligned_run + "/additional_decoder_verification.json"))
            for trial in trace_data["trials"]:
                key = f"{trial['participant']}/{trial['series']}/{trial['trial']}"
                extra = added["trials"][key]
                if len(extra) != len(trial["rows"]):
                    raise ValueError(f"Mismatched additional R6 targets: {key}")
                for row, prediction in zip(trial["rows"],extra):
                    row.extend(prediction)
        stages.insert(0, traces)

    c5 = "c5-stage-specific-ridge-20261114"
    ridge_reference = c5 if (outputs / c5 / "population_summary.json").is_file() else None
    c5_models = "c5-stage-specific-models-20261114"
    if (outputs / c5_models / "summary.json").is_file():
        stages[0:0] = stage_model_reports(c5_models, ridge_reference, data, rows, view, study, source)
    motion = "c5-stage-speed-bins-20261126"
    if (outputs / motion / "independent_verification.json").is_file():
        at = next((i + 1 for i, item in enumerate(stages) if item["title"] == "C_5 · Stage-specific decoders"), 1)
        stages.insert(at, stage_motion_report(motion, data, rows, view, study, source))
    elif ridge_reference:
        caption, path = source(c5, caption="C_5 ridge results")
        stages[0]["sources"].insert(0, (caption, GITHUB + "outputs/" + path))

    pilot = "weight-classification-p1-gpu-20261014T115817Z"
    c10 = "c10-stage-weight-20261114"
    full = "c10-stage-weight-full-stage-20261114"
    condition = condition_studies(c10, full, data, rows, view, study, source)

    p_rows = [(label(m),split.capitalize(),pct(r[split]["trial"]["balanced_accuracy"]),r[split]["trial"]["macro_f1"],r[split]["trial"]["n"])
              for m,r in data(pilot)["models"].items() for split in ("validation","test")]
    condition.append(study("P1 full-trial weight pilot","Three weight classes at fixed sandpaper. Both EEG classifiers scored below the held-out chance reference.",
                           [source(pilot)],[view("Trial classification",["Model","Split","Balanced accuracy (%)","Macro F1","Trials"],
                           p_rows,[1],default_chart(0,2,1),100/3,initial={"Split":"Test"})],
                           [("Trial confusion matrices",f"{pilot}/trial_confusion_matrices.png")]))

    perf = "inference-benchmark-p1-20261014"
    latency_rows = [(device.upper(),label(m),int(batch),val["median_ms"],val["p95_ms"],val["median_ms_per_window"],val["n_calls"])
                    for device in ("cpu","gpu") for m,r in data(perf,device+"_results.json")["models"].items()
                    for batch,val in r.items()]
    inference = [study("CPU and GPU inference latency","Compare warmed, synchronized calls at batch sizes 1 and 64.",[source(perf)],
        [view("Model-call latency",["Device","Model","Batch","Median (ms)","P95 (ms)","Median per window (ms)","Calls"],
        latency_rows,[0,1,2],default_chart(1,5,0),description="Use the batch filter to compare device latency. Includes transfer and synchronization, with preprocessing outside the timed call.",initial={"Batch":1})])]

    timing = "timing-decoder-preferences-p1-p12-20261111T113206Z"
    old_timing = "timing-alignment-population-gpu-20261028T133000Z"
    held = data(timing + "/heldout","population_summary.json")
    comparison = [
        study("Fixed-lead model comparison across P1–P12",
              "Each decoder is fit within each participant and evaluated on the same wrist targets in held-out series 8–9 at a fixed 2 ms prediction lead.",
              [source(timing, caption="Timing study and protocol"),
               source(timing + "/heldout", "population_summary.json", "Held-out scores"),
               source(timing + "/heldout", "verification.json", "Verification"),
               source(six, caption="Archived six-model P1 benchmark")],
              model_comparison_views(population_model_scores(held), view, "Cohort (P1–P12)"),
              limits="Cohort scores give each participant equal weight. CNN + ELU scores average three seeds within each participant. CNN–BiLSTM and EEGNet use one seed each."),
    ]
    val_rows = [(r["participant"],label(r["decoder"]),int(r["gap_ms"]),float(r["validation_mse"]))
                for r in rows(timing,"validation_scores.csv")]
    assert len(val_rows)==288
    gap_data=data(timing,"gap_counts.json")
    gap_rows=[(label(m),int(g),n) for m,counts in gap_data["per_decoder"].items() for g,n in counts.items()]
    gap_rows += [("CNN + ELU (3 seeds)",int(g),n) for g,n in gap_data["cnn_elu_three_seed_reference"].items()]
    test_rows=[(r["participant"],label(r["model"]),r["selected_gap_ms"],r["baseline_mse"],r["selected_mse"],r["selected_minus_baseline"])
               for r in held["participant_metrics"]]
    pop=[(label(m),r["mean_baseline_mse"],r["mean_selected_mse"],r["mean_selected_minus_baseline"],*r["paired_mse_difference_95_interval"],
          r["participants_improved"],r["participants_unchanged"],r["participants_worse"]) for m,r in held["population"].items()]
    timing_studies = [
        study("Prediction-lead validation", "Compare the six prediction leads using the same EEG windows, eligible timestamps and participant-specific splits.",
              [source(timing),source(old_timing,caption="Original population timing report")], [
              view("Selected lead counts",["Model","Lead (ms)","Participants"],gap_rows,[0],default_chart(1,2,0),
                   description="CNN + ELU and the two newer CNNs use seed 42 here. The three-seed CNN + ELU row gives the sensitivity comparison."),
              view("Validation scores",["Participant","Model","Lead (ms)","Validation MSE"],val_rows,[0,1,2])]),
        study("Held-out prediction-lead effects", "Compare the validation-selected lead with 2 ms on identical test targets.",
              [source(timing+"/heldout","population_summary.json","Saved held-out summary"),source(timing+"/heldout","verification.json","Verification")], [
              view("Population effects",["Model","2 ms MSE","Selected MSE","Change","95% lower","95% upper","Improved","Same","Worse"],
                   pop,[0],default_chart(0,3,None,4,5),0),
              view("Participant effects",["Participant","Model","Selected lead (ms)","2 ms MSE","Selected MSE","MSE change"],test_rows,[0,1],default_chart(0,5,1),0)],
              limits="CNN + ELU averages three seeds here. CNN–BiLSTM and EEGNet each use seed 42. Negative MSE changes favour the selected lead."),
    ]

    history = "history-duration-p1-p12-gpu-20261028T132600Z"
    h_rows = [(r["participant"],label(r["model"]),int(r["history_ms"]),float(r["baseline_mse"]),float(r["longer_mse"]),
               float(r["relative_mse_reduction_pct"])) for r in rows(history,"participant_effects.csv")]
    histories = [study("History length at a fixed input shape","Compare longer histories with the 256 ms reference at a fixed 2 ms prediction lead.",
        [source(history),source(history,"verification.json","Verification")],
        [view("Longer-history effects",["Participant","Model","History (ms)","256 ms MSE","Longer-history MSE","Relative MSE reduction (%)"],
        h_rows,[0,1,2],default_chart(0,5,2),0,initial={"Model":"Ridge"})], [("Population effects",f"{history}/group_effects.png")],
        "Longer histories change context and time-bin width together.")]
    velocity = "position-velocity-p1-p12-20261110T171409Z"
    target_rows = [(r["participant"],label(r["model"]),label(r["target"]),float(r["skill"]),*(float(r[f"r2_{a}"]) for a in "xyz"))
                   for r in rows(velocity,"participant_metrics.csv")]
    targets = [study("Position and signed velocity", "Compare target-specific skill at a fixed 2 ms prediction lead across P1–P12.",
        [source(velocity),source(velocity,"verification.json","Verification")],
        [view("Participant and target scores",["Participant","Model","Target","Skill vs training mean","R² X","R² Y","R² Z"],
              target_rows,[0,1,2],default_chart(0,3,2),0,initial={"Model":"Ridge"})], [("Paired population target skill",f"{velocity}/population_target_skill.png")],
        "Skill is measured against the training mean of each target. Velocity labels use centered smoothing of the observed trace.")]
    explanations = (
        (("Recording series", "A series contains multiple trials. Series type describes whether weight, surface friction, or both vary within it."),),
        (("R²", "The fraction of observed variation explained by prediction. Zero matches the constant held-out mean. Negative values score worse than that reference."),
         ("MSE and MAE", "Mean squared error gives larger misses more weight. Mean absolute error averages the size of misses.")),
        (("R²", "Zero matches a constant prediction of the held-out mean for that axis. Higher is better."),
         ("MSE and MAE", "Mean squared error and mean absolute error use training-standardized targets. Lower is better."),
         ("Mean XYZ", "The arithmetic mean of the three wrist-axis scores.")),
        (("Frozen model", "The P1-trained model and scalers are reused as-is for each participant. P1 is the source reference."),),
        (),
        (),
        (("Batch", "The number of EEG windows processed in a single model call."), ("P95 latency", "The time that 95% of measured calls finished within.")),
        (("Prediction lead", "The time from the final sample in the EEG input window to the wrist-position target."),),
        (("EEG history", "The interval of EEG a model receives for each prediction. Every history is represented by 128 time bins."),),
        (("Skill vs training mean", "A score of zero matches a constant prediction based on the training mean. Positive scores improve on that reference."),),
    )
    categories = [audits, baseline, comparison, transfer, stages, condition, inference, timing_studies, histories, targets]
    for studies, terms in zip(categories, explanations):
        if terms:
            next(s for s in studies if not s["terms"])["terms"] = terms
    c5_studies = [item for item in stages if item["title"].startswith("C_5")]
    r6_studies = [item for item in stages if not item["title"].startswith("C_5")]
    categories[4:5] = [c5_studies, r6_studies]
    return categories


def split_report_tabs(studies, slug):
    """Reorganize existing views; retain every score row and the shared trace payload."""
    def grouped(title, summary, selections):
        sources, terms, views, figures, limits = [], [], [], [], []
        for study, picked in selections:
            for item in study["sources"]:
                if item not in sources:
                    sources.append(item)
            for item in study["terms"]:
                if item not in terms:
                    terms.append(item)
            for item in study["figures"]:
                if item not in figures:
                    figures.append(item)
            if study["limits"] and study["limits"] not in limits:
                limits.append(study["limits"])
            views.extend(picked)
        return dict(title=title,summary=summary,sources=sources,terms=terms,views=views,figures=figures,limits=" ".join(limits))
    if slug == "stage-decoding":
        by_title = {study["title"]: study for study in studies}
        specialist = by_title["C_5 · Stage-specific decoders"]
        pooled = by_title["C_5 · Full pooled decoders"]
        matched = by_title["C_5 · Sample-matched pooled controls"]
        speed = by_title["C_5 · Stage and speed-bin comparisons"]
        def named(study, wanted, prefix=""):
            return [dict(view, title=prefix+view["title"]) for view in study["views"] if view["title"] in wanted]
        tabs = [
            grouped("Stage comparisons", "Compare specialist, pooled and training-mean predictions on the same targets.", [
                (specialist,named(specialist,["Held-out MSE comparison","Balanced paired effects"])),
                (specialist,named(specialist,["Balanced model scores","Scores by evaluation stage"],"Specialists · ")),
                (pooled,named(pooled,["Balanced model scores","Scores by evaluation stage"],"Full pooled · "))]),
            grouped("Speed bins", speed["summary"], [(speed,speed["views"])]),
            grouped("Cross-stage transfer", "Test each specialist on its own stage and on other stages.", [
                (specialist,named(specialist,["Train stage × evaluation stage"]))]),
            grouped("Sample-matched controls", matched["summary"], [
                (matched,matched["views"]), (specialist,named(specialist,["Ridge same-stage paired effects"]))]),
        ]
        assert sum(len(t["views"]) for t in tabs) == sum(len(s["views"]) for s in studies)
        return tabs, None
    if slug == "decoder-error-dynamics":
        traces = next(study for study in studies if "traceExplorer" in study)
        errors = next(study for study in studies if study["title"] == "Population error explanation")
        base = {key:value for key,value in traces.items() if key != "traceExplorer"}
        tabs = [
            dict(base,title="Aligned timelines",summary="Inspect original trial traces or condition, series, participant and cohort averages.",explorerMode="Aligned time series"),
            dict(base,title="Correlation heatmaps",summary="Explore a 3×3 grid of observed-magnitude versus error-magnitude bins, with nine XYZ correlations inside each block.",explorerMode="Correlation heatmap"),
            dict(errors,title="Error models",summary=errors["summary"] + " These saved explanatory fits cover Ridge and CNN + ELU; all four decoders are available in timelines and heatmaps."),
        ]
        return tabs, traces["traceExplorer"]
    return studies, None


MODEL_METRICS = ("r2", "mse", "mae")
MODEL_AXES = ("Mean XYZ", "X", "Y", "Z")


def population_model_scores(held):
    people = tuple(f"P{i}" for i in range(1, 13))
    models = ("ridge", "cnn_elu", "cnn_bilstm", "eegnet_regression")
    scores = {person: {} for person in people}
    target_counts = {}
    for row in held["participant_metrics"]:
        person, model = row["participant"], row["model"]
        if model in scores[person]:
            raise ValueError(f"Duplicate model comparison scores for {person}, {model}.")
        if target_counts.setdefault(person, row["test_targets"]) != row["test_targets"]:
            raise ValueError(f"Held-out target counts differ across decoders for {person}.")
        scores[person][model] = {metric: row[f"baseline_axis_{metric}"] for metric in MODEL_METRICS}
    if any(set(group) != set(models) for group in scores.values()):
        raise ValueError("The model comparison needs all four decoders for P1–P12.")

    cohort = {}
    for model in models:
        cohort[model] = {
            metric: [mean(scores[person][model][metric][i] for person in people) for i in range(3)]
            for metric in MODEL_METRICS
        }
        if not isclose(mean(cohort[model]["mse"]), held["population"][model]["mean_baseline_mse"], abs_tol=1e-12):
            raise ValueError(f"Cohort MSE differs from the saved fixed-lead summary for {model}.")
    return {"Cohort (P1–P12)": cohort, **scores}


def model_comparison_views(scores, view, default_participant):
    records = []
    for person, models in scores.items():
        for model, metrics in models.items():
            axes = tuple(metrics[metric] for metric in MODEL_METRICS)
            records.append((person, label(model), "Mean XYZ", *(mean(values) for values in axes)))
            records.extend((person, label(model), axis, *values) for axis, values in zip("XYZ", zip(*axes)))
    headers = ["Participant", "Model", "Axis", "R²", "MSE", "MAE"]
    filters = [0, 1, 2]
    metrics = [(3, 0, None, None), (4, None, None, None), (5, None, None, None)]
    initial = {"Participant": default_participant}
    return [
        view("Model comparison", headers, records, filters, default_chart(1, 3, 2, connect=False), 0,
             "Compare models with X, Y, Z and their mean on the same plot. For R², the dashed line marks the held-out mean reference at zero.",
             initial=initial, selectors=(0,), metrics=metrics),
        view("Axis breakdown", headers, records, filters, default_chart(2, 3, 1, connect=False), 0,
             "Compare the models on each wrist axis or select a model to inspect its axis profile.",
             order=MODEL_AXES, initial=initial, selectors=(0,), metrics=metrics),
    ]


def condition_studies(crop, full, data, rows, view, study, source):
    """Keep published cohort intervals and use the published participant summaries."""
    stages = ("Preparation", "Reach", "Loading", "Lift/hold")
    cohort = "Cohort (P1–P12)"
    representations = (("Full stage", full), ("Centered 64 ms crop", crop))
    controls = ("Previous weight", "Schedule lookup")
    probability_fields = ("p165", "p330", "p660")
    accuracy_rows, margin_rows = [], []
    probabilities = {}
    individuals = {}

    for representation, run in representations:
        probability_summary = data(run, "report_probability_summary.json")
        if probability_summary["verification"]["status"] != "passed":
            raise ValueError("Weight probability summaries require verification.")
        for row in probability_summary["rows"]:
            key = (representation, label(row["model"]), row["stage"], row["participant"])
            if key in probabilities:
                raise ValueError(f"Duplicate switch probability summary: {key}")
            probabilities[key] = row
        for row in data(run, "report_participant_summary.json"):
            key = (representation, row["participant"], row["model"], row["stage"], row["group"])
            if key in individuals:
                raise ValueError(f"Duplicate participant summary: {key}")
            individuals[key] = (row["balanced_accuracy_pct"], row["switch_preference_pp"], row["trial_count"])

        saved = data(run, "summary.json")["models"]
        for model, metrics in saved.items():
            for stage, result in metrics["stages"].items():
                for group in ("Repeat", "Switch"):
                    matching = sorted((p, values) for (rep, p, m, s, g), values in individuals.items()
                                      if (rep, m, s, g) == (representation, model, stage, group))
                    lower, upper = (100 * v for v in result[group.lower() + "_balanced_accuracy"][1:])
                    score = 100 * result[group.lower() + "_balanced_accuracy"][0]
                    if len(matching) != 12 or not isclose(mean(v[0] for _, v in matching), score, abs_tol=1e-9):
                        raise ValueError(f"Participant scores do not reproduce the cohort: {model}, {stage}, {group}")
                    prefix = (representation, label(model), stage, group)
                    accuracy_rows.append((*prefix, cohort, score, lower, upper, sum(v[2] for _, v in matching)))
                    accuracy_rows.extend((*prefix, p, v[0], None, None, v[2]) for p, v in matching)
                    if group == "Switch":
                        score, lower, upper = (100 * v for v in result["actual_minus_previous"])
                        if not isclose(mean(v[1] for _, v in matching), score, abs_tol=1e-9):
                            raise ValueError(f"Participant preferences do not reproduce the cohort: {model}, {stage}")
                        prefix = (representation, label(model), stage)
                        margin_rows.append((*prefix, cohort, score, lower, upper, sum(v[2] for _, v in matching)))
                        margin_rows.extend((*prefix, p, v[1], None, None, v[2]) for p, v in matching)

    definitions = (
        ("Full stage and 64 ms crop", "Full stage averages each EEG channel into 32 ordered bins between that stage’s event markers. The crop uses 32 consecutive samples from the centre of the stage."),
        ("Repeat and switch trials", "A repeat uses the same object weight as the immediately preceding trial in that recording series. A switch changes the weight, for example from 165 g to 330 g."),
        ("Balanced accuracy", "The average of the three weight-class recalls, giving each weight equal influence. The chance reference is 33.3%."),
        ("Switch preference", "On switch trials, subtract the decoder’s probability for the previous weight from its probability for the current weight. For example, 60% for the current weight minus 25% for the previous weight gives +35 percentage points. Positive values favour the current weight. Each of the six possible weight transitions gets equal weight."),
        ("Duration control", "Duration only uses the elapsed time between the stage’s start and end events. EEG + duration gives logistic regression both full-stage EEG features and that duration."),
    )
    scope = "The cohort scores average P1–P12 equally. The 95% intervals resample participants and appear only in the cohort view. Past-weight and schedule controls are available in the model filter."
    chosen = {"EEG input": "Full stage", "Participant": cohort}
    references = [source(full, caption="Full-stage report"), source(crop, caption="64 ms crop report")]
    first = study("C_10 · Weight decoding by movement stage",
        "Explore the same 769 held-out trials with EEG from the entire stage or its central 64 ms. The trial set includes 494 repeats and 275 switches.", references, [
        view("Balanced accuracy", ["EEG input","Model","Stage","Trial group","Participant","Balanced accuracy (%)","95% lower","95% upper","Trials"],
             accuracy_rows, [0,4,1,2,3], default_chart(2,5,1,6,7,context_only=controls), 100/3,
             scope, stages, initial={**chosen, "Trial group":"Switch"}, selectors=(0,4,3)),
    ], limits="Post-contact results may reflect movement, sensory feedback or artifacts. The schedule lookup uses the shared trial sequence.", terms=definitions)

    comparison_rows, preference_changes = [], []
    for model, by_stage in data(full, "paired_comparison.json")["comparisons"].items():
        for stage, by_group in by_stage.items():
            for group, result in by_group.items():
                group = group.capitalize()
                prefix = ("EEG + duration vs duration" if model == "incremental" else label(model), stage, group)
                metric = result["balanced_accuracy"]["delta"]
                comparison_rows.append((*prefix, cohort, *(100 * x for x in metric)))
                effects = []
                for participant in (f"P{i}" for i in range(1, 13)):
                    new_model = "logistic_plus_duration" if model == "incremental" else model
                    ref_model = "timing_only" if model == "incremental" else model
                    ref_rep = "Full stage" if model == "incremental" else "Centered 64 ms crop"
                    point = individuals["Full stage", participant, new_model, stage, group][0] - individuals[ref_rep, participant, ref_model, stage, group][0]
                    effects.append(point)
                    comparison_rows.append((*prefix, participant, point, None, None))
                if not isclose(mean(effects), 100 * metric[0], abs_tol=1e-9):
                    raise ValueError(f"Participant changes do not reproduce the cohort: {model}, {stage}, {group}")
                if group == "Switch":
                    preference_delta = result["switch_preference"]["delta"]
                    preference_changes.append((*prefix[:2], cohort, *(100 * x for x in preference_delta)))
                    effects = []
                    for participant in (f"P{i}" for i in range(1, 13)):
                        point = (individuals["Full stage", participant, new_model, stage, group][1]
                                 - individuals[ref_rep, participant, ref_model, stage, group][1])
                        effects.append(point)
                        preference_changes.append((*prefix[:2], participant, point, None, None))
                    if not isclose(mean(effects), 100 * preference_delta[0], abs_tol=1e-9):
                        raise ValueError(f"Participant preference changes do not reproduce the cohort: {model}, {stage}")
    second = study("C_10 · Paired changes in accuracy",
        "Positive changes favour the full-stage EEG representation or the combined EEG and duration model.",
        [*references, source(full, "full_stage_comparison.png", "Download the paired-comparison figure (PNG)")],
        [view("Paired changes", ["Model or comparison","Stage","Trial group","Participant","Accuracy change (pp)","95% lower","95% upper"],
        comparison_rows, [3,0,1,2], default_chart(1,4,0,5,6), 0, scope, stages,
        initial={"Participant":cohort, "Trial group":"Switch"}, selectors=(3,2))],
        terms=(("Paired change", "For each participant, subtract accuracy with the 64 ms crop from accuracy with the full stage on the same trials. The EEG + duration comparison subtracts accuracy with duration alone."),
               ("Percentage points (pp)", "An increase from 40% to 55% is a gain of 15 percentage points.")))
    probability_rows = []
    for row in margin_rows:
        saved = probabilities[tuple(row[:4])]
        values = [100 * value if value is not None else None
                  for key in ("current", "previous", "remaining") for value in saved[key]]
        if saved["trials"] != row[-1] or not isclose(values[0] - values[3], row[4], abs_tol=1e-9):
            raise ValueError(f"Switch probabilities do not reproduce preference: {row[:4]}")
        probability_rows.append((*row[:-1], *values, row[-1]))
    preference = study("C_10 · Previous-weight preference comparison",
        "On the 275 switch trials, does the decoder favour the current weight or the previous trial’s weight?",
        [*references, source(full, "paired_comparison.json", "Paired preference comparisons"),
         source(full, "report_probability_summary.json", "Full-stage probability summaries"),
         source(crop, "report_probability_summary.json", "64 ms probability summaries")], [
        view("Current versus previous weight", ["EEG input","Model","Stage","Participant","Current minus previous (pp)","95% lower","95% upper",
              "Current weight probability (%)","Current 95% lower","Current 95% upper",
              "Previous weight probability (%)","Previous 95% lower","Previous 95% upper",
              "Remaining weight probability (%)","Remaining 95% lower","Remaining 95% upper","Trials"],
             probability_rows, [0,3,1,2], default_chart(2,4,1,5,6,context_only=controls), 0,
             "Use Chart metric to select current, previous or remaining-weight probability, or their current-minus-previous difference. "
             "For the difference, positive favours current and negative favours previous; zero means equal probability for those two weights. "
             "Probability charts use a 33.3% uniform reference. " + scope,
             stages, initial=chosen, selectors=(0,3),
             metrics=((4,0,5,6), (7,100/3,8,9), (10,100/3,11,12), (13,100/3,14,15))),
        view("Paired changes in preference", ["Model or comparison","Stage","Participant","Preference change (pp)","95% lower","95% upper"],
             preference_changes, [2,0,1], default_chart(1,3,0,4,5), 0,
             "Subtract the 64 ms crop preference from full-stage preference on the same switch trials. "
             "For EEG + duration, subtract duration-only preference instead. A positive change shifts the "
             "decoder towards the current weight; it does not necessarily make the absolute preference positive. " + scope,
             stages, initial={"Participant":cohort}, selectors=(2,)),
        ], limits="Probability preference measures decoder output. It does not establish what the participant expected. "
                  "Pre-contact EEG intervals include zero for all four models; post-contact results may reflect movement or sensory feedback. "
                  "The intervals are exploratory and the shared trial schedule limits interpretation.",
        terms=(definitions[0], definitions[1],
               ("Preference score", "P(current weight) minus P(previous weight), in percentage points, on switch trials only. "
                "Positive values favour the current weight; negative values favour the previous weight. "
                "For example, 25% current minus 60% previous gives −35 pp. Repeat trials cannot distinguish the two labels."),
               ("Remaining weight", "The third weight that is neither current nor previous on a switch trial. "
                "For a 165 g to 330 g switch, it is 660 g. The three displayed probabilities sum to 100%; "
                "their separate confidence bounds need not sum to 100%."),
               ("Cohort and intervals", "Each of the six directed weight transitions receives equal weight within each participant, "
                "then P1–P12 receive equal weight. Cohort 95% intervals resample participants. Individual rows are point estimates."),
               ("Rule controls", "Previous weight always predicts the previous label, giving −100 pp on switches. "
                "The schedule lookup predicts the current label from the shared sequence, giving +100 pp. "
                "These controls are available in the Model filter.")))
    return [first, preference, second]


STAGE_ORDER = ("Preparation", "Reach", "Preload", "Loading", "Lift/hold", "Lowering", "Release", "Return")
STAGE_METRICS = ["MSE", "Mean XYZ R²", "R² X", "R² Y", "R² Z"]
STAGE_INITIAL = {"Window rule": "Pure stage", "Participant": "Cohort"}
STAGE_R2_NOTE = (
    "How to read within-stage R².",
    "Each score compares the decoder with the mean wrist position for that participant, stage, and axis in the test set. "
    "When the wrist barely moves, even a small absolute error can produce a strongly negative R². "
    "Use MSE to compare error size on the same targets, and use R² to assess how well the decoder tracks variation within a stage.",
)


def stage_scores(row):
    return tuple(float(row[key]) if row[key] else None for key in ("mse", "r2", "r2_x", "r2_y", "r2_z"))


def stage_decoder(row):
    return row["scope"] if row["architecture"] == "mean" else label(row["architecture"])


def matched_ridge_effects(participant):
    """Use the corrected, verified matched ridge scores for stage-level deltas."""
    groups = defaultdict(list)
    specialists = {(r["policy"], r["participant"], r["test_stage"]): float(r["mse"])
                   for r in participant if r["architecture"] == "ridge" and r["scope"] == "Specialist"
                   and r["train_stage"] == r["test_stage"]}
    for row in participant:
        if row["architecture"] == "ridge" and row["scope"] == "Matched pooled":
            policy, person, stage = (row[key] for key in ("policy", "participant", "test_stage"))
            groups[policy, stage].append((person, specialists[policy, person, stage] - float(row["mse"])))

    for (policy, stage), effects in groups.items():
        values = [delta for _, delta in effects]
        rng = Random(42)
        n = len(values)
        draws = [mean(rng.choices(values, k=n)) for _ in range(10_000)]
        percentiles = quantiles(draws, n=200, method="inclusive")
        low, high = percentiles[4], percentiles[194]  # 2.5th and 97.5th percentiles.
        yield (policy, "Matched pooled ridge", stage, "Cohort", mean(values), low, high, n)
        for person, delta in effects:
            yield (policy, "Matched pooled ridge", stage, person, delta, None, None, 1)


def stage_specialist_views(run, ridge_run, data, rows, view, participant, balanced_effects, balanced_scores):
    specialists = [r for r in participant if r["scope"] == "Specialist"]
    cross = [(r["policy"], r["participant"], stage_decoder(r), r["train_stage"], r["test_stage"],
              *stage_scores(r), 1) for r in specialists]
    cross.extend(("Pure stage", "Cohort", stage_decoder(r), r["train_stage"], r["test_stage"],
                  *stage_scores(r), int(r["n_participants"])) for r in rows(run, "cross_stage_scores.csv"))
    target_stage = defaultdict(list)
    for row in specialists:
        if row["policy"] == "Target stage":
            target_stage[row["train_stage"], row["test_stage"]].append(stage_scores(row))
    for (train, test), scores in target_stage.items():
        means = [mean(finite) if (finite := [x for x in col if x is not None]) else None for col in zip(*scores)]
        cross.append(("Target stage", "Cohort", "Ridge", train, test, *means, len(scores)))

    refs = ["MSE difference vs pooled", "95% lower", "95% upper"] if ridge_run else []
    metric_options = []
    description = "Rows are the specialist’s training stages. Columns are evaluation stages. A dash indicates unavailable scores."
    paired_views = []
    if ridge_run:
        summary = data(ridge_run, "population_summary.json")
        if data(ridge_run, "independent_verification.json")["status"] != "passed":
            raise ValueError("C_5 ridge results must pass independent verification.")

        pooled = {(r["policy"], r["participant"], r["test_stage"]): float(r["mse"])
                  for r in participant if r["architecture"] == "ridge" and r["scope"] == "Pooled"}
        differences = {(r["policy"], r["participant"], stage_decoder(r), r["train_stage"], r["test_stage"]):
                       (float(r["mse"]) - pooled[r["policy"], r["participant"], r["test_stage"]], None, None)
                       for r in specialists if r["architecture"] == "ridge"}
        differences.update({
            (policy, "Cohort", "Ridge", cell["train_stage"], cell["test_stage"]): (cell["mean"], cell["low"], cell["high"])
            for policy, cells in summary["cross_stage"].items() for cell in cells
        })
        cross = [(*row, *differences.get(row[:5], (None, None, None))) for row in cross]
        metric_options = [(5, None, None, None), (11, 0, 12, 13)]
        description += " Select Ridge for specialist-minus-pooled MSE and its cohort intervals. Negative differences favour the specialist."

        comparisons = list(matched_ridge_effects(participant))
        for policy, stages in summary["diagonal"].items():
            for stage, comparators in stages.items():
                for comparator, effect in comparators.items():
                    if comparator != "Matched pooled ridge":
                        comparisons.append((policy, comparator, stage, "Cohort", effect["mean"],
                                            effect["low"], effect["high"], effect["n"]))
        comparisons.extend((r["policy"], r["comparator"], r["stage"], r["participant"], float(r["delta"]), None, None, 1)
                           for r in rows(ridge_run, "paired_effects.csv") if r["comparator"] != "Matched pooled ridge")
        paired_views.append(view("Ridge same-stage paired effects",
            ["Window rule", "Reference", "Stage", "Participant", "Specialist minus reference MSE",
             "95% lower", "95% upper", "Participants"], comparisons, [0, 3, 1, 2],
            default_chart(2, 4, 1, 5, 6), 0,
            "Each specialist and reference are scored on identical test targets. Negative differences favour the specialist. "
            "The cohort intervals resample participants. Matched effects use the corrected sample-matched fits.",
            STAGE_ORDER, initial=STAGE_INITIAL, selectors=(0, 3)))

    cohort_effects = defaultdict(dict)
    for row in balanced_effects:
        cohort_effects[row["architecture"], row["reference"]][row["metric"]] = row

    paired = []
    for (architecture, reference), effects in cohort_effects.items():
        decoder = label(architecture)
        paired.append(("Cohort", decoder, reference,
                       *(effects[m][k] for m in ("mse", "r2") for k in ("delta", "lower", "upper")),
                       effects["mse"]["n"]))
        reference_arch = "mean" if reference == "Stage mean" else architecture
        for person, scope, arch in balanced_scores:
            if scope != "Specialist" or arch != architecture or person == "Cohort":
                continue
            specialist = balanced_scores[person, scope, arch]
            control = balanced_scores[person, reference, reference_arch]
            mse = specialist[0] - control[0]
            r2 = specialist[1] - control[1] if specialist[1] is not None and control[1] is not None else None
            paired.append((person, decoder, reference, mse, None, None, r2, None, None, 1))
    return [
        view("Train stage × evaluation stage",
             ["Window rule", "Participant", "Decoder", "Train stage", "Evaluation stage",
              *STAGE_METRICS, "Participants", *refs], cross, [0, 1, 2, 3, 4],
             default_chart(4, 5), description=description, order=STAGE_ORDER,
             initial={**STAGE_INITIAL, "Decoder": "Ridge"}, selectors=(0, 1, 2),
             metrics=metric_options, matrix_row=3, table_note=STAGE_R2_NOTE),
        view("Balanced paired effects", ["Participant", "Decoder", "Reference", "MSE difference",
             "MSE 95% lower", "MSE 95% upper", "Mean XYZ R² difference", "R² 95% lower",
             "R² 95% upper", "Participants"], paired, [0, 1, 2],
             default_chart(1, 3, 2, 4, 5, connect=False), 0,
             "Pure-stage specialist minus reference on the common stages. Negative MSE differences favour the specialist. "
             "The 95% bootstrap intervals apply to the cohort.",
             initial={"Participant": "Cohort"}, selectors=(0,), table_note=STAGE_R2_NOTE),
        *paired_views,
    ]


def stage_comparison_rows(participant, balanced_scores):
    scopes = {"Specialist": "Specialist", "Pooled": "Full pooled", "Stage mean": "Training-stage mean"}
    architectures = ("ridge", "cnn_elu", "eegnet_regression", "cnn_bilstm")
    comparison = []
    for (person, scope, architecture), scores in balanced_scores.items():
        if scope == "Specialist":
            for reference, name in scopes.items():
                ref_arch = "mean" if reference == "Stage mean" else architecture
                values = balanced_scores[person, reference, ref_arch]
                comparison.append((person, "All common stages", label(architecture), name, *values,
                                   12 if person == "Cohort" else 1))

    diagonal = {(r["participant"], r["test_stage"], r["architecture"], r["scope"]): r
                for r in participant if r["policy"] == "Pure stage" and
                (r["scope"] == "Pooled" or r["train_stage"] == r["test_stage"])}
    for stage in STAGE_ORDER:
        support = [{p for p, s, arch, scope in diagonal if s == stage and arch == model and scope == "Specialist"}
                   for model in architectures]
        shared = set.intersection(*support)
        if not shared:
            continue
        for model in architectures:
            for reference, name in scopes.items():
                ref_arch = "mean" if reference == "Stage mean" else model
                group = []
                for person in sorted(shared):
                    values = stage_scores(diagonal[person, stage, ref_arch, reference])
                    comparison.append((person, stage, label(model), name, *values, 1))
                    group.append(values)
                means = tuple(mean(defined) if (defined := [x for x in column if x is not None]) else None
                              for column in zip(*group))
                comparison.append(("Cohort", stage, label(model), name, *means, len(shared)))
    return comparison


def stage_model_reports(run, ridge_run, data, rows, view, study, source):
    result = data(run, "summary.json")
    if result["status"] != "verified":
        raise ValueError("C_5 architecture results must pass verification.")
    stages = ", ".join(result["common_stages"])
    participant = rows(run, "participant_scores.csv")
    cohort = rows(run, "stage_scores.csv")
    # Each individual score averages the same pure-stage test stages as the cohort.
    balanced_scores = {("Cohort", r["scope"], r["architecture"]): stage_scores(r)
                       for r in rows(run, "balanced_scores.csv")}
    by_person = defaultdict(list)
    for r in participant:
        if (r["policy"] == "Pure stage" and r["test_stage"] in result["common_stages"]
                and (r["scope"] in ("Pooled", "Pooled mean") or r["train_stage"] == r["test_stage"])):
            by_person[r["participant"], r["scope"], r["architecture"]].append(stage_scores(r))
    for key, scores in by_person.items():
        if len(scores) != len(result["common_stages"]):
            raise ValueError(f"C_5 balanced stage coverage differs for {key}.")
        balanced_scores[key] = tuple(mean(column) if None not in column else None for column in zip(*scores))

    comparisons = stage_comparison_rows(participant, balanced_scores)
    summary = view("Held-out MSE comparison",
                   ["Participant", "Stage", "Decoder", "Fit", *STAGE_METRICS, "Participants"],
                   comparisons, [0, 1, 2], default_chart(2, 4, 3, connect=False),
                   description="Compare the specialist, full pooled decoder and training-stage mean on the same targets "
                               "within the selected stage. Pure-stage windows use a 256 ms EEG history and 2 ms lead. "
                               "Cohort comparisons use shared participant support across the four architectures. "
                               "All common stages gives the original balanced summary.",
                   initial={"Participant": "Cohort", "Stage": "Reach"}, selectors=(0, 1), table_note=STAGE_R2_NOTE)
    studies = []
    for scope, title, baseline in (("Specialist", "Stage-specific decoders", "Stage mean"),
                                   ("Pooled", "Full pooled decoders", "Pooled mean"),
                                   ("Matched pooled", "Sample-matched pooled controls", None)):
        scopes = {scope, baseline}
        balanced = [(person, fit if arch == "mean" else label(arch), *scores)
                    for (person, fit, arch), scores in balanced_scores.items() if fit in scopes]
        by_stage = [(r["policy"], "Cohort", stage_decoder(r), r["stage"], *stage_scores(r), int(r["n_participants"]))
                    for r in cohort if r["scope"] in scopes]
        by_stage.extend((r["policy"], r["participant"], stage_decoder(r), r["test_stage"], *stage_scores(r), 1)
                        for r in participant if r["scope"] in scopes and
                        (r["scope"] in ("Pooled", "Pooled mean") or r["train_stage"] == r["test_stage"]))
        views = [
            view("Balanced model scores", ["Participant", "Decoder", *STAGE_METRICS], balanced, [0, 1],
                 default_chart(1, 2), description=f"Pure-stage scores on the common stages: {stages}.",
                 initial={"Participant": "Cohort"}, selectors=(0,), table_note=STAGE_R2_NOTE),
            view("Scores by evaluation stage", ["Window rule", "Participant", "Decoder", "Stage", *STAGE_METRICS, "Participants"],
                 by_stage, [0, 1, 2, 3], default_chart(3, 4, 2),
                 description="Cohort scores use the available participants for each stage.",
                 order=STAGE_ORDER, initial=STAGE_INITIAL, selectors=(0, 1), table_note=STAGE_R2_NOTE),
        ]
        links = [source(run), source(run, "PROTOCOL.md", "Protocol")]
        terms = ()
        if scope == "Specialist":
            views.insert(0, summary)
            views.extend(stage_specialist_views(run, ridge_run, data, rows, view, participant, result["paired"], balanced_scores))
            if ridge_run:
                links.append(source(ridge_run, caption="Original ridge sensitivity report"))
            terms = (
                ("Window timing", "Every prediction uses a 256 ms EEG window. Its final sample is 2 ms before the wrist-position target."),
                ("Pure stage", "The whole EEG window and the target must fall within the same event-defined stage. All four decoders use this rule for the main comparison."),
                ("Target stage", "The target time determines the stage. For example, a target 100 ms into loading qualifies as loading even though part of its EEG window precedes loading. Pure stage excludes this window. The Target stage sensitivity analysis uses Ridge."),
                ("Balanced score", "Within each participant and stage, trials get equal weight, and windows within a trial share that trial’s weight. The cohort score averages the common stages within each participant, then averages P1–P12 equally."),
                ("MSE", "Mean squared position error in training-standardized coordinates. Lower values are better."),
                ("Stage mean", "A constant prediction equal to the average training wrist position for that stage."),
            )
        descriptions = {
            "Specialist": "Each specialist is trained on one movement stage.",
            "Pooled": "Each pooled decoder is trained across all eligible stages and scored separately on each evaluation stage.",
            "Matched pooled": "Each control is trained across stages and matches the specialist’s training-window counts within each recording series, weight and surface combination.",
        }
        studies.append(study(f"C_5 · {title}", descriptions[scope], links, views, terms=terms))
    return studies


def stage_motion_report(run, data, rows, view, study, source):
    if data(run, "summary.json")["status"] != "verified" or data(run, "independent_verification.json")["status"] != "passed":
        raise ValueError("C_5 stage/speed results require independent verification.")
    records, means = [], []
    for row in rows(run, "comparison_scores.csv"):
        prefix = (row["participant"], row["stage"], row["speed_bin"])
        counts = tuple(int(row[k]) for k in ("participants", "train_windows", "train_trials", "test_windows", "test_trials"))
        scores = tuple(float(row[k]) if row[k] != "" else None for k in ("mse", "r2", "r2_x", "r2_y", "r2_z"))
        if row["scope"] in ("Specialist", "Pooled"):
            fit = "Specialist" if row["scope"] == "Specialist" else "Full pooled"
            records.append((*prefix, label(row["architecture"]), fit, scores[0], counts[0], *scores[1:], *counts[1:]))
        elif row["scope"] == "Stage/bin training mean":
            for model in ("ridge", "cnn_elu", "eegnet_regression", "cnn_bilstm"):
                records.append((*prefix, label(model), "Stage/bin training mean", scores[0], counts[0], *scores[1:], *counts[1:]))
        if row["architecture"] == "mean":
            means.append((*prefix, row["scope"], scores[0], counts[0], *scores[1:], *counts[1:]))
    headers = ["Participant", "Stage", "Speed bin", "Decoder", "Fit", "MSE", "Participants", *STAGE_METRICS[1:],
               "Training windows in stage/bin", "Training trials in stage/bin", "Test windows", "Test trials"]
    initial = {"Participant": "Cohort", "Stage": "Reach", "Decoder": "Ridge", "Speed bin": "Fast"}
    motion_note = ("How to read stage/bin R².",
                   STAGE_R2_NOTE[1].replace("stage, and axis", "stage, speed bin, and axis")
                                   .replace("within a stage.", "within a stage and speed bin."))
    views = [
        view("Speed bins within a stage", headers, records, [0, 1, 3, 2, 4], default_chart(2, 5, 4, connect=False),
             description="Compare fresh specialist and pooled fits with a mean trained in each stage/bin. "
                         "Each cohort cell uses the same participants and test targets across all architectures. "
                         "Participant support can differ between bins; counts appear beside MSE.",
             order=("Slow", "Middle", "Fast"), initial={k:v for k,v in initial.items() if k != "Speed bin"},
             selectors=(0, 1, 3), table_note=motion_note),
        view("Models within a speed bin", headers, records, [0, 1, 2, 3, 4], default_chart(3, 5, 4, connect=False),
             initial={k:v for k,v in initial.items() if k != "Decoder"}, selectors=(0, 1, 2), table_note=motion_note),
        view("Mean baseline controls",
             ["Participant", "Stage", "Speed bin", "Baseline", "MSE", "Participants", *STAGE_METRICS[1:], *headers[11:]],
             means, [0, 1, 2, 3], default_chart(2, 4, 3, connect=False), order=("Slow", "Middle", "Fast"),
             initial={k:v for k,v in initial.items() if k != "Speed bin"}, selectors=(0, 1), table_note=motion_note),
    ]
    coverage = [(r["participant"], r["stage"], r["speed_bin"], r["supported"],
                 *(int(r[k]) for k in ("train_windows", "train_trials", "test_windows", "test_trials")),
                 float(r["cutoff_slow"]), float(r["cutoff_fast"])) for r in rows(run, "coverage.csv")]
    views.append(view("Speed-bin coverage", ["Participant", "Stage", "Speed bin", "Supported",
                      "Training windows", "Training trials", "Test windows", "Test trials",
                      "Slow/middle cutoff (units/s)", "Middle/fast cutoff (units/s)"], coverage, [0, 1, 2, 3],
                      initial={"Stage": "Reach"}, selectors=(1,),
                      description="A scored cell requires a fitted specialist, a training sample for its conditional mean, "
                                  "and at least five held-out trials. All candidate cells are listed, including sparse bins."))
    return study("C_5 · Stage and speed-bin comparisons",
        "Compare specialist, pooled and training-mean predictions within each movement stage and observed-speed bin.",
        [source(run), source(run, "PROTOCOL.md", "Protocol"), source(run, "independent_verification.json", "Verification")],
        views,
        limits="These are fresh seeded fits. Archived-score differences are recorded in the detailed report. "
               "Observed speed and event stages define retrospective evaluation groups.",
        terms=(
            ("Three speed bins", "Slow, Middle and Fast use each participant’s training-speed tertiles. "
             "The same boundaries apply across stages and to held-out samples. Slow describes relative speed. "
             "A stage can occupy only one or two bins; the coverage view shows sparse or unavailable cells."),
            ("Speed estimate", "The norm of observed X/Y/Z wrist velocity in reduced-coordinate units per second, smoothed separately within each recording series "
             "with the existing 41-sample cubic derivative. The centered estimate uses 40 ms of future kinematics."),
            ("Stage/bin training mean", "A separate constant X/Y/Z position mean fitted from training windows in the same stage and speed bin."),
            ("Mean controls", "Stage training mean averages training windows in that stage. Pooled/bin training mean averages training windows in that speed bin across stages."),
            ("Weights and support", "Windows share each trial’s weight. Trials and then participants are weighted equally within each stage/bin. "
             "Participant and trial counts are shown beside every score."),
        ))


def default_chart(category,value,series=None,low=None,high=None,context_only=(),connect=True):
    return dict(category=category,value=value,series=series,low=low,high=high,contextOnly=context_only,
                **({} if connect else {"connect": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.source / "outputs" / "reports"
    output.mkdir(parents=True,exist_ok=True)
    template = Path(__file__).with_name("web_report.html").read_text(encoding="utf-8")
    template = template.replace("<!--EXPLORER_SCRIPT-->", Path(__file__).with_name("web_motion_explorer.js").read_text(encoding="utf-8"))
    categories = []
    for slug, title, summary in CAT:
        links = []
        for caption, target in zip(("Detailed findings", "Protocol", "Results data"), HOMEPAGE_EVIDENCE[slug]):
            if target is not None:
                if not (args.source / target).is_file():
                    raise ValueError(f"Missing homepage link target: {target}")
                links.append((caption, GITHUB + target))
        categories.append(dict(slug=slug,title=title,summary=summary,links=links))
    def emit(path, text, payload):
        encoded = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
        path.parent.mkdir(parents=True,exist_ok=True)
        rendered = template.replace("<!--TITLE-->",html.escape(text)).replace("<!--DATA-->",encoded)
        path.write_text(rendered,encoding="utf-8")
    reports = build_data(args.source)
    assert len(categories) == len(reports)
    for cat, studies in zip(categories,reports):
        payload = dict(categories=categories,category=cat,studies=studies,resources=RESOURCES)
        if cat["slug"] in ("stage-decoding", "decoder-error-dynamics"):
            payload["studies"], traces = split_report_tabs(studies, cat["slug"])
            payload["tabbed"] = True
            payload["parent"] = dict(slug="movement-stages",title="Movement analysis")
            if traces is not None:
                payload["traceData"] = traces
            sibling = "decoder-error-dynamics" if cat["slug"] == "stage-decoding" else "stage-decoding"
            payload["related"] = [item for item in categories if item["slug"] == sibling]
        emit(output / cat["slug"] / "index.html",cat["title"],payload)
    legacy = dict(slug="movement-stages",title="Movement decoding and error analysis",
                  summary="Compare stage-specific decoders or explore movement dynamics and prediction errors.",links=[],grouped=True)
    emit(output / "movement-stages" / "index.html", legacy["title"],
         dict(categories=categories,category=legacy,resources=RESOURCES,
              landing=[item for item in categories if item["slug"] in ("stage-decoding","decoder-error-dynamics")]))
    home_categories = []
    for category in categories:
        if category["slug"] == "stage-decoding":
            home_categories.append(legacy)
        elif category["slug"] != "decoder-error-dynamics":
            home_categories.append(category)
    emit(output / "index.html","EEG-to-Kinematics · Interactive results",dict(categories=home_categories,resources=RESOURCES))
    print(f"Generated {len(categories)} reports, a legacy navigation page and one index in {output}")


if __name__ == "__main__":
    main()
