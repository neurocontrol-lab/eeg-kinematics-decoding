"""Independently rebuild the stage/bin means and trial-balanced scores."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PEOPLE = tuple(f"P{i}" for i in range(1,13))
BINS = ("Slow", "Middle", "Fast")
STAGES = ("Preparation", "Reach", "Preload", "Loading", "Lift/hold", "Lowering", "Release", "Return")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def main(out):
    checked = 0
    for person in PEOPLE:
        with np.load(out/person/"motion_targets.npz") as cache:
            data = {k:cache[k] for k in cache.files}
        train, test = data["train"], data["test"]
        assert np.all(data["series"][train] <= 6) and set(data["series"][test]) == {8,9}
        cuts = np.quantile(data["speed"][train], [1/3,2/3])
        np.testing.assert_array_equal(cuts,data["cutoffs"])
        np.testing.assert_array_equal(np.searchsorted(cuts,data["speed"],side="right"),data["speed_bin"])
        records = read(out/f"{person}-scores.csv")
        predictions = {}
        for row in records:
            stage = STAGES.index(row["stage"])+1
            speed = BINS.index(row["speed_bin"])
            subset = train[(data["stage"][train]==stage)&(data["speed_bin"][train]==speed)]
            selected = np.flatnonzero((data["stage"][test]==stage)&(data["speed_bin"][test]==speed))
            targets = test[selected]
            assert len(subset)>0 and len(np.unique(data["trial"][targets]))>=5
            truth = data["y"][targets].astype(float)
            if row["architecture"] == "mean":
                if row["scope"] == "Stage/bin training mean":
                    fitted = subset
                elif row["scope"] == "Stage training mean":
                    fitted = train[data["stage"][train]==stage]
                else:
                    fitted = train[data["speed_bin"][train]==speed]
                center = data["y"][fitted].mean(axis=0)
                prediction = np.broadcast_to(center,truth.shape)
            else:
                name = row["stage"].replace("/","_") if row["scope"] == "Specialist" else "all"
                stem = f"{row['architecture']}-{row['scope']}-{name}"
                if stem not in predictions:
                    with np.load(out/person/(stem+".npz")) as saved:
                        np.testing.assert_array_equal(saved["test"],test)
                        predictions[stem] = saved["prediction"]
                prediction = predictions[stem][selected]
            trials = data["trial"][targets]
            assert len(targets) == int(row["windows"])
            assert len(np.unique(trials)) == int(row["trials"])
            each = [np.mean((prediction[trials==t].astype(float)-truth[trials==t])**2,axis=0) for t in np.unique(trials)]
            mse = np.mean(each,axis=0)
            np.testing.assert_allclose(mse,[float(row[f"mse_{a}"]) for a in "xyz"],rtol=1e-10,atol=1e-11)
            assert abs(mse.mean()-float(row["mse"]))<1e-10
            center = np.mean([truth[trials==t].mean(axis=0) for t in np.unique(trials)],axis=0)
            variance = np.mean([((truth[trials==t]-center)**2).mean(axis=0) for t in np.unique(trials)],axis=0)
            expected = 1-np.divide(mse,variance,out=np.full(3,np.nan),where=variance>1e-15)
            for i,a in enumerate("xyz"):
                if np.isfinite(expected[i]):
                    assert abs(expected[i]-float(row[f"r2_{a}"]))<1e-7
            checked += 1
    published = read(out/"comparison_scores.csv")
    contributors = defaultdict(list)
    for r in published:
        if r["participant"] != "Cohort":
            contributors[r["stage"],r["speed_bin"],r["architecture"],r["scope"]].append(r)
    support = {}
    for (stage, speed, architecture, scope), group in contributors.items():
        people = frozenset(r["participant"] for r in group)
        assert support.setdefault((stage, speed), people) == people
    for r in published:
        if r["participant"] == "Cohort":
            group = contributors[r["stage"],r["speed_bin"],r["architecture"],r["scope"]]
            assert len(group)==int(r["participants"])
            assert len({x["participant"] for x in group})==len(group)
            for field in ("mse","r2","r2_x","r2_y","r2_z"):
                values = [float(x[field]) for x in group if x[field]!=""]
                if values:
                    assert abs(np.mean(values)-float(r[field]))<1e-8
    summary = json.loads((out/"summary.json").read_text())
    summary["status"]="verified"
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    receipt=dict(status="passed",participants=12,saved_prediction_score_checks=checked,
                 published_rows=len(published),speed_cutoffs="training-only participant tertiles",
                 archived_score_comparison="archived_score_comparison.csv")
    (out/"independent_verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    cohorts = {(r["stage"], r["speed_bin"], r["architecture"], r["scope"]):r
               for r in published if r["participant"] == "Cohort"}
    lines = ["# C_5 — Stage and speed-bin comparisons", "",
             "Fresh within-participant fits across P1–P12. The same four C_5 architectures, "
             "256 ms EEG windows, 2 ms lead, training scalers and fitting settings are used.", "",
             "## Evaluation", "",
             "Slow, Middle and Fast use each participant’s training-speed tertiles across eligible pure-stage targets. "
             "The boundaries apply across stages and to test series 8–9. Observed speed is a retrospective label "
             "using the existing centered 41-sample derivative.", "",
             "Each stage/bin training mean averages only training targets in that stage and bin. "
             "Scores give trials equal weight within participant and participants equal weight within stage/bin. "
             "All architectures and controls use identical held-out targets and matched participant support. "
             "Coverage counts include sparse and unavailable cells.", "",
             "## Cohort MSE by stage and speed bin", "",
             "| Stage | Speed bin | Participants | Decoder | Specialist | Full pooled | Stage/bin mean | Specialist minus mean |",
             "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for stage in STAGES:
        for speed in BINS:
            baseline = cohorts.get((stage,speed,"mean","Stage/bin training mean"))
            if baseline is None:
                continue
            for model in ("ridge","cnn_elu","eegnet_regression","cnn_bilstm"):
                specialist = cohorts[stage,speed,model,"Specialist"]
                pooled = cohorts[stage,speed,model,"Pooled"]
                a,b,c = (float(r["mse"]) for r in (specialist,pooled,baseline))
                lines.append(f"| {stage} | {speed} | {specialist['participants']} | {model} | "
                             f"{a:.4f} | {b:.4f} | {c:.4f} | {a-c:+.4f} |")
    lines += ["", "## Interpretation and provenance", "",
              "MSE is in training-standardized wrist coordinates. R² uses the trial-weighted held-out "
              "mean within each participant, stage, speed bin and axis and is reported in the score tables. "
              "The EEG decoders use EEG history. The event and observed-speed labels supply retrospective groups.", "",
              "The original C_5 archive lacked individual predictions. These results come from new seeded fits. "
              "Numerical differences from archived scores are retained for every fitted model and evaluation stage. "
              "The stage-only interactive view uses the original verified archive. "
              "The speed-bin view uses the independently verified fresh predictions.", "",
              f"Verified {summary['fits']} fitted checkpoints and {checked} participant score rows.", "",
              "[Protocol](PROTOCOL.md) · [Scores](comparison_scores.csv) · [Coverage](coverage.csv) · "
              "[Archive comparison](archived_score_comparison.csv) · [Independent verification](independent_verification.json) · "
              "[Runtime versions](runtime_versions.json)", ""]
    (out/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    status_path = out/"pipeline_status.json"
    temporary = status_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"status":"verified", "completed":list(PEOPLE),
                                    "verified_score_rows":checked},indent=2)+"\n",encoding="utf-8")
    temporary.replace(status_path)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
