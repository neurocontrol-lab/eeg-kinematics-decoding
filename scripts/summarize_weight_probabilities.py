"""Publish aggregate C_10 switch-label probabilities from saved predictions."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def summarize(run):
    source = run / "heldout_predictions.csv"
    groups = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            current, previous = int(row["current"]), int(row["previous"])
            if current == previous:
                continue
            probabilities = np.array([float(row[k]) for k in ("p165", "p330", "p660")])
            assert np.all((probabilities >= 0) & (probabilities <= 1))
            assert np.isclose(probabilities.sum(), 1, atol=1e-6)
            remaining = ({0, 1, 2} - {current, previous}).pop()
            values = probabilities[[current, previous, remaining]]
            groups[row["model"], row["stage"], row["participant"]].append((previous, current, values))
    original = json.loads((run / "summary.json").read_text(encoding="utf-8"))["models"]
    samples = np.random.default_rng(42).integers(0, 12, size=(10000, 12))
    records = []
    checks = 0
    for model, result in original.items():
        for stage, saved in result["stages"].items():
            estimates, counts = [], []
            for person in (f"P{i}" for i in range(1, 13)):
                trials = groups[model, stage, person]
                transitions = defaultdict(list)
                for previous, current, values in trials:
                    transitions[previous, current].append(values)
                assert len(transitions) == 6
                point = np.mean([np.mean(values, axis=0) for values in transitions.values()], axis=0)
                assert np.isclose(point.sum(), 1, atol=1e-6)
                estimates.append(point)
                counts.append(len(trials))
                records.append(dict(participant=person, model=model, stage=stage,
                                    current=[float(point[0]), None, None],
                                    previous=[float(point[1]), None, None],
                                    remaining=[float(point[2]), None, None], trials=len(trials)))
            assert sum(counts) == 275
            estimates = np.array(estimates)
            difference = estimates[:, 0] - estimates[:, 1]
            margin = [float(difference.mean()), *np.quantile(difference[samples].mean(axis=1), [.025, .975]).tolist()]
            np.testing.assert_allclose(margin, saved["actual_minus_previous"], atol=1e-12, rtol=1e-12)
            checks += 1
            record = dict(participant="Cohort (P1–P12)", model=model, stage=stage, trials=sum(counts))
            for index, key in enumerate(("current", "previous", "remaining")):
                values = estimates[:, index]
                record[key] = [float(values.mean()), *np.quantile(values[samples].mean(axis=1), [.025, .975]).tolist()]
            records.append(record)
    output = dict(rows=records, verification=dict(status="passed", matched_archived_preference_intervals=checks,
                  prediction_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  weighting="Six directed transitions equally within participant; twelve participants equally in cohort",
                  uncertainty="10000 participant bootstrap samples; numpy default_rng seed 42"))
    (run / "report_probability_summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(run.name, len(records), "aggregate rows;", checks, "archived preference intervals matched")


if __name__ == "__main__":
    for name in ("c10-stage-weight-20261114", "c10-stage-weight-full-stage-20261114"):
        summarize(ROOT / "outputs" / name)
