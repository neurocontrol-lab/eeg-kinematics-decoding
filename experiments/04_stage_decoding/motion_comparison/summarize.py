"""Summarize verified C_5 speed-bin refits with equal participant weights."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

MODELS = ("ridge", "cnn_elu", "eegnet_regression", "cnn_bilstm")
PEOPLE = tuple(f"P{i}" for i in range(1, 13))
METRICS = ("mse", "r2", "mse_x", "r2_x", "mse_y", "r2_y", "mse_z", "r2_z")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(out):
    all_scores, all_coverage, all_replays = [], [], []
    for person in PEOPLE:
        complete = json.loads((out/f"{person}-complete.json").read_text())
        assert complete["status"] == "passed"
        all_scores.extend(read(out/f"{person}-scores.csv"))
        all_coverage.extend(read(out/f"{person}-coverage.csv"))
        all_replays.extend(read(out/f"{person}-replay.csv"))
    lookup = {(r["participant"], r["stage"], r["speed_bin"], r["architecture"], r["scope"]): r
              for r in all_scores}
    assert len(lookup) == len(all_scores)
    coverage = {(r["participant"], r["stage"], r["speed_bin"]): r for r in all_coverage}
    scopes = [*( (model, scope) for model in MODELS for scope in ("Specialist", "Pooled")),
              *( ("mean", scope) for scope in ("Stage/bin training mean", "Stage training mean", "Pooled/bin training mean"))]
    groups = defaultdict(set)
    for key in coverage:
        person, stage, speed = key
        if all((*key, model, scope) in lookup for model, scope in scopes):
            groups[stage, speed].add(person)
    cohort, detailed = [], []
    for (stage, speed), people in groups.items():
        for architecture, scope in scopes:
            selected = [lookup[p, stage, speed, architecture, scope] for p in sorted(people)]
            row = dict(participant="Cohort", stage=stage, speed_bin=speed, architecture=architecture,
                       scope=scope, participants=len(people))
            for metric in METRICS:
                finite = [float(r[metric]) for r in selected if r[metric] != ""]
                row[metric] = mean(finite) if finite else ""
            for key in ("train_windows", "train_trials", "test_windows", "test_trials"):
                row[key] = sum(int(coverage[p, stage, speed][key]) for p in people)
            cohort.append(row)
            for p in sorted(people):
                source = lookup[p, stage, speed, architecture, scope]
                individual = dict(participant=p, stage=stage, speed_bin=speed, architecture=architecture,
                                  scope=scope, participants=1)
                individual.update({metric: float(source[metric]) if source[metric] != "" else "" for metric in METRICS})
                individual.update({key: int(coverage[p, stage, speed][key]) for key in ("train_windows", "train_trials", "test_windows", "test_trials")})
                detailed.append(individual)
    write(out/"comparison_scores.csv", cohort+detailed)
    write(out/"coverage.csv", all_coverage)
    write(out/"archived_score_comparison.csv", all_replays)
    summary = dict(status="pending_verification", participants=12, cohorts=len(groups), metric_rows=len(cohort+detailed),
                   fits=sum(json.loads((out/f"{p}-complete.json").read_text())["fits"] for p in PEOPLE),
                   archived_score_matches=sum(r["archived_score_match"]=="True" for r in all_replays),
                   archived_score_checks=len(all_replays),
                   maximum_archived_axis_difference=max(float(r["maximum_axis_difference"]) for r in all_replays))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    print(json.dumps(aggregate(parser.parse_args().output), indent=2))
