"""Replay C_5 decoders and evaluate stage-wise, training-defined speed bins."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

for key, value in {"TF_CPP_MIN_LOG_LEVEL":"2", "TF_FORCE_GPU_ALLOW_GROWTH":"true",
                   "OPENBLAS_NUM_THREADS":"3", "OMP_NUM_THREADS":"3"}.items():
    os.environ.setdefault(key, value)

ROOT = Path.cwd()
REFERENCE = ROOT / "outputs/c5-stage-specific-models-20261114"
sys.path[:0] = [str(REFERENCE), str(ROOT / "experiments/07_timing_alignment")]
import numpy as np
from threadpoolctl import threadpool_limits
import run_architectures as original

ridge = original.ridge
MODELS = ("ridge", *original.MODELS)
BINS = ("Slow", "Middle", "Fast")
PEOPLE = tuple(f"P{i}" for i in range(1, 13))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def score(truth, prediction, trials):
    ids, inverse, counts = np.unique(trials, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(ids) * counts[inverse])
    error = np.average((prediction.astype(float) - truth.astype(float)) ** 2, axis=0, weights=weights)
    center = np.average(truth.astype(float), axis=0, weights=weights)
    variance = np.average((truth - center) ** 2, axis=0, weights=weights)
    r2 = 1 - np.divide(error, variance, out=np.full(3, np.nan), where=variance > 1e-15)
    result = dict(mse=float(error.mean()), r2=float(r2.mean()) if np.isfinite(r2).all() else "",
                  windows=len(truth), trials=len(ids))
    for i, axis in enumerate("xyz"):
        result[f"mse_{axis}"] = float(error[i])
        result[f"r2_{axis}"] = float(r2[i]) if np.isfinite(r2[i]) else ""
    return result


def replay_person(out, person):
    done = out / f"{person}-complete.json"
    if done.exists():
        return
    cache = out / person
    cache.mkdir(exist_ok=True)
    tf = original.tf
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("C_5 CNN replay requires a GPU.")
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    meta = json.loads((ridge.REFERENCE / "results.json").read_text())["participant_results"][person]
    with threadpool_limits(3):
        x, y, series, stage, trial, pure, condition, speed, clocks = ridge.extract(person, meta)
        train = np.flatnonzero(pure & (series <= 6))
        test = np.flatnonzero(pure & (series >= 8))
        cuts = np.quantile(speed[train], [1/3, 2/3])
        if not np.isfinite(cuts).all() or not cuts[0] < cuts[1]:
            raise ValueError(f"Training speed cutoffs are not distinct for {person}.")
        bins = np.searchsorted(cuts, speed, side="right")
        groups = original.evaluation(y, trial, series, stage, pure, "Pure stage")
        fits = [("Pooled", "", train)]
        for code, name in enumerate(ridge.STAGES, 1):
            subset = train[stage[train] == code]
            if len(subset) >= ridge.MIN_TRAIN_WINDOWS and len(np.unique(trial[subset])) >= ridge.MIN_TRAIN_TRIALS:
                fits.append(("Specialist", name, subset))
        data_file = cache / "motion_targets.npz"
        save_arrays(data_file, y=y, stage=stage, trial=trial, series=series, speed=speed,
                    speed_bin=bins, cutoffs=cuts, train=train, test=test)
        write_json(cache / "alignment.json", clocks)
        alpha = float(meta["gaps"]["1"]["ridge"]["selected_alpha"])
        references = read_csv(REFERENCE / "participant_scores.csv")
        lookup = {(r["architecture"], r["scope"], r["train_stage"], r["test_stage"]): r
                  for r in references if r["participant"] == person and r["policy"] == "Pure stage"}
        predictions, replay_checks = {}, []
        for model in MODELS:
            trainer = original.GpuFit(model) if model != "ridge" else None
            for scope, name, subset in fits:
                stem = f"{model}-{scope}-{name.replace('/', '_') or 'all'}"
                destination = cache / (stem + ".npz")
                if destination.exists():
                    with np.load(destination) as saved:
                        pred = saved["prediction"]
                        np.testing.assert_array_equal(saved["test"], test)
                elif model == "ridge":
                    fit = ridge.Ridge(alpha=alpha, solver="lsqr", tol=1e-3, max_iter=300)
                    fit.fit(x[subset], y[subset])
                    assert max(fit.n_iter_) < 300
                    pred = fit.predict(x[test])
                    save_arrays(destination, prediction=pred, test=test, coefficients=fit.coef_, intercept=fit.intercept_)
                else:
                    with tf.device("/GPU:0"):
                        pred, _ = trainer.predict(x.reshape(-1, 128, 32), y, subset, test)
                    trainer.model.save(cache / (stem + ".keras"))
                    save_arrays(destination, prediction=pred, test=test)
                for evaluated, group in groups.items():
                    positions = np.searchsorted(test, group[0])
                    residual = pred[positions].astype(float) - group[1]
                    error = np.average(residual ** 2, weights=group[2], axis=0)
                    expected = lookup[model, scope, name, evaluated]
                    old = np.array([float(expected[f"mse_{axis}"]) for axis in "xyz"])
                    replay_checks.append(dict(participant=person, architecture=model, scope=scope,
                                              train_stage=name, test_stage=evaluated,
                                              maximum_axis_difference=float(np.max(np.abs(error-old))),
                                              archived_mse=float(old.mean()), refit_mse=float(error.mean()),
                                              archived_score_match=bool(np.allclose(error, old, rtol=5e-4, atol=1e-6))))
                predictions[model, scope, name] = pred
                print("FIT_COMPLETE", person, model, scope, name or "all", flush=True)

        scores, coverage = [], []
        test_stages = stage[test]
        test_bins = bins[test]
        for code, name in enumerate(ridge.STAGES, 1):
            stage_train = train[stage[train] == code]
            if ("Specialist", name) not in {(scope, fitted) for scope, fitted, _ in fits} or name not in groups:
                continue
            for number, bin_name in enumerate(BINS):
                trained = stage_train[bins[stage_train] == number]
                selected = np.flatnonzero((test_stages == code) & (test_bins == number))
                test_trials = len(np.unique(trial[test[selected]]))
                supported = len(trained) > 0 and test_trials >= ridge.MIN_TEST_TRIALS
                coverage.append(dict(participant=person, stage=name, speed_bin=bin_name,
                                     train_windows=len(trained), train_trials=len(np.unique(trial[trained])),
                                     test_windows=len(selected), test_trials=test_trials, supported=supported,
                                     cutoff_slow=float(cuts[0]), cutoff_fast=float(cuts[1])))
                if not supported:
                    continue
                truth, ids = y[test[selected]], trial[test[selected]]
                means = {
                    "Stage/bin training mean": y[trained].mean(axis=0),
                    "Stage training mean": y[stage_train].mean(axis=0),
                    "Pooled/bin training mean": y[train[bins[train] == number]].mean(axis=0),
                }
                for model in MODELS:
                    for scope, fitted in (("Specialist", name), ("Pooled", "")):
                        pred = predictions[model, scope, fitted][selected]
                        scores.append(dict(participant=person, stage=name, speed_bin=bin_name,
                                           architecture=model, scope=scope, **score(truth, pred, ids)))
                for scope, center in means.items():
                    scores.append(dict(participant=person, stage=name, speed_bin=bin_name,
                                       architecture="mean", scope=scope, **score(truth, center, ids)))
                save_arrays(cache / f"mean-{name.replace('/', '_')}-{number}.npz",
                            mean=means["Stage/bin training mean"], train=trained, test=test[selected])
        ridge.write_csv(out / f"{person}-scores.csv", scores)
        ridge.write_csv(out / f"{person}-coverage.csv", coverage)
        ridge.write_csv(out / f"{person}-replay.csv", replay_checks)
        write_json(done, dict(participant=person, status="passed", fits=len(fits)*len(MODELS),
                              scores=len(scores), replay_checks=len(replay_checks),
                              cutoff_slow=float(cuts[0]), cutoff_fast=float(cuts[1])))
        print("PARTICIPANT_COMPLETE", person, len(scores), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--participant", choices=PEOPLE)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("w") as lock:
        if args.participant:
            with threadpool_limits(3):
                replay_person(out, args.participant)
            return
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for person in PEOPLE:
            write_json(out / "pipeline_status.json", dict(status="running", participant=person,
                       completed=[p for p in PEOPLE if (out/f"{p}-complete.json").exists()],
                       checked_at=datetime.now(timezone.utc).isoformat()))
            result = subprocess.run([sys.executable, __file__, str(out), "--participant", person], cwd=ROOT)
            if result.returncode:
                write_json(out / "pipeline_status.json", dict(status="failed", participant=person, returncode=result.returncode))
                raise SystemExit(result.returncode)
        write_json(out / "pipeline_status.json", dict(status="fitted", completed=list(PEOPLE)))


if __name__ == "__main__":
    main()
