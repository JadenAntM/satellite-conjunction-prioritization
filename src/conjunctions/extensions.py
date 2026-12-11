"""Final-report model extensions on the fixed outer folds of a completed grouped run.

Five separately recorded experiments, each reusing the same matched events, related groups and
outer folds as the main run, so every score is directly paired with the main-run scores:

- weighted: class-balanced versions of every family for information sets B and D at all cutoffs
  (weighted cross-entropy for Logistic Regression and HGB, weighted Gini impurity for the forest).
- ablation: snapshot feature-group ablations for Random Forest at the primary cutoff, both
  dropping one group from B and using one group alone.
- tuning: nested hyperparameter selection. Each outer training fold is split into three inner
  grouped folds; a small fixed grid is scored by inner out-of-fold AP and the winner is refit on
  the whole outer training fold. Outer labels never influence the selection.
- ensemble: predeclared soft-voting ensembles computed from the saved main-run probabilities
  (no refitting): the mean of all three families, and the mean of the two tree ensembles.
- oversampling: duplicate complete positive events inside each training fold to a fixed 10%
  positive rate, then evaluate unchanged held-out events at the primary cutoff.
"""

from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .archive import sha256
from .features import feature_columns, snapshot_groups
from .metrics import paired_bootstrap, score_metrics
from .models import make_model

PARTS = ("weighted", "ablation", "tuning", "ensemble", "oversampling")
FAMILIES = ("logistic", "random_forest", "hgb")
GRIDS = {
    "logistic": {"C": [.01, .1, 1, 10]},
    "random_forest": {"max_depth": [6, 8, 12], "min_samples_leaf": [5, 10, 20]},
    "hgb": {"learning_rate": [.05, .1], "max_iter": [150, 300], "max_leaf_nodes": [7, 15, 31]},
}
INNER_SEED = 20261135
KEYS = ["event_id", "evaluation_group", "mission_id", "label", "fold", "latest__risk"]


def fit_scores(train, test, family, information="B", **options):
    if train.label.nunique() != 2:
        raise ValueError("Training fold lacks both classes")
    estimator = make_model(family, information, **options)
    with threadpool_limits(limits=2):
        estimator.fit(train, train.label)
        return estimator.predict_proba(test)[:, 1]


def grid(family):
    names = list(GRIDS[family])
    return [dict(zip(names, values)) for values in product(*(GRIDS[family][n] for n in names))]


def select_params(train, family, information, seed):
    """Pick hyperparameters by pooled inner out-of-fold AP within one outer training fold."""
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(
        train, train.label, train.evaluation_group))
    for tr, te in inner:
        if set(train.evaluation_group.iloc[tr]) & set(train.evaluation_group.iloc[te]):
            raise RuntimeError("Inner tuning groups overlap")
    candidates, rows = grid(family), []
    for params in candidates:
        scores = np.full(len(train), np.nan)
        for tr, te in inner:
            scores[te] = fit_scores(train.iloc[tr], train.iloc[te], family, information, params=params)
        rows.append({**params, "inner_ap": average_precision_score(train.label, scores)})
    table = pd.DataFrame(rows)
    # First best in grid order; parameters are taken from the grid so integer settings stay integers.
    return dict(candidates[int(np.argmax(table.inner_ap.to_numpy()))]), table


def _outer(events, folds):
    for fold in range(folds):
        train = events[events.fold != fold].reset_index(drop=True)
        test = events[events.fold == fold].reset_index(drop=True)
        if set(train.evaluation_group) & set(test.evaluation_group):
            raise RuntimeError("Related groups cross the evaluation boundary")
        yield fold, train, test


def run_weighted(cohorts, config):
    parts = []
    for cutoff, events in cohorts.items():
        for fold, train, test in _outer(events, config["folds"]):
            part = test[KEYS].assign(cutoff=cutoff)
            for information, family in product(("B", "D"), FAMILIES):
                part[f"{information}_{family}_balanced"] = fit_scores(train, test, family, information, balanced=True)
            parts.append(part)
            print(f"weighted: cutoff={cutoff} fold={fold}", flush=True)
    return pd.concat(parts)


def run_ablation(cohorts, config):
    events = cohorts[config["primary_cutoff"]]
    groups = snapshot_groups()
    snapshot = feature_columns("B")
    parts = []
    for fold, train, test in _outer(events, config["folds"]):
        part = test[KEYS].assign(cutoff=config["primary_cutoff"])
        for name, columns in groups.items():
            slug = re.sub(r"[^a-z]+", "_", name.lower()).strip("_")
            part[f"B_minus_{slug}"] = fit_scores(train, test, "random_forest",
                                                 columns=[c for c in snapshot if c not in columns])
            part[f"only_{slug}"] = fit_scores(train, test, "random_forest", columns=columns)
        parts.append(part)
        print(f"ablation: fold={fold}", flush=True)
    return pd.concat(parts)


def oversample_training(train, seed, positive_rate=.10):
    """Duplicate training positives to a fixed target rate, preserving original CDM rows."""
    if not 0 < positive_rate < 1 or set(train.label.unique()) != {0, 1}:
        raise ValueError("Oversampling needs both classes and a target rate in (0, 1)")
    positives = train[train.label == 1]
    negatives = int((train.label == 0).sum())
    target = int(np.ceil(negatives * positive_rate / (1 - positive_rate)))
    extra = max(0, target - len(positives))
    duplicated = positives.sample(n=extra, replace=True, random_state=seed)
    return pd.concat([train, duplicated], ignore_index=True)


def run_oversampling(cohorts, config):
    events = cohorts[config["primary_cutoff"]]
    parts, audit = [], []
    for fold, train, test in _outer(events, config["folds"]):
        sampled = oversample_training(train, seed=20261209 + fold)
        if set(sampled.event_id) & set(test.event_id):
            raise RuntimeError("Oversampling crossed the outer evaluation boundary")
        part = test[KEYS].assign(cutoff=config["primary_cutoff"])
        for information, family in product(("B", "D"), ("random_forest", "hgb")):
            part[f"{information}_{family}_oversampled"] = fit_scores(sampled, test, family, information)
        audit.append({"fold": fold, "original_training_n": len(train),
                      "original_training_positive": int(train.label.sum()),
                      "resampled_training_n": len(sampled), "resampled_training_positive": int(sampled.label.sum()),
                      "unique_training_events": int(sampled.event_id.nunique()),
                      "evaluation_n": len(test), "evaluation_positive": int(test.label.sum()),
                      "target_positive_rate": .10, "seed": 20261209 + fold})
        parts.append(part)
        print(f"oversampling: fold={fold}", flush=True)
    return pd.concat(parts), pd.DataFrame(audit)


def run_tuning(cohorts, config):
    events = cohorts[config["primary_cutoff"]]
    parts, selected, grids = [], [], []
    for fold, train, test in _outer(events, config["folds"]):
        part = test[KEYS].assign(cutoff=config["primary_cutoff"])
        for information, family in product(("B", "D"), FAMILIES):
            params, table = select_params(train, family, information, INNER_SEED + fold)
            part[f"{information}_{family}_tuned"] = fit_scores(train, test, family, information, params=params)
            selected.append({"fold": fold, "information": information, "family": family, **params,
                             "inner_ap": table.inner_ap.max()})
            grids.append(table.assign(fold=fold, information=information, family=family))
            print(f"tuning: fold={fold} {information}_{family} -> {params}", flush=True)
        parts.append(part)
    return pd.concat(parts), pd.DataFrame(selected), pd.concat(grids)


def run_ensemble(main):
    rows = main[["event_id", "evaluation_group", "mission_id", "label", "fold", "cutoff", "latest_risk"]].copy()
    for information in "ABCD":
        cols = [f"{information}_{f}" for f in FAMILIES]
        if set(cols) <= set(main.columns):
            rows[f"{information}_soft_vote"] = main[cols].mean(axis=1)
            rows[f"{information}_tree_vote"] = main[[f"{information}_random_forest", f"{information}_hgb"]].mean(axis=1)
    return rows


def summarize(output, main, config):
    """Metrics for every extension score, plus paired intervals against its matched reference."""
    metrics, intervals = [], []
    pairs = []
    files = sorted(output.glob("*_predictions.csv"))
    for path in files:
        part = path.name.replace("_predictions.csv", "")
        data = pd.read_csv(path)
        scores = [c for c in data.columns if c not in KEYS + ["cutoff", "latest_risk", "evaluation_group"]]
        for cutoff, events in data.groupby("cutoff"):
            reference = main[main.cutoff == cutoff].set_index("event_id").loc[events.event_id]
            merged = events.set_index("event_id").join(
                reference[[c for c in reference.columns if re.fullmatch(r"[ABCD]_(logistic|random_forest|hgb)", c)]])
            merged = merged.reset_index()
            for score in scores:
                metrics.append({"part": part, "cutoff": cutoff, "model": score,
                                **score_metrics(events.label, events[score], True, config["budgets"])})
                # Weighted/tuned scores pair with their own fixed model; ablations and ensembles with B RF.
                base = re.sub(r"_(balanced|tuned|oversampled)$", "", score) if part in ("weighted", "tuning", "oversampling") else "B_random_forest"
                if cutoff == config["primary_cutoff"]:
                    intervals.extend({"part": part, "cutoff": cutoff, **row} for row in paired_bootstrap(
                        merged, score, base, "evaluation_group", config["bootstrap_repeats"],
                        config["bootstrap_seed"] + int(cutoff)))
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(output / "paired_intervals.csv", index=False)


def run_extensions(directory, run, name, parts=PARTS):
    from .experiment import load_cohorts
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("scheme") != "event" or "completed_utc" not in manifest:
        raise ValueError("Extensions require a completed grouped event run")
    if sha256(run / "predictions.csv") != manifest["prediction_sha256"]:
        raise ValueError("Saved main-run predictions changed")
    config = manifest["config"]
    for file, expected in manifest["input_sha256"].items():
        if sha256(Path(directory) / file) != expected:
            raise ValueError("Prepared inputs differ from those used by the main run")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Run name must use only letters, digits, underscores and hyphens")
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"Unknown extension parts: {sorted(unknown)}")
    output = run.parent / name
    if output.exists():
        raise FileExistsError("Extension run already exists; choose a new name")
    output.mkdir()
    cohorts = load_cohorts(directory, config)
    main = pd.read_csv(run / "predictions.csv")
    info = {"started_utc": datetime.now(timezone.utc).isoformat(), "main_run": str(run),
            "main_prediction_sha256": manifest["prediction_sha256"], "parts": list(parts), "grids": GRIDS,
            "inner_seed": INNER_SEED, "config": config,
            "source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
            "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy"]},
            "evidence_status": "Exploratory extensions on the same explored benchmark and folds; not independent validation."}
    (output / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    started = time.monotonic()
    if "ensemble" in parts:
        run_ensemble(main).to_csv(output / "ensemble_predictions.csv", index=False)
    if "weighted" in parts:
        run_weighted(cohorts, config).to_csv(output / "weighted_predictions.csv", index=False)
    if "ablation" in parts:
        run_ablation(cohorts, config).to_csv(output / "ablation_predictions.csv", index=False)
    if "tuning" in parts:
        predictions, selected, grids = run_tuning(cohorts, config)
        grids.to_csv(output / "tuning_grid.csv", index=False)
        predictions.to_csv(output / "tuning_predictions.csv", index=False)
        selected.to_csv(output / "tuning_selected.csv", index=False)
    if "oversampling" in parts:
        predictions, audit = run_oversampling(cohorts, config)
        predictions.to_csv(output / "oversampling_predictions.csv", index=False)
        audit.to_csv(output / "oversampling_audit.csv", index=False)
        info["oversampling"] = {"target_positive_rate": .10, "seed": 20261209,
                                "method": "Duplicate whole positive rows inside each outer training fold"}
    summarize(output, main, config)
    info.update(completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
                prediction_sha256={p.name: sha256(p) for p in sorted(output.glob("*_predictions.csv"))})
    (output / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return output
