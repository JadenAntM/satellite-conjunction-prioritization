"""Final-report evaluation and systematic error analysis of saved held-out predictions."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .archive import read_messages, sha256
from .metrics import confusion_at_budget, score_metrics, validate_scores, workload_at_recall
from .milestone import FOCUS, NOTICE, event_analysis, load_predictions, review_weights


METADATA = {"event_id", "evaluation_group", "mission_id", "label", "fold", "cutoff", "latest__risk", "latest_risk"}
PRIMARY_MODELS = ["latest_risk", "B_random_forest", "D_random_forest", "B_hgb", "D_hgb"]
MATCH = ["event_id", "evaluation_group", "mission_id", "label", "fold", "cutoff"]


def subgroup_tables(events, names):
    """Separate within-subgroup ranking from capture under the original global queue."""
    metrics, captures = [], []
    masks = {"currently_alerting": events.latest_risk >= -6,
             "below_alert_threshold": events.latest_risk < -6}
    for subgroup, mask in masks.items():
        part = events.loc[mask]
        if part.empty:
            continue
        for name in names:
            metrics.append({"subgroup": subgroup, "model": name,
                            **score_metrics(part.label, part[name], name != "latest_risk")})
            for fraction in (.01, .02, .05, .10):
                weights = review_weights(events[name], fraction)[mask.to_numpy()]
                positive = int(part.label.sum())
                hits = float(np.dot(weights, part.label))
                reviews = float(weights.sum())
                captures.append({"subgroup": subgroup, "model": name, "global_budget": fraction,
                                 "n": len(part), "positive": positive, "expected_reviews": reviews,
                                 "hits": hits, "missed": positive - hits,
                                 "recall": hits / positive if positive else np.nan,
                                 "precision": hits / reviews if reviews else np.nan})
    return pd.DataFrame(metrics), pd.DataFrame(captures)


def split_table(data, scheme):
    rows = []
    for cutoff, cohort in data.groupby("cutoff"):
        for fold, test in cohort.groupby("fold"):
            train = cohort[cohort.fold != fold]
            if set(train.evaluation_group) & set(test.evaluation_group):
                raise ValueError("Related groups cross an evaluation fold")
            if scheme == "mission" and set(train.mission_id) & set(test.mission_id):
                raise ValueError("Missions cross a mission-holdout boundary")
            if "training_prevalence" in test and not np.allclose(test.training_prevalence, train.label.mean()):
                raise ValueError("Training-prevalence scores disagree with the saved partition")
            rows.append({"scheme": scheme, "cutoff": cutoff, "fold": fold,
                         "training_n": len(train), "training_positive": int(train.label.sum()),
                         "evaluation_n": len(test), "evaluation_positive": int(test.label.sum()),
                         "evaluation_negative": int((test.label == 0).sum()),
                         "evaluation_prevalence": test.label.mean()})
    return pd.DataFrame(rows)


def extension_scores(directory, main, main_manifest):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if "completed_utc" not in manifest or manifest["main_prediction_sha256"] != main_manifest["prediction_sha256"]:
        raise ValueError("Extensions must be complete and belong to this main run")
    scores, sources = [], []
    for name, expected in manifest["prediction_sha256"].items():
        path = directory / name
        if sha256(path) != expected:
            raise ValueError("Extension prediction hash differs from its manifest")
        part = pd.read_csv(path)
        if part.duplicated(["event_id", "cutoff"]).any():
            raise ValueError("Duplicate extension predictions")
        for cutoff, cohort in part.groupby("cutoff"):
            reference = main[main.cutoff == cutoff]
            if len(cohort) != len(reference):
                raise ValueError("Extension and main cohorts have different sizes")
            pd.testing.assert_frame_equal(cohort[MATCH].sort_values("event_id").reset_index(drop=True),
                                          reference[MATCH].sort_values("event_id").reset_index(drop=True))
        names = [c for c in part if c not in METADATA]
        for score in names:
            validate_scores(part.label, part[score], probability=True)
        scores.append((part, names))
        sources.append({"file": name, "sha256": expected})
    return manifest, scores, sources


def checked_intervals(path, events):
    """Check each saved interval's point contrast against the exact scores being reported."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    intervals = pd.read_csv(path)
    if intervals.empty:
        return intervals
    intervals = intervals[intervals.cutoff == events.cutoff.iloc[0]].copy()
    for row in intervals.itertuples():
        if row.metric not in {"ap", "top5_recall"}:
            raise ValueError("Unsupported saved interval metric")
        if row.left not in events or row.right not in events:
            raise ValueError("Interval refers to an unavailable model")
        key = "ap" if row.metric == "ap" else "top5_recall"
        left = score_metrics(events.label, events[row.left], row.left != "latest_risk")[key]
        right = score_metrics(events.label, events[row.right], row.right != "latest_risk")[key]
        if not np.isclose(left - right, row.difference, atol=1e-10):
            raise ValueError("Saved interval point estimate disagrees with predictions")
    return intervals


def select_cases(events):
    """Choose reproducible contrasting examples from the complete primary cohort."""
    analysis = event_analysis(events, [name for name in PRIMARY_MODELS if name in events])
    if not set(FOCUS) <= set(events):
        return analysis.head(0)
    b = analysis.B_random_forest__review_weight_5pct
    d = analysis.D_random_forest__review_weight_5pct
    risk = analysis.latest_risk__review_weight_5pct
    positive = analysis.label == 1
    categories = {
        "late_positive_missed_by_snapshot": positive & (analysis.latest_risk < -6) & (b < 1),
        "snapshot_rescues_positive": positive & (risk < 1) & (b > 0),
        "history_promotes_positive": positive & (b < 1) & (d > b),
        "history_demotes_positive": positive & (b > 0) & (d < b),
        "snapshot_high_score_low_endpoint": ~positive & (b > 0),
        "snapshot_captures_persistent_alert": positive & (analysis.latest_risk >= -6) & (b > 0),
    }
    cases, used = [], set()
    for category, mask in categories.items():
        candidates = analysis[mask & ~analysis.event_id.isin(used)]
        order = "B_random_forest" if category == "snapshot_high_score_low_endpoint" else "retrospective_log_risk_increase"
        selected = candidates.sort_values([order, "event_id"], ascending=[False, True]).head(1).copy()
        selected["category"] = category
        used.update(selected.event_id)
        cases.append(selected)
    return pd.concat(cases, ignore_index=True)


def calibration_tables(run, events):
    path = Path(run) / "calibration" / "predictions.csv"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    saved = pd.read_csv(path).sort_values("event_id").reset_index(drop=True)
    reference = events.sort_values("event_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(saved[["event_id", "label", "fold"]], reference[["event_id", "label", "fold"]])
    metrics, bins = [], []
    edges = [0, .01, .02, .05, .1, .2, .5, 1]
    for column in saved:
        if "__" not in column or column.startswith("latest__"):
            continue
        family, method = column.split("__")
        validate_scores(saved.label, saved[column], probability=True)
        if method == "raw" and not np.allclose(saved[column], reference[f"D_{family}"], rtol=1e-10, atol=1e-10):
            raise ValueError("Calibration raw predictions differ from the parent run")
        metrics.append({"family": family, "method": method, **score_metrics(saved.label, saved[column])})
        work = pd.DataFrame({"score": saved[column], "label": saved.label})
        work["bin"] = pd.cut(work.score, edges, include_lowest=True)
        for label, group in work.groupby("bin", observed=True):
            bins.append({"family": family, "method": method, "bin": str(label), "n": len(group),
                         "positive": int(group.label.sum()), "mean_probability": group.score.mean(),
                         "observed_rate": group.label.mean()})
    return pd.DataFrame(metrics), pd.DataFrame(bins)


def write_table(frame, columns, headings, path, caption, label):
    lines = [r"\begin{table*}[t]", r"\centering", r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}",
             r"\hline", " & ".join(headings) + r" \\", r"\hline"]
    for row in frame[columns].itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, str):
                cells.append(value.replace("_", r"\_"))
            else:
                cells.append("--" if pd.isna(value) else f"{value:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_analysis_figures(events, confusion, calibration, cases, output, messages=None):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(output / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name in PRIMARY_MODELS:
        if name not in events:
            continue
        precision, recall, _ = precision_recall_curve(events.label, events[name])
        axes[0].step(recall, precision, where="post", label=name)
        fractions = np.linspace(.01, .20, 40)
        capture = [confusion_at_budget(events.label, events[name], f)["recall"] for f in fractions]
        axes[1].plot(fractions * 100, capture, label=name)
    axes[0].axhline(events.label.mean(), color="grey", linestyle="--", linewidth=.8)
    axes[0].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(xlabel="Cohort reviewed (%)", ylabel="High endpoints captured", ylim=(0, 1))
    for ax in axes:
        ax.legend(fontsize=6)
        ax.grid(alpha=.2)
    save(fig, "ranking_and_workload")

    selected = [n for n in FOCUS if n in events]
    fig, axes = plt.subplots(1, len(selected), figsize=(10, 3.3), squeeze=False)
    for ax, name in zip(axes[0], selected):
        row = confusion[(confusion.model == name) & (confusion.budget == .05)].iloc[0]
        matrix = np.array([[row.tp, row.fn], [row.fp, row.tn]])
        ax.imshow(np.log1p(matrix), cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,.1f}", ha="center", va="center", fontsize=10,
                    color="white" if np.log1p(value) > np.log1p(matrix).max() * .6 else "black")
        ax.set(xticks=[0, 1], xticklabels=["Reviewed", "Outside queue"], yticks=[0, 1],
               yticklabels=["High endpoint", "Low endpoint"], title=name)
    fig.suptitle("5% review capacity: expected counts with boundary ties shared")
    save(fig, "confusion_at_five_percent")

    if not calibration.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for method in ("raw", "platt", "isotonic"):
            part = calibration[(calibration.family == "random_forest") & (calibration.method == method)]
            axes[0].plot(part.mean_probability, part.observed_rate, "o-", label=method)
            axes[1].plot(part.mean_probability, part.n, "o-", label=method)
        axes[0].plot([0, 1], [0, 1], "--", color="grey", linewidth=.8)
        axes[0].set(xlabel="Mean predicted endpoint probability", ylabel="Observed high-endpoint fraction", xlim=(0, 1), ylim=(0, 1))
        axes[1].set(xlabel="Mean predicted endpoint probability", ylabel="Events per fixed bin", yscale="log")
        for ax in axes:
            ax.legend()
        save(fig, "calibration_and_support")

    if messages is not None and not cases.empty:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), squeeze=False)
        for ax, row in zip(axes.flat, cases.itertuples()):
            sequence = messages[messages.event_id == row.event_id].sort_values("time_to_tca", ascending=False)
            ax.plot(sequence.time_to_tca, sequence.risk, "o-", color="grey", markersize=3)
            visible = sequence[sequence.time_to_tca >= events.cutoff.iloc[0]]
            ax.scatter(visible.time_to_tca, visible.risk, color="#1565c0", s=18, zorder=3)
            ax.axvline(events.cutoff.iloc[0], color="black", linestyle="--", linewidth=.8)
            ax.axhline(-6, color="#a63d00", linestyle=":", linewidth=.8)
            ax.invert_xaxis()
            ax.set(title=f"Event {int(row.event_id)}: {'high' if row.label else 'low'} endpoint",
                   xlabel="Days before closest approach", ylabel="Message log10 risk")
        fig.suptitle("Selected cases: blue messages are visible at the cutoff")
        save(fig, "case_trajectories")


def export_final_analysis(run, output, mission_run=None, extensions=(), processed=None, archive=None):
    """Publish a complete analysis directory after source validation and successful generation."""
    run, output = Path(run).resolve(), Path(output).resolve()
    sources = [run] + ([Path(mission_run).resolve()] if mission_run else []) + [Path(p).resolve() for p in extensions]
    if output.exists():
        raise FileExistsError("Analysis output exists; choose a new directory")
    if any(output.is_relative_to(source) for source in sources):
        raise ValueError("Analysis output must be outside source runs")
    manifest, data, primary, names = load_predictions(run)
    if manifest["scheme"] != "event":
        raise ValueError("The main analysis needs a grouped event run")
    tables, budgets, workloads = [], [], []
    for cutoff, cohort in data.groupby("cutoff"):
        for name in names:
            tables.append({"scheme": "event", "cutoff": cutoff, "model": name,
                           **score_metrics(cohort.label, cohort[name], name != "latest_risk")})
    splits = [split_table(data, "event")]
    extension_sources = []
    for directory in extensions:
        _, frames, hashes = extension_scores(directory, data, manifest)
        extension_sources.append({"run": Path(directory).name, "predictions": hashes})
        for frame, extra_names in frames:
            for cutoff, cohort in frame.groupby("cutoff"):
                for name in extra_names:
                    tables.append({"scheme": "event", "cutoff": cutoff, "model": name,
                                   **score_metrics(cohort.label, cohort[name])})
            current = frame[frame.cutoff == manifest["config"]["primary_cutoff"]]
            if not current.empty:
                if set(extra_names) & set(primary):
                    raise ValueError("Duplicate model names across extension runs")
                primary = primary.merge(current[["event_id", *extra_names]], on="event_id", validate="one_to_one")
                names.extend(extra_names)
    if processed:
        path = Path(processed) / f"matched_k{manifest['config']['primary_cutoff']}.csv"
        if sha256(path) != manifest["input_sha256"][path.name]:
            raise ValueError("Prepared inputs differ from the main-run manifest")
        prepared = pd.read_csv(path)
        extra = [c for c in prepared if c not in primary]
        primary = primary.merge(prepared[["event_id", *extra]], on="event_id", validate="one_to_one")
    messages = read_messages(archive) if archive else None
    if messages is not None and not processed:
        # Context is reconstructed for diagnostics only, never for model fitting.
        # The exact training-input hash requirement above remains mandatory when
        # prepared inputs are supplied. Floating anchors tolerate serialization
        # roundoff across platforms, while endpoint labels must agree exactly.
        from .data import build_events, clean_messages
        clean, _ = clean_messages(messages)
        context = build_events(clean, manifest["config"]["primary_cutoff"])
        context = context[context.event_id.isin(primary.event_id)].set_index("event_id").loc[primary.event_id]
        if len(context) != len(primary):
            raise ValueError("Archive context does not cover the prediction cohort")
        for name in ["label", "mission_id"]:
            if not np.array_equal(context[name], primary[name]):
                raise ValueError("Archive context metadata disagree with predictions")
        for name in ["latest__risk", "final_risk"]:
            if not np.allclose(context[name], primary[name], rtol=0, atol=1e-12):
                raise ValueError("Archive context risk anchors disagree with predictions")
        extra = [c for c in context if c not in primary]
        primary = primary.merge(context[extra], left_on="event_id", right_index=True, validate="one_to_one")
    for name in names:
        for fraction in (.01, .02, .05, .10):
            budgets.append({"model": name, **confusion_at_budget(primary.label, primary[name], fraction)})
        for target in (.8, .9, .95):
            workloads.append({"model": name, **workload_at_recall(primary.label, primary[name], target)})
    subgroup, subgroup_capture = subgroup_tables(primary, names)
    cases = select_cases(primary)
    context = [c for c in ["latest__miss_distance", "latest__t_sigma_r", "latest__c_sigma_r", "visible_count",
                            "history__risk__change", "history__miss_distance__change"] if c in primary]
    cases = cases.merge(primary[["event_id", *context]], on="event_id", validate="one_to_one")
    calibration_metrics, reliability = calibration_tables(run, primary)
    intervals = [checked_intervals(run / "paired_intervals.csv", primary)]
    intervals += [checked_intervals(Path(p) / "paired_intervals.csv", primary) for p in extensions]
    missions = []
    for mission, cohort in primary.groupby("mission_id"):
        for name in PRIMARY_MODELS:
            if name in cohort:
                missions.append({"scheme": "event", "mission": mission, "model": name,
                                 **score_metrics(cohort.label, cohort[name], name != "latest_risk")})
    mission_sources = None
    diagnostics = []
    masks = {}
    if "visible_count" in primary:
        masks.update({"one_visible_message": primary.visible_count == 1,
                      "two_to_seven_messages": primary.visible_count.between(2, 7),
                      "eight_or_more_messages": primary.visible_count >= 8})
    if "latest__c_object_type" in primary:
        masks.update({f"chaser_{kind}": primary.latest__c_object_type == kind
                      for kind in sorted(primary.latest__c_object_type.dropna().unique())})
    for group, mask in masks.items():
        part = primary.loc[mask]
        if part.empty:
            continue
        for name in PRIMARY_MODELS:
            if name not in primary:
                continue
            weight = review_weights(primary[name], .05)[mask.to_numpy()]
            positive = int(part.label.sum())
            hits = float(np.dot(weight, part.label))
            diagnostics.append({"group": group, "model": name, "n": len(part), "positive": positive,
                                "prevalence": part.label.mean(), "global_hits_5pct": hits,
                                "global_missed_5pct": positive - hits,
                                "global_recall_5pct": hits / positive if positive else np.nan})
    if mission_run:
        mission_manifest, mission_data, mission_primary, mission_names = load_predictions(mission_run)
        if mission_manifest["scheme"] != "mission":
            raise ValueError("Expected a leave-one-mission-out run")
        pd.testing.assert_frame_equal(primary[["event_id", "label", "evaluation_group", "mission_id"]].sort_values("event_id").reset_index(drop=True),
                                      mission_primary[["event_id", "label", "evaluation_group", "mission_id"]].sort_values("event_id").reset_index(drop=True))
        splits.append(split_table(mission_data, "mission"))
        for cutoff, cohort in mission_data.groupby("cutoff"):
            for name in mission_names:
                tables.append({"scheme": "mission", "cutoff": cutoff, "model": name,
                               **score_metrics(cohort.label, cohort[name], name != "latest_risk")})
        for mission, cohort in mission_primary.groupby("mission_id"):
            for name in mission_names:
                missions.append({"scheme": "mission", "mission": mission, "model": name,
                                 **score_metrics(cohort.label, cohort[name], name != "latest_risk")})
        mission_sources = {"run": Path(mission_run).name, "prediction_sha256": mission_manifest["prediction_sha256"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".final-analysis-", dir=output.parent) as directory:
        stage = Path(directory)
        metrics = pd.DataFrame(tables)
        confusion = pd.DataFrame(budgets)
        exports = {"all_metrics.csv": metrics, "split_sizes.csv": pd.concat(splits),
                   "confusion_matrices.csv": confusion, "workload.csv": pd.DataFrame(workloads),
                   "subgroup_metrics.csv": subgroup, "subgroup_global_capture.csv": subgroup_capture,
                   "case_studies.csv": cases, "mission_metrics.csv": pd.DataFrame(missions),
                   "paired_intervals.csv": pd.concat(intervals),
                   "calibration_metrics.csv": calibration_metrics, "reliability.csv": reliability,
                   "event_analysis.csv": event_analysis(primary, [n for n in PRIMARY_MODELS if n in primary])}
        exports["diagnostic_groups.csv"] = pd.DataFrame(diagnostics)
        if "B_random_forest" in primary and "D_random_forest" in primary:
            ranking = exports["event_analysis.csv"]
            exports["history_rank_changes.csv"] = ranking.assign(
                absolute_rank_change=ranking.history_rank_gain.abs()).sort_values(
                    ["absolute_rank_change", "event_id"], ascending=[False, True])
            b = review_weights(primary.B_random_forest, .05)
            d = review_weights(primary.D_random_forest, .05)
            exports["history_queue_changes.csv"] = pd.DataFrame([
                {"label": label, "expected_newly_reviewed": float(np.maximum(d - b, 0)[primary.label == label].sum()),
                 "expected_removed_from_queue": float(np.maximum(b - d, 0)[primary.label == label].sum())}
                for label in (0, 1)])
        for name, frame in exports.items():
            frame.to_csv(stage / name, index=False)
        selected = metrics[(metrics.scheme == "event") & (metrics.cutoff == manifest["config"]["primary_cutoff"]) & metrics.model.isin(PRIMARY_MODELS)]
        write_table(selected, ["model", "ap", "top5_hits", "top5_missed", "top5_precision", "top5_recall"],
                    ["Model", "AP", "Captured", "Missed", "Precision", "Recall"], stage / "primary_table.tex",
                    "Primary-cutoff exploratory evaluation. Queue metrics use a 5\\% review budget.", "tab:final-primary")
        make_analysis_figures(primary, confusion, reliability, cases, stage, messages)
        info = {"evidence_status": NOTICE, "main_run": run.name, "main_prediction_sha256": manifest["prediction_sha256"],
                "main_manifest_sha256": sha256(run / "manifest.json"), "mission": mission_sources,
                "extensions": extension_sources, "primary_cutoff": manifest["config"]["primary_cutoff"],
                "context": {"prepared": str(processed) if processed else None,
                            "archive_sha256": sha256(archive) if archive else None,
                            "purpose": "Diagnostics only; no model fitting or replacement of training inputs"},
                "calibration_prediction_sha256": sha256(run / "calibration" / "predictions.csv")
                    if (run / "calibration" / "predictions.csv").exists() else None,
                "n": len(primary), "positive": int(primary.label.sum()),
                "analysis_source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
                "output_sha256": {p.name: sha256(p) for p in stage.iterdir() if p.is_file()}}
        (stage / "analysis_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError("Analysis output was created during generation")
        stage.rename(output)
    return output
