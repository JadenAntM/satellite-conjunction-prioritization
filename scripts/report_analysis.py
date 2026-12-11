"""Final-report tables and Figure 3 from the committed runs (no refitting).

Produces the report's extension table rows (variant_rows.tex), the snapshot-group ablation table,
subgroup metrics, 5%-budget confusion counts, per-mission AP, the error breakdown, and
error_scatter.png (Figure 3: final log-risk and B Random Forest score against latest visible
log-risk at three days).

Usage, from the repository root:
    python scripts/report_analysis.py --runs results/runs --output results/report_analysis
Reads results/runs/{main,extensions,tuning,mission}; writes CSV summaries, LaTeX rows and figures.
"""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

NAMES = {
    "latest_risk": "Latest-risk ranking", "training_prevalence": "Training prevalence",
    "logistic": "Logistic Regression", "random_forest": "Random Forest", "hgb": "HGB",
}


def label(score):
    if score in NAMES:
        return NAMES[score]
    info, rest = score.split("_", 1)
    for suffix, text in (("_balanced", " (balanced)"), ("_tuned", " (nested-tuned)")):
        if rest.endswith(suffix):
            return f"{info}: {NAMES[rest[:-len(suffix)]]}{text}"
    if rest == "soft_vote":
        return f"{info}: soft vote (LR+RF+HGB)"
    if rest == "tree_vote":
        return f"{info}: tree vote (RF+HGB)"
    return f"{info}: {NAMES.get(rest, rest)}"


def budget(labels, scores, fraction=.05):
    labels, scores = np.asarray(labels, float), np.asarray(scores, float)
    reviews = math.ceil(len(labels) * fraction)
    boundary = np.partition(scores, len(scores) - reviews)[len(scores) - reviews]
    above, tied = scores > boundary, scores == boundary
    return float(labels[above].sum() + (reviews - above.sum()) * labels[tied].mean()), reviews


def fmt(x, digits=3):
    return "--" if pd.isna(x) else f"{x:.{digits}f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.{digits}f}"


def subset_table(main, cutoff, models):
    d = main[main.cutoff == cutoff]
    rows = []
    for name, mask in (("Already at/above $-6$", d.latest_risk >= -6), ("Below $-6$ (late crossing)", d.latest_risk < -6)):
        s = d[mask]
        for m in models:
            rows.append({"subset": name, "n": len(s), "pos": int(s.label.sum()), "model": m,
                         "ap": average_precision_score(s.label, s[m]), "auc": roc_auc_score(s.label, s[m])})
    return pd.DataFrame(rows)


def mission_table(mission, cutoff):
    d = mission[mission.cutoff == cutoff]
    rows = []
    for mid, s in d.groupby("mission_id"):
        row = {"mission": mid, "n": len(s), "pos": int(s.label.sum())}
        for m in ("latest_risk", "B_random_forest", "D_random_forest", "B_hgb", "D_hgb"):
            if m in s and s.label.nunique() == 2:
                row[m] = average_precision_score(s.label, s[m])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def workload90(labels, scores):
    order = pd.DataFrame({"s": scores, "y": labels}).groupby("s").y.agg(["size", "sum"]).sort_index(ascending=False)
    hits, reviews = order["sum"].cumsum(), order["size"].cumsum()
    return reviews[hits >= .9 * labels.sum()].iloc[0] / len(labels)


def ci(x):
    return f"${x.difference:+.3f}$ [${x.lo95:+.3f}$, ${x.hi95:+.3f}$]".replace("0.", ".")


def variant_rows(runs, out, k, main_pred):
    """LaTeX rows for the extensions table, all values computed from saved predictions/intervals."""
    ref = main_pred[main_pred.cutoff == k].set_index("event_id")
    sections = []
    spec = [("extensions", "weighted", "weighted", ["B_logistic_balanced", "B_random_forest_balanced", "B_hgb_balanced",
                                                    "D_logistic_balanced", "D_random_forest_balanced", "D_hgb_balanced"]),
            ("tuning", "tuning", "tuning", [f"{i}_{f}_tuned" for i in "BD" for f in ("logistic", "random_forest", "hgb")]),
            ("extensions", "ensemble", "ensemble", ["B_tree_vote", "D_soft_vote", "D_tree_vote"])]
    lines = []
    d = ref
    tp, _ = budget(d.label, d.B_random_forest)
    lines.append(f"B: Random Forest (fixed reference) & {fmt(average_precision_score(d.label, d.B_random_forest))} & -- & "
                 f"{fmt(((d.B_random_forest - d.label) ** 2).mean(), 4)} & {tp:.0f} & {100 * workload90(d.label, d.B_random_forest):.1f}\\% \\\\")
    for run, part, file, models in spec:
        path = runs / run / f"{file}_predictions.csv"
        if not path.exists():
            continue
        p = pd.read_csv(path)
        p = p[p.cutoff == k]
        iv = pd.read_csv(runs / run / "paired_intervals.csv")
        iv = iv[(iv.cutoff == k) & (iv.cluster == "evaluation_group") & (iv.metric == "ap")]
        lines.append("\\midrule")
        for m in models:
            if m not in p:
                continue
            tp, _ = budget(p.label, p[m])
            row = iv[iv.left == m].iloc[0]
            lines.append(f"{label(m)} & {fmt(average_precision_score(p.label, p[m]))} & {ci(row)} & "
                         f"{fmt(((p[m] - p.label) ** 2).mean(), 4)} & {tp:.0f} & {100 * workload90(p.label, p[m]):.1f}\\% \\\\")
    (out / "variant_rows.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cutoff", type=int, default=3)
    args = parser.parse_args()
    runs, out, k = Path(args.runs), Path(args.output), args.cutoff
    out.mkdir(parents=True, exist_ok=True)
    main_pred = pd.read_csv(runs / "main" / "predictions.csv")
    main_metrics = pd.read_csv(runs / "main" / "metrics.csv")

    # 1. Model-variant comparison at the primary cutoff.
    frames = [main_metrics.assign(part="main")]
    for name in ("extensions", "tuning"):
        path = runs / name / "metrics.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(out / "all_variant_metrics.csv", index=False)
    intervals = []
    for name in ("extensions", "tuning"):
        path = runs / name / "paired_intervals.csv"
        if path.exists():
            intervals.append(pd.read_csv(path))
    intervals = pd.concat(intervals, ignore_index=True) if intervals else pd.DataFrame()
    intervals.to_csv(out / "variant_intervals.csv", index=False)

    # 2. Subsets: which current alerts persist vs late crossings.
    models = ["latest_risk", "A_logistic", "B_random_forest", "D_random_forest", "B_hgb", "D_hgb"]
    subsets = subset_table(main_pred, k, models)
    subsets.to_csv(out / "subset_metrics.csv", index=False)

    # 3. Confusion matrices at 5% capacity.
    d = main_pred[main_pred.cutoff == k]
    conf = []
    for m in ("latest_risk", "B_random_forest", "D_random_forest", "D_hgb"):
        tp, reviews = budget(d.label, d[m])
        fp, fn = reviews - tp, d.label.sum() - tp
        tn = len(d) - reviews - fn
        conf.append({"model": m, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "f1": 2 * tp / (2 * tp + fp + fn)})
    pd.DataFrame(conf).to_csv(out / "confusion_5pct.csv", index=False)

    # 4. Mission-level performance (mission holdout run).
    if (runs / "mission" / "predictions.csv").exists():
        mission = pd.read_csv(runs / "mission" / "predictions.csv")
        mission_table(mission, k).to_csv(out / "mission_ap.csv", index=False)

    # 5. Error categories at 5% for B RF: where do misses sit by latest risk and object type?
    rows = []
    for m in ("latest_risk", "B_random_forest", "D_random_forest"):
        reviews = math.ceil(len(d) * .05)
        order = d[m].rank(ascending=False, method="average")
        reviewed = order <= reviews
        missed = d[(d.label == 1) & ~reviewed]
        rows.append({"model": m, "missed": len(missed),
                     "missed_below_-6": int((missed.latest_risk < -6).sum()),
                     "missed_at_floor": int((missed.latest_risk <= -30).sum()),
                     "missed_debris": int((missed.latest__c_object_type == "DEBRIS").sum()),
                     "missed_unknown": int((missed.latest__c_object_type == "UNKNOWN").sum()),
                     "false_reviews_already_high": int(((d.label == 0) & reviewed & (d.latest_risk >= -6)).sum()),
                     "false_reviews": int(((d.label == 0) & reviewed).sum())})
    pd.DataFrame(rows).to_csv(out / "error_breakdown.csv", index=False)

    # 6. Figure: score distribution vs latest risk for B RF, coloured by label (where the model disagrees with risk).
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, m, title in ((axes[0], "latest_risk", "Latest visible log-risk"), (axes[1], "B_random_forest", "B Random Forest score")):
        for value, colour, name in ((0, "#9aa5b1", "final low"), (1, "#c2410c", "final high")):
            s = d[d.label == value]
            ax.scatter(s.latest_risk.clip(lower=-31), s[m] if m != "latest_risk" else s.final_risk,
                       s=6 if value == 0 else 12, c=colour, alpha=.35 if value == 0 else .85, label=name, linewidths=0)
        ax.axvline(-6, color="black", lw=.8, ls="--")
        ax.set_xlabel("Latest visible log-risk at 3 days")
        ax.set_title(title if m != "latest_risk" else "Final log-risk vs latest", fontsize=9)
    axes[0].axhline(-6, color="black", lw=.8, ls="--")
    axes[0].set_ylabel("Final log-risk")
    axes[1].set_ylabel("Out-of-fold score")
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "error_scatter.png", dpi=200)

    # 7. Figure: ablation bars.
    ext = runs / "extensions" / "metrics.csv"
    if ext.exists():
        e = pd.read_csv(ext)
        a = e[(e.part == "ablation") & (e.cutoff == k)].copy()
        base = main_metrics[(main_metrics.cutoff == k) & (main_metrics.model == "B_random_forest")].ap.item()
        drop = a[a.model.str.startswith("B_minus_")].assign(group=lambda x: x.model.str.replace("B_minus_", ""))
        only = a[a.model.str.startswith("only_")].assign(group=lambda x: x.model.str.replace("only_", ""))
        table = drop[["group", "ap"]].rename(columns={"ap": "drop_ap"}).merge(
            only[["group", "ap"]].rename(columns={"ap": "only_ap"}), on="group")
        table["delta_drop"] = table.drop_ap - base
        table.to_csv(out / "ablation_table.csv", index=False)
    variant_rows(runs, out, k, main_pred)
    print(f"Wrote report analysis to {out}")


if __name__ == "__main__":
    main()
