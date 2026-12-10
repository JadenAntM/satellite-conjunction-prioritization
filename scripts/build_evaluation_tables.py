"""Build the checked report tables and copy figures from an analysis export."""

import argparse
from pathlib import Path
import shutil

import pandas as pd


def table(headings, rows, caption, label):
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\begin{tabular}{l" + "r" * (len(headings) - 1) + "}", r"\toprule",
        " & ".join(headings) + r" \\", r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}",
        f"\\label{{{label}}}", r"\end{table*}", "",
    ])


def build(analysis, destination):
    source, destination = Path(analysis), Path(destination)
    metrics = pd.read_csv(source / "all_metrics.csv")
    metrics = metrics[(metrics.scheme == "event") & (metrics.cutoff == 3)].set_index("model")
    selected = [("training_prevalence", "Training prevalence"), ("latest_risk", "Latest risk"),
                ("A_logistic", "A: Logistic"), ("B_random_forest", "B: Random Forest"),
                ("D_random_forest", "D: Random Forest"), ("B_hgb", "B: HGB"), ("D_hgb", "D: HGB")]
    rows = []
    for model, title in selected:
        row = metrics.loc[model]
        rows.append([title, f"{row.ap:.3f}", f"{row.roc_auc:.3f}",
                     f"{row.top5_hits:.2f}", f"{row.top5_missed:.2f}",
                     f"{row.top5_precision:.3f}", f"{row.top5_recall:.3f}"])
    text = table(["Approach", "AP", "ROC-AUC", "Captured", "Missed", "Precision", "Recall"], rows,
                 r"Three-day grouped-event OOF results on 8,694 events (160 positive endpoints). Queue counts use 435 review places (5\% capacity); fractional counts are expectations under boundary ties. All results are exploratory.",
                 "tab:eval-primary")
    rows = []
    for model, title in selected[3:]:
        variants = [metrics.loc[model + suffix] for suffix in ("", "_balanced", "_tuned", "_oversampled")]
        rows.append([title, *[f"{row.ap:.3f}" for row in variants]])
    text += table(["Approach", "AP fixed", "AP balanced", "AP tuned", "AP sampled"], rows,
                  r"Tree-model controls at three days. Sampled means training-only positive-row oversampling to 10\%. All variants use the same evaluation rows. Weighting and nested tuning are distinct controls. Complete metrics for all candidates accompany the code.",
                  "tab:eval-controls")
    rows = []
    for model, title in selected[3:]:
        fixed, sampled = metrics.loc[model], metrics.loc[model + "_oversampled"]
        rows.append([title, f"{fixed.top5_hits:.0f}", f"{sampled.top5_hits:.0f}",
                     f"{fixed.brier:.5f}", f"{sampled.brier:.5f}"])
    text += table(["Approach", "Hits fixed", "Hits sampled", "Brier fixed", "Brier sampled"], rows,
                  r"Oversampling capture and probability estimation on the unchanged evaluation cohort. Hits use a 435-place queue. All four sampled models have higher (worse) Brier scores than their fixed counterparts.",
                  "tab:eval-augmentation")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "evaluation_tables.tex").write_text(text, encoding="utf-8")
    figures = destination / "evaluation_figures"
    figures.mkdir(exist_ok=True)
    for name in ["ranking_and_workload", "case_trajectories", "calibration_and_support", "confusion_at_five_percent"]:
        shutil.copy2(source / f"{name}.png", figures / f"{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", default="results/final_analysis/final_report")
    parser.add_argument("--destination", default="docs/report")
    args = parser.parse_args()
    build(args.analysis, args.destination)
