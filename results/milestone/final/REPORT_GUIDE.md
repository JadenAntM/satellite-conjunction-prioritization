# Progress report evidence

Exploratory internal validation on a previously explored benchmark. Outcomes are final-message endpoints, not observed collisions. Review budgets describe this pooled retrospective cohort, not a daily operational queue.

Primary cutoff: 3 days. Evaluation scheme: event.
Cohort: 8,694 events; 160 high endpoints (1.84%).
Always predicting low gives 98.16% accuracy and zero high-endpoint recall.
This hard-label illustration is separate from the training-prevalence probability baseline.

| Approach | AP | Hits at 5% | Precision at 5% | Recall at 5% |
|---|---:|---:|---:|---:|
| latest_risk | 0.231 | 100.00 | 0.230 | 0.625 |
| training_prevalence | 0.018 | 8.00 | 0.018 | 0.050 |
| A_logistic | 0.230 | 97.00 | 0.223 | 0.606 |
| A_random_forest | 0.178 | 94.00 | 0.216 | 0.588 |
| A_hgb | 0.191 | 90.00 | 0.207 | 0.562 |
| B_logistic | 0.273 | 103.00 | 0.237 | 0.644 |
| B_random_forest | 0.381 | 120.00 | 0.276 | 0.750 |
| B_hgb | 0.376 | 124.00 | 0.285 | 0.775 |
| C_logistic | 0.273 | 93.00 | 0.214 | 0.581 |
| C_random_forest | 0.359 | 123.00 | 0.283 | 0.769 |
| C_hgb | 0.324 | 113.00 | 0.260 | 0.706 |
| D_logistic | 0.251 | 101.00 | 0.232 | 0.631 |
| D_random_forest | 0.372 | 122.00 | 0.280 | 0.762 |
| D_hgb | 0.383 | 126.00 | 0.290 | 0.787 |

## Use these materials

- `primary_results.csv` / `.tex`: all available approaches at the primary cutoff. AP is not accuracy. The LaTeX table uses `table*` for the two-column course template; the CSV additionally includes Brier and log loss for a separate probability discussion.
- `all_metrics.csv`, `review_budgets.csv`: all horizons, including weak candidates. Hits can be fractional because boundary ties share capacity.
- `ranking_curves.png` / `.svg`: primary-cutoff precision-recall and retrospective capture versus workload. This exporter does not recompute uncertainty intervals. Consult the original run's paired intervals and describe their conditional bootstrap limitations before claiming improvement.
- `event_analysis.csv`: every event, scores, rank ranges, expected 5% review inclusion, and retrospective risk increase.
- `error_summary.csv`: counts and expected review weights. Categories overlap. Partially reviewed boundary ties can appear among misses and reviews.
- `case_studies.csv`: up to ten examples per model/category, selected by largest retrospective log-risk increase, then event ID. These are illustrative selected cases, not a representative sample.
- `history_rank_changes.csv`, when available: the 30 largest absolute B-to-D average-rank changes. Positive gain means history ranked the event earlier; it does not establish improved performance.
- `ranking_demo.html`: open locally in a browser; no server or network is required. Later outcomes are hidden initially, but are embedded in the file and can be revealed for analysis. They never affect ordering or review weights.

## Interpret carefully

Late threshold crossing means latest visible log-risk < -6 and final log-risk >= -6; it is a retrospective definition, not an extra model feature. Neither this classification nor a selected example explains why a prediction changed. Low final endpoints do not establish unnecessary reviews. Model outputs estimate the final-message label, not physical collision probability. This cohort was already explored before the proposal; a rerun is not an independent test or evidence of progress by itself.

The exporter reads saved predictions without refitting models or changing the source run. Point estimates are recomputed from predictions, not copied from potentially stale summary CSVs. No model, cutoff, or decision threshold is selected by this export.
