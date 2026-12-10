# Evaluation and analysis handoff

Role 3 covers the final instructions' evaluation (15%), error analysis (20%), and evidence for the progress discussion (10%). The original role screenshot uses progress-report weights. The final instructions separately require at least six pages of written content across the team's full report, at least seven references including five published studies, and a concrete contribution sentence for each member.

## Use the saved final runs

The final evaluation branch includes the exact matched prepared tables and Varun's completed main, mission, calibration and extension runs. The three prepared-table SHA-256 digests match the main-run manifest. The raw ESA archive is available from the [official Zenodo record](https://zenodo.org/records/4463683).

```sh
python -m conjunctions download
python -m conjunctions analyze --run results/runs/main --mission-run results/runs/mission --extensions results/runs/extensions results/runs/tuning results/runs/final_oversampling --processed data/processed --archive data/raw/esa_collision_dataset.zip --output results/final_analysis/review
python scripts/build_evaluation_tables.py --analysis results/final_analysis/review --destination results/final_analysis/review/report
```

This regenerates the analysis from saved predictions without refitting. For the oversampling fit, the recorded versions are pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1 and SciPy 1.18.1. The export bundle also contains the fold audit and the complete comparative metrics.

## Refit the models

From the repository root with dependencies installed and the official data prepared:

```sh
python -m conjunctions run --name final_main
python -m conjunctions run --name final_mission --scheme mission
python -m conjunctions calibrate --run results/runs/final_main
python -m conjunctions extend --run results/runs/final_main --name final_extensions --parts weighted,ablation,tuning,ensemble,oversampling
python -m conjunctions milestone --run results/runs/final_main --output results/milestone/final_main
python -m conjunctions analyze --run results/runs/final_main --mission-run results/runs/final_mission --extensions results/runs/final_extensions --processed data/processed --archive data/raw/esa_collision_dataset.zip --output results/final_analysis/final_main
```

Use fresh names when those directories already exist. The main and mission commands train fixed models. `extend` performs the model teammate's grouped extensions and the training-only oversampling control. `milestone` provides the offline demo and original exports. `analyze` validates saved sources, recomputes point estimates, and adds final-report diagnostics. Input predictions are kept intact. Output publication uses a temporary directory so a failed export does not leave an apparently complete analysis.

New mission runs include B/D HGB as well as the earlier A Logistic and B/D Random Forest comparisons. Legacy mission runs with only the earlier models remain valid inputs to `analyze`.

## Generated evidence

- `split_sizes.csv` records training and held-out sizes and positive counts for every fold and horizon.
- `all_metrics.csv` includes all fixed candidates and supplied extensions, with evaluation scheme and cutoff.
- `confusion_matrices.csv` contains expected TP/FP/FN/TN, precision/recall, F1 and accuracy at each full-cohort review budget. Boundary ties share capacity equally.
- `subgroup_metrics.csv` ranks within the visible-risk subgroups. `subgroup_global_capture.csv` instead partitions the original full-cohort queue. Their budgets answer different questions and must be described explicitly.
- `diagnostic_groups.csv` shows the fixed global queue's capture by visible-history count and chaser class. Small positive counts limit subgroup conclusions.
- `mission_metrics.csv` separates grouped-event and leave-one-mission-out results by mission. Zero-positive missions have undefined AP and recall.
- `history_queue_changes.csv` counts positive and negative endpoints promoted or removed by D versus B at 5% capacity. `history_rank_changes.csv` gives the whole ranked event list and average-rank movements.
- `case_studies.csv` selects one distinct event from each available category, using largest retrospective risk increase, then event ID. The low-endpoint review example uses highest B probability, then event ID. Cases are selected illustrations, with complete selection rules in `select_cases`.
- `paired_intervals.csv` carries the original saved contrasts after checking their point differences against the matched predictions. These intervals are conditional on fitted OOF scores and do not include fitting uncertainty or multiplicity adjustment.
- `calibration_metrics.csv` and `reliability.csv` are recomputed from the nested calibration predictions. Raw D scores are checked against the parent run. Bin counts accompany the calibration plot.
- PNG and SVG figures cover ranking/workload, budget confusion counts, calibration/support, and selected event histories. In the trajectories, blue messages are visible inputs. The grey later history is displayed for retrospective explanation only.
- `analysis_manifest.json` records input prediction hashes and output hashes. The export includes every supplied extension model rather than selecting one after inspecting the scores.

## Contribution statements to integrate

Jaden Moore completed the evaluation and analysis workflow, including matched subgroup scoring, expected confusion counts at fixed review budgets, history queue-change analysis, contrasting case selection, calibration support plots, source checks, and the report's evaluation and error-analysis sections.

Lukhsaan Elankumaran owned Data & Features. Cite the implemented dataset-summary command, safe feature descriptions, missingness/eligibility audit and corresponding tests when describing concrete examples of that role.

Varun Pathak owned Models & Experiments. Cite the published class-weighted variants, nested model selection, soft-voting ensembles, snapshot-group ablations, and HGB mission-holdout extension when describing concrete examples of that role.

The role assignments were confirmed by Jaden. Each member should verify the exact work attributed to them in the assembled final report.

## Interpretation and source decision

Use `external_validation.md` for the explicit response to the TA's untouched-data feedback. All reported ESA results remain exploratory. A new seed, new split, mission holdout, class weighting or oversampling cannot recover a never-examined test set. The bounded source check and future external-evaluation protocol explain this limitation directly.

Use the source data's known status and the global queue's errors to identify improvements. New observations or validated temporal features may help late risers, while source/mission validation and tail calibration address different limitations. Claims about observed collisions, avoided manoeuvres or fuel savings require additional outcomes that this benchmark does not contain.
