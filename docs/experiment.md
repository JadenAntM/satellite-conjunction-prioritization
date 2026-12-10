# Experiment protocol

## Main question and contrast

The primary contrast is **Random Forest D minus Random Forest B at the three-day cutoff**: does visible history add ranking value beyond a full latest-message snapshot? Raw latest-risk ranking establishes the simple ranking reference; A Logistic establishes a learned one-field comparator. B/C/D across Logistic Regression, Random Forest and Histogram Gradient Boosting characterize information/model dependence. All fixed candidates are reported, including weaker ones.

Three days is primary. Two and four days are matched sensitivities using identical event IDs, endpoint labels, related groups, outer folds and training IDs. Model and horizon choices are not repeatedly optimized using reported evaluation scores.

## Information sets

- A: latest visible log-risk.
- B: 97 explicit safe latest-message fields.
- C: sequence count/span and six causal statistics for risk, miss distance and radial/along-track/cross-track target/chaser position sigmas: mean, population SD, maximum, first-to-latest change, change per visible day and last change (50 fields).
- D: B + C, 147 fields.

Mean, SD and maximum skip missing values. Change, rate and last change use the first, latest and previous visible messages as they are, so they are missing when either endpoint is missing; a one-message history has SD and change 0 and missing rate and last change. Risk has a floor of −30 in the release (many low-risk messages sit there), and risk summaries include those floor values as given.

C includes level information and can equal the latest value for a one-message visible sequence. It is not pure evolution. D−B isolates incremental history for the chosen estimators. A null result does not prove histories contain no useful information for every possible model.

## Splitting and leakage prevention

Five-fold StratifiedGroupKFold, seed 20261005, splits conservative related groups rather than individual messages. Preprocessing fits only each training partition. Absolute dates are anonymized, so the protocol does not claim temporal generalization.

The optional leave-one-mission-out run evaluates A Logistic, B/D Random Forest and B/D HGB at every horizon. Related groups are required to belong to one mission. No training group may overlap the held-out mission. Mission sizes and positive counts are unequal; zero-positive held-out missions have undefined AP/recall. Pooled mission results do not represent a verified daily review queue.

## Fixed models

| Family | Settings |
| --- | --- |
| Logistic Regression | C=1, max_iter=3000, seed=42; training standardization |
| Random Forest | 200 trees, depth≤8, leaf≥10, two workers, seed=42 |
| Histogram Gradient Boosting | 150 iterations, learning rate=.05, leaves≤15, L2=1, no early stopping, seed=42 |

### Objectives and optimization

All three are binary classifiers fitted to the endpoint label without class weights. Scores are `predict_proba` for the positive class.

- **Logistic Regression** minimizes the mean logistic (cross-entropy) loss plus an L2 penalty on the weights (strength 1/C, C=1). It is solved with L-BFGS, a quasi-Newton method, to tolerance 1e-4 or 3,000 iterations. Inputs are standardized on the training fold.
- **Random Forest** grows 200 classification trees, each on a bootstrap sample of the training fold. Each split greedily minimizes Gini impurity over a random √p subset of features, with depth ≤ 8 and leaves of at least 10 events. The predicted probability is the mean of the trees' leaf class fractions. There is no global loss or gradient step.
- **Histogram Gradient Boosting** minimizes binary log loss by adding 150 regression trees in sequence. Each tree is fitted to the gradient and Hessian of the loss at the current predictions (a Newton step), with features binned into at most 255 histogram bins. Each step is shrunk by a learning rate of 0.05, and leaf values carry an L2 penalty of 1.

These settings are fixed before evaluation and are not tuned on evaluation folds.

### Preprocessing

Numeric fields receive training median imputation with missing indicators. Latest log-risk and `history__risk__*` retain their scale; other numeric fields receive signed log1p to soften tails. The object type receives training-fitted category encoding, with unseen categories ignored. IDs are never categorical features.

## Class imbalance

The matched population contains 160 positives out of 8,694 events (1.84%). The fixed models are unweighted and do not synthesize or oversample events. Handling imbalance here means appropriate grouping, supported positive counts, ranking-oriented evaluation and explicit misses/precision, rather than maximizing accuracy or forcing balanced labels.

If weighting/sampling is later investigated, apply it only inside training folds, keep evaluation prevalence unchanged, record it as a different experiment, and assess its effect on calibration. Existing evaluation scores must not become an unacknowledged tuning set.

## Metrics and capacity

Average Precision is primary. Report ROC-AUC, Brier/log loss for binary-endpoint probabilities, and analyst-budget metrics at 1/2/5/10%: reviews, high endpoints captured/missed, final-low reviews, precision, recall, prevalence lift and incremental capture over latest risk. Raw log-risk receives ranking metrics but no Brier/log loss.

`training_prevalence` is the majority-style baseline: every evaluation event gets the training fold's positive rate. It is a probability reference for Brier and log loss. Its score is constant within a fold, so its pooled AP, ROC-AUC and budget figures only reflect differences between folds and should not be read as ranking skill. Majority-class accuracy is 98.2% while capturing no high endpoints.

Capacity is ceil(N × budget). Boundary ties receive their expected label-blind allocation, avoiding label-based sorting. Minimum review fractions for 80/90/95% capture include whole boundary ties. These are retrospective workload curves and cannot be used as evaluation-label-fitted deployment thresholds. A final-low review is not proof of unnecessary work.

For D−B and RF B/D versus latest ranking, report 1,000 paired related-group and 1,000 paired whole-mission bootstrap resamples of saved OOF scores. Reuse the same resamples for each pair. These conditional intervals exclude fitting uncertainty and have no multiplicity adjustment. Report fold results as well as pooled metrics. Mission resampling and model fitting with mission holdout are distinct analyses.

## Optional calibration

At the primary horizon, each outer training fold supplies three inner grouped folds (seed 20261035 + outer fold). Calibrators fit only inner OOF scores and training labels. Platt uses Logistic Regression C=1 on clipped score logits. Isotonic requires at least 50 examples of each class in the outer training set. The raw refit must reproduce the original saved outer scores.

Evaluate raw/Platt/isotonic on outer labels without selecting a method and rescoring those same labels as confirmation. Save training IDs/inner folds and outer provenance. Fixed reliability bins retain counts and descriptive Wilson intervals; they assume independent Bernoulli observations and are imperfect under mission dependence. Tail support can be small even when global Brier improves. These probabilities describe later-message endpoints, not physical collision.

## Final-report extensions

`python -m conjunctions extend` reuses a completed grouped run's matched events, related groups and outer folds, and checks its prediction and input hashes. Each part is a separately recorded experiment; none replaces the fixed models or redefines the primary D−B contrast.

- **weighted**: `class_weight="balanced"` (weights N/(2·N_class)) for all three families on B and D at every cutoff. This is weighted cross-entropy for Logistic Regression and HGB and weighted Gini/leaf proportions for Random Forest. Evaluation prevalence is unchanged; expect worse Brier scores.
- **tuning**: nested selection at the primary cutoff for B and D. Each outer training fold is split into three inner StratifiedGroupKFold folds (seed 20261135 + outer fold); every grid point is scored by pooled inner out-of-fold AP and the winner is refit on the outer training fold. Grids: Logistic C ∈ {0.01, 0.1, 1, 10}; Random Forest depth ∈ {6, 8, 12} × min leaf ∈ {5, 10, 20}; HGB learning rate ∈ {0.05, 0.1} × iterations ∈ {150, 300} × leaves ∈ {7, 15, 31}. Each grid contains the fixed setting. Outer labels never influence selection.
- **ensemble**: predeclared unweighted means of saved main-run probabilities for each information set: all three families (`soft_vote`) and Random Forest + HGB (`tree_vote`). No refitting.
- **ablation**: Random Forest at the primary cutoff, with each of six snapshot groups (`features.snapshot_groups`) removed from B and used alone.

Each extension run writes `*_predictions.csv`, `metrics.csv` and `paired_intervals.csv` (1,000 related-group resamples at the primary cutoff, against the same family's fixed model for weighted/tuned scores and against B Random Forest for ablations and ensembles). Tuning also writes `tuning_selected.csv` and the full inner `tuning_grid.csv`.

## Reproducibility and claims

Run manifests record settings, input/source hashes, package versions and output hashes. Input tables and run names are protected from overwriting. A renamed or reseeded run is not independent validation of this previously explored dataset.

The project can assess retrospective early prioritization and the value of information. It cannot establish actual collisions, avoided manoeuvres, fuel savings, satellite identities, dismissible alerts, future-date performance or a reliably calibrated physical hazard probability. Budget gains need not hold at every capacity; history benefit must be supported by the D−B comparison rather than assumed from feature importance.
