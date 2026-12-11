# External evaluation and response to TA feedback

The progress-report feedback correctly states that all ESA events have already been explored. Repartitioning those events, selecting a new random seed, holding out missions after prior exploration, or duplicating training rows cannot supply an untouched final test. The current evidence therefore remains exploratory internal validation.

A bounded source check on 9 December 2026 did not identify a ready-to-use untouched data release with the complete histories, endpoint labels and fields required by this pipeline. This is a statement about the sources checked and access available to this project. It is not a claim that suitable private or future data do not exist.

| Candidate | Evidence checked | Decision for this submission |
| --- | --- | --- |
| ESA Zenodo record 4463683 | Official version 1 contains anonymized 2015–2019 histories and the previously withheld competition labels. https://zenodo.org/records/4463683 | Already explored by this project. Reusing its original competition split would not restore independence. |
| OneWeb/Slingshot 2023–2024 CDMs discussed by Olson et al. | The published study's Data Availability section says the histories are not openly available and that access is restricted or by request. The study also targets high covariance and uses licensed contextual data. https://doi.org/10.1007/s40295-025-00549-9 | A plausible future external source, but the project has not obtained or audited the underlying histories. No evaluation score is claimed for it. |
| NASA CARA research data | The public NASA publication describes historical CDM research, but its landing page provides a paper rather than a compatible labeled data archive. https://ntrs.nasa.gov/citations/20250008251 | Publication access alone does not provide an external test cohort. |
| Space-Track CDM API | Official documentation describes CDM access and rates, and protected API sections require login. https://www.space-track.org/documentation | No authenticated complete CDM histories have been supplied to this project. Public availability of some current messages would still require a schema, history-completeness and final-endpoint audit before evaluation. |

## What a qualified external test would require

1. Obtain permission and a source with new events, full message histories, unambiguous timing, a final pre-TCA endpoint and a license permitting this use.
2. Check schema compatibility and units. Reconstruct only the retained safe fields and the predefined event/endpoint contract. Document missingness and excluded events. Check event or object overlap against the explored data where identifiers permit it.
3. Fix the model family, features, training data, preprocessing, calibration, budgets and metrics before inspecting the external outcomes. Train using the explored development data and save the model and source hashes.
4. Freeze the accepted external cohort and evaluate it once. Report AP, prevalence, budget confusion counts, mission/source breakdowns and suitable dependence-aware uncertainty. Any model change after viewing those results requires another fresh evaluation source.

The reported mission-holdout analysis remains useful as a different partition of the explored population. Its pooled scores are domain-sensitivity evidence, and its cluster bootstrap intervals condition on the fitted predictions. Neither procedure establishes chronological deployment performance.

## Augmentation response

The project adds a recorded random-oversampling control. It duplicates complete positive training rows to a fixed 10% positive rate inside each outer fold, with seed 20261209 plus the fold index. Evaluation rows, label prevalence, related groups and fold assignments stay at their observed values. Random Forest and HGB B/D are compared against their fixed unsampled counterparts at three days. The data are resampled before the training-only preprocessing fit.

This control varies the learning emphasis without constructing new physical states. It supplies no additional independent positive encounters. The raw output probabilities may reflect the altered training prevalence, so Brier/log loss are assessed along with AP and capture. Synthetic perturbations of covariance or geometry would need their own validated physical and label-preservation assumptions. The comparison is fixed before inspecting its scores and all four results are reported, including weaker results.

Class balancing and random oversampling are distinct experiments. The existing `weighted` extension changes class weights, while `oversampling` changes which training rows are repeated. Their results remain exploratory because the overall benchmark has already been examined.
