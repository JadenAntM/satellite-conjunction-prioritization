import json

import numpy as np
import pandas as pd
import pytest

from conjunctions.archive import sha256
from conjunctions.extensions import oversample_training
from conjunctions.final_analysis import extension_scores, split_table, subgroup_tables
from conjunctions.metrics import confusion_at_budget


def test_confusion_counts_share_boundary_ties_and_preserve_population():
    result = confusion_at_budget([1, 0, 1, 0], [.9, .9, .3, .1], .25)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (.5, .5, 1.5, 1.5)
    assert result["tp"] + result["fp"] + result["fn"] + result["tn"] == 4
    assert result["f1"] == pytest.approx(1 / 3)


def test_subgroup_capture_uses_global_queue_instead_of_new_subset_budget():
    events = pd.DataFrame({"label": [0, 1, 1, 0], "latest_risk": [-5., -8., -7., -9.],
                           "B_random_forest": [.9, .8, .7, .6]})
    metrics, captures = subgroup_tables(events, ["B_random_forest"])
    below = captures[(captures.subgroup == "below_alert_threshold") & (captures.global_budget == .05)].iloc[0]
    assert below.hits == 0 and below.expected_reviews == 0 and below.missed == 2
    # Within-subgroup ranking has a separate budget and therefore a different capture count.
    assert metrics[metrics.subgroup == "below_alert_threshold"].iloc[0].top5_hits == 1


def test_oversampling_only_duplicates_training_rows():
    train = pd.DataFrame({"event_id": np.arange(100), "label": [1] * 2 + [0] * 98,
                          "feature": np.arange(100) * 3})
    sampled = oversample_training(train, seed=7)
    pd.testing.assert_frame_equal(sampled, oversample_training(train, seed=7))
    assert set(sampled.event_id) == set(train.event_id)
    assert sampled.label.sum() / len(sampled) >= .10
    assert (sampled[sampled.label == 0].event_id.value_counts() == 1).all()
    original = train.set_index("event_id")
    assert (sampled.feature.to_numpy() == original.loc[sampled.event_id, "feature"].to_numpy()).all()


def test_extensions_reject_same_size_but_wrong_event_labels(tmp_path):
    main = pd.DataFrame({"event_id": [1, 2], "evaluation_group": [1, 2], "mission_id": [1, 1],
                         "label": [1, 0], "fold": [0, 1], "cutoff": [3, 3]})
    part = main.assign(label=[0, 1], B_random_forest_balanced=[.1, .9])
    part.to_csv(tmp_path / "weighted_predictions.csv", index=False)
    info = {"completed_utc": "2026-12-09", "main_prediction_sha256": "anchor",
            "prediction_sha256": {"weighted_predictions.csv": sha256(tmp_path / "weighted_predictions.csv")}}
    (tmp_path / "manifest.json").write_text(json.dumps(info))
    with pytest.raises(AssertionError):
        extension_scores(tmp_path, main, {"prediction_sha256": "anchor"})


def test_split_summary_rejects_related_group_leakage():
    data = pd.DataFrame({"cutoff": [3, 3], "fold": [0, 1], "evaluation_group": [1, 1],
                         "mission_id": [1, 1], "label": [0, 1]})
    with pytest.raises(ValueError, match="groups cross"):
        split_table(data, "event")
