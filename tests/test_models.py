import numpy as np
import pytest

from conjunctions.calibration import fit_calibrators
from conjunctions.data import build_events, clean_messages
from conjunctions.models import make_model


def test_preprocessing_never_refits_on_evaluation_data(messages):
    data = build_events(clean_messages(messages)[0], 2)
    estimator = make_model("logistic", "A")
    estimator.fit(data, data.label)
    scaler = estimator.named_steps["features"].named_transformers_["plain"].named_steps["scale"]
    mean = scaler.mean_.copy()
    estimator.predict_proba(data.assign(latest__risk=99999.))
    np.testing.assert_array_equal(mean, scaler.mean_)
    np.testing.assert_array_equal(mean, [-7.])


@pytest.mark.parametrize("family", ["logistic", "random_forest", "hgb"])
def test_snapshot_pipeline_accepts_unseen_object_type(messages, family):
    data = build_events(clean_messages(messages)[0], 2)
    estimator = make_model(family, "B")
    estimator.fit(data, data.label)
    score = estimator.predict_proba(data.assign(latest__c_object_type="PAYLOAD"))[:, 1]
    assert np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()


def test_calibrator_support_gate_and_raw_probability_preserved():
    labels = np.tile([0, 1], 60)
    inner = np.where(labels == 1, .4, .1)
    outer = np.array([.05, .2, .5])
    calibrated = fit_calibrators(inner, labels, outer)
    assert set(calibrated) == {"raw", "platt", "isotonic"}
    np.testing.assert_array_equal(calibrated["raw"], outer)
    assert np.isfinite(calibrated["platt"]).all()
    assert "isotonic" not in fit_calibrators(inner[:80], labels[:80], outer)


@pytest.mark.parametrize("family", ["logistic", "random_forest", "hgb"])
def test_balanced_option_sets_class_weight_and_defaults_stay_unweighted(family):
    assert make_model(family, "B").named_steps["estimator"].class_weight is None
    assert make_model(family, "B", balanced=True).named_steps["estimator"].class_weight == "balanced"


def test_column_override_and_params_reach_the_pipeline():
    estimator = make_model("random_forest", "B", columns=["latest__risk", "latest__miss_distance"],
                           params={"max_depth": 3})
    assert estimator.named_steps["estimator"].max_depth == 3
    assert estimator.named_steps["estimator"].n_estimators == 200
    routed = [c for _, _, cols in estimator.named_steps["features"].transformers for c in cols]
    assert sorted(routed) == ["latest__miss_distance", "latest__risk"]
