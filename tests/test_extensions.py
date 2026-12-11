import numpy as np
import pandas as pd

from conjunctions.extensions import GRIDS, grid, run_ensemble
from conjunctions.features import SNAPSHOT_COLUMNS, SNAPSHOT_GROUPS, snapshot_groups


def test_snapshot_groups_partition_the_snapshot_exactly():
    groups = snapshot_groups()
    assert tuple(groups) == SNAPSHOT_GROUPS
    flat = [c for cols in groups.values() for c in cols]
    assert sorted(flat) == sorted(SNAPSHOT_COLUMNS) and len(flat) == len(set(flat))
    assert groups["risk estimate"] == ["latest__risk", "latest__max_risk_estimate", "latest__max_risk_scaling"]


def test_area_over_mass_coefficients_are_object_properties_not_covariances():
    groups = snapshot_groups()
    for side in "tc":
        assert f"latest__{side}_cr_area_over_mass" in groups["object and orbit properties"]
        assert f"latest__{side}_cd_area_over_mass" in groups["object and orbit properties"]
        assert f"latest__{side}_crdot_t" in groups["position/velocity uncertainty"]
        assert f"latest__{side}_ct_r" in groups["position/velocity uncertainty"]
    # 22 sigma/covariance terms per object: 6 sigmas, 15 correlations, 1 determinant.
    assert len(groups["position/velocity uncertainty"]) == 44
    assert len(groups["object and orbit properties"]) == 19


def test_grids_are_small_and_contain_the_fixed_defaults():
    assert len(grid("logistic")) == 4 and len(grid("random_forest")) == 9 and len(grid("hgb")) == 12
    assert {"max_depth": 8, "min_samples_leaf": 10} in grid("random_forest")
    assert {"learning_rate": .05, "max_iter": 150, "max_leaf_nodes": 15} in grid("hgb")
    assert 1 in GRIDS["logistic"]["C"]


def test_ensembles_are_unweighted_means_of_saved_probabilities():
    main = pd.DataFrame({"event_id": [1, 2], "evaluation_group": [1, 2], "mission_id": [1, 1], "label": [0, 1],
                         "fold": [0, 1], "cutoff": [3, 3], "latest_risk": [-9., -5.],
                         "B_logistic": [.1, .4], "B_random_forest": [.2, .5], "B_hgb": [.3, .9]})
    out = run_ensemble(main)
    np.testing.assert_allclose(out.B_soft_vote, [.2, .6])
    np.testing.assert_allclose(out.B_tree_vote, [.25, .7])
    assert "A_soft_vote" not in out


def test_selected_parameters_keep_grid_types(monkeypatch):
    import conjunctions.extensions as ext
    train = pd.DataFrame({"label": np.tile([0, 1], 30), "evaluation_group": np.arange(60)})
    monkeypatch.setattr(ext, "fit_scores", lambda tr, te, family, information, params: np.full(len(te), params["max_depth"] / 100))
    monkeypatch.setattr(ext, "average_precision_score", lambda y, s: -abs(s[0] - .08))
    params, table = ext.select_params(train, "random_forest", "B", seed=1)
    assert params == {"max_depth": 8, "min_samples_leaf": 5} and isinstance(params["max_depth"], int)
    assert len(table) == 9
