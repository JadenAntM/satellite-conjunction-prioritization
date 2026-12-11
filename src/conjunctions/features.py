"""Fixed latest-message and causal-history information partitions."""

import re

import numpy as np
import pandas as pd

from .schema import HISTORY_FIELDS, LATEST_FIELDS

STATISTICS = ("mean", "std", "max", "change", "rate", "last_change")
HISTORY_COLUMNS = ("visible_count", "visible_span_days") + tuple(
    f"history__{field}__{stat}" for field in HISTORY_FIELDS for stat in STATISTICS
)
SNAPSHOT_COLUMNS = tuple(f"latest__{field}" for field in LATEST_FIELDS)


def feature_columns(information):
    """Allowlist features; never select unknown input columns by a prefix alone."""
    if information == "A":
        return ["latest__risk"]
    if information == "B":
        return list(SNAPSHOT_COLUMNS)
    if information == "C":
        return list(HISTORY_COLUMNS)
    if information == "D":
        return list(SNAPSHOT_COLUMNS + HISTORY_COLUMNS)
    raise ValueError(f"Unknown information set: {information}")


def summarize_history(visible):
    latest = visible.iloc[-1]
    span = float(visible.time_to_tca.iloc[0] - latest.time_to_tca)
    row = {"visible_count": len(visible), "visible_span_days": span}
    for field in HISTORY_FIELDS:
        values = pd.to_numeric(visible[field], errors="coerce").to_numpy(dtype=float, copy=True)
        values[~np.isfinite(values)] = np.nan
        valid = values[np.isfinite(values)]
        prefix = f"history__{field}__"
        row[prefix + "mean"] = float(valid.mean()) if len(valid) else np.nan
        row[prefix + "std"] = float(valid.std()) if len(valid) else np.nan
        row[prefix + "max"] = float(valid.max()) if len(valid) else np.nan
        row[prefix + "change"] = values[-1] - values[0]
        row[prefix + "rate"] = (values[-1] - values[0]) / span if span > 0 else np.nan
        row[prefix + "last_change"] = values[-1] - values[-2] if len(values) >= 2 else np.nan
    return row


COVARIANCE_TERM = re.compile(r"c[rtn](dot)?_[rtn](dot)?$")
SNAPSHOT_GROUPS = ("risk estimate", "encounter geometry", "position/velocity uncertainty",
                   "orbit-determination quality", "object and orbit properties", "time to TCA")


def snapshot_group(column):
    """Assign a latest-message field to one interpretable family for group ablations."""
    field = column.replace("latest__", "")
    if field in ("risk", "max_risk_estimate", "max_risk_scaling"):
        return "risk estimate"
    if field == "time_to_tca":
        return "time to TCA"
    if field in ("miss_distance", "relative_speed", "mahalanobis_distance", "geocentric_latitude",
                 "azimuth", "elevation") or field.startswith("relative_"):
        return "encounter geometry"
    # Covariance terms are c<axis>[dot]_<axis>[dot] (e.g. c_crdot_t). Anchored so the
    # radiation-pressure coefficient *_cr_area_over_mass stays an object/orbit property.
    if "sigma" in field or "covariance" in field or COVARIANCE_TERM.match(field[2:]):
        return "position/velocity uncertainty"
    if any(x in field for x in ("lastob", "od_span", "obs_", "residuals", "weighted_rms", "sedr")):
        return "orbit-determination quality"
    return "object and orbit properties"


def snapshot_groups():
    groups = {name: [] for name in SNAPSHOT_GROUPS}
    for column in SNAPSHOT_COLUMNS:
        groups[snapshot_group(column)].append(column)
    return groups
