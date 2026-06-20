from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


DEFAULT_MARKERS = ("gyrA", "parC", "qnr", "aac(6')-Ib-cr")


def rule_marker_columns(
    feature_columns: Iterable[str],
    markers: Iterable[str] | None = DEFAULT_MARKERS,
) -> list[str]:
    if markers is None:
        markers = DEFAULT_MARKERS
    marker_terms = tuple(marker.lower() for marker in markers)
    return [
        column
        for column in feature_columns
        if any(marker in column.lower() for marker in marker_terms)
    ]


def predict_rule_based(
    X: pd.DataFrame,
    markers: Iterable[str] | None = DEFAULT_MARKERS,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict resistance when any configured marker feature is present."""
    marker_cols = rule_marker_columns(X.columns, markers)
    if not marker_cols:
        labels = np.zeros(len(X), dtype=int)
    else:
        labels = (X[marker_cols].fillna(0).astype(float).sum(axis=1) > 0).astype(int).to_numpy()
    probabilities = labels.astype(float)
    return labels, probabilities
