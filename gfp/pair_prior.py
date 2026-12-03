"""Measured avGFP single-mutant effects and a training-only calibration."""

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

CALIBRATED_SINGLES = "Calibrated singles"
MEASURED_ADDITIVE = "Measured-singles additive null"


@dataclass(frozen=True)
class PairPrior:
    additive: np.ndarray
    calibrated: np.ndarray
    calibration_weight: float


def measured_additive_scores(frame, indices, wt_score):
    singles = frame.loc[frame.depth == 1].set_index("variant_id").score
    return np.asarray(
        [singles[a] + singles[b] - wt_score for a, b in frame.loc[indices, "substitutions"]],
        dtype=float,
    )


def fit_pair_prior(frame, split, wt_score):
    """Fit on double-mutant training labels; choose calibration strength on validation."""
    train_count = len(split.train)
    validation_end = train_count + len(split.validation)
    rows = np.r_[split.train, split.validation, split.test]
    additive = measured_additive_scores(frame, rows, wt_score)

    measured_train = frame.loc[split.train, "score"].to_numpy()
    isotonic = IsotonicRegression(increasing=True, out_of_bounds="clip")
    isotonic.fit(additive[:train_count], measured_train)
    correction = isotonic.predict(additive) - additive

    validation = slice(train_count, validation_end)
    measured_validation = frame.loc[split.validation, "score"].to_numpy()
    weights = np.linspace(0.0, 1.0, 5)
    predictions = additive[validation, None] + correction[validation, None] * weights
    errors = np.abs(predictions - measured_validation[:, None]).mean(axis=0)
    weight = float(weights[errors.argmin()])
    return PairPrior(additive, additive + weight * correction, weight)
