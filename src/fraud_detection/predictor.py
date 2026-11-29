from __future__ import annotations
from pathlib import Path
from collections.abc import Mapping
import json
import joblib
import numpy as np
import pandas as pd
from .features import FEATURE_COLUMNS, validate_features


def probability_to_logit(probabilities, epsilon: float) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if not 0 < epsilon < .5 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities or epsilon")
    p = np.clip(p, epsilon, 1 - epsilon)
    return np.log(p / (1 - p)).reshape(-1, 1)


def assign_risk_tier(probabilities, medium: float, high: float) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if not 0 <= medium <= high <= 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability or risk thresholds")
    return np.select([p >= high, p >= medium], ["High Risk", "Medium Risk"], default="Low Risk")


class FraudPredictor:
    """Load one trusted local artifact; never load user-supplied pickle/joblib files."""
    def __init__(self, artifact: Mapping):
        keys = {"model", "calibrator", "feature_columns", "logit_epsilon", "decision_threshold", "high_risk_threshold"}
        if not isinstance(artifact, Mapping) or not keys.issubset(artifact):
            raise ValueError("Incompatible fraud model artifact: required keys missing")
        if tuple(artifact["feature_columns"]) != FEATURE_COLUMNS:
            raise ValueError("Artifact feature contract does not match Notebook 02")
        self.model = artifact["model"]
        self.calibrator = artifact["calibrator"]
        self.feature_columns = FEATURE_COLUMNS
        self.epsilon = float(artifact["logit_epsilon"])
        self.decision_threshold = float(artifact["decision_threshold"])
        self.high_risk_threshold = float(artifact["high_risk_threshold"])
        for estimator in (self.model, self.calibrator):
            if not callable(getattr(estimator, "predict_proba", None)) or list(getattr(estimator, "classes_", [])) != [0, 1]:
                raise ValueError("Expected fitted binary classifier with class order [0, 1]")
        probability_to_logit([0.5], self.epsilon)
        assign_risk_tier([0.5], self.decision_threshold, self.high_risk_threshold)

    @classmethod
    def load(cls, path: str | Path, policy_path: str | Path | None = None) -> FraudPredictor:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing model artifact: {path}. Generate it locally with Notebook 06.")
        obj = cls(joblib.load(path))
        if policy_path is not None:
            policy = json.loads(Path(policy_path).read_text())
            if tuple(policy["feature_columns"]) != obj.feature_columns:
                raise ValueError("Policy feature contract mismatch")
            for key, value in (("decision_threshold", obj.decision_threshold), ("high_risk_threshold", obj.high_risk_threshold), ("logit_epsilon", obj.epsilon)):
                if float(policy[key]) != value:
                    raise ValueError(f"Artifact and policy disagree on {key}")
            if policy.get("calibration_method") != "sigmoid_logit":
                raise ValueError("Unsupported calibration method")
            for key, value in (("calibration_coefficient", obj.calibrator.coef_[0][0]), ("calibration_intercept", obj.calibrator.intercept_[0])):
                if float(policy[key]) != float(value):
                    raise ValueError(f"Artifact and policy disagree on {key}")
        return obj

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        X = validate_features(features)
        if X.empty:
            return pd.DataFrame({"raw_probability": pd.Series(dtype=float), "fraud_probability": pd.Series(dtype=float), "risk_tier": pd.Series(dtype=str), "requires_investigation": pd.Series(dtype=bool)}, index=X.index)
        raw = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)
        calibrated = self.calibrator.predict_proba(probability_to_logit(raw, self.epsilon))[:, 1]
        tiers = assign_risk_tier(calibrated, self.decision_threshold, self.high_risk_threshold)
        return pd.DataFrame({"raw_probability": raw, "fraud_probability": calibrated, "risk_tier": tiers, "requires_investigation": calibrated >= self.decision_threshold}, index=X.index)

    def predict_one(self, features: Mapping) -> dict:
        return self.predict(pd.DataFrame([features])).to_dict("records")[0]
