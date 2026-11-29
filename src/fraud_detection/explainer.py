from __future__ import annotations
import numpy as np
import pandas as pd
import xgboost as xgb
from .features import validate_features
from .predictor import FraudPredictor


class FraudExplainer:
    def __init__(self, predictor: FraudPredictor, n_jobs: int = 2):
        self.predictor = predictor
        self.preprocessor = predictor.model.named_steps["preprocessor"]
        self.classifier = predictor.model.named_steps["classifier"]
        self.names = self.preprocessor.get_feature_names_out().tolist()
        full = self.classifier.get_booster()
        last = getattr(self.classifier, "best_iteration", full.num_boosted_rounds() - 1)
        self.booster = full[:last + 1]
        self.booster.set_param({"nthread": n_jobs})
        self.groups = {c: [i for i, name in enumerate(self.names) if name.startswith("type_")] if c == "type" else [self.names.index(c)] for c in predictor.feature_columns}
        if sorted(i for ids in self.groups.values() for i in ids) != list(range(len(self.names))) or not all(self.groups.values()):
            raise ValueError("Unexpected transformed feature mapping")

    def explain(self, features: pd.DataFrame, top_n: int = 5) -> list[dict]:
        if not isinstance(top_n, int) or not 1 <= top_n <= len(self.groups):
            raise ValueError("top_n must be between 1 and 12")
        X = validate_features(features)
        if X.empty:
            return []
        processed = self.preprocessor.transform(X)
        matrix = xgb.DMatrix(processed, feature_names=self.names)
        contrib = self.booster.predict(matrix, pred_contribs=True)
        base = contrib[:, -1]
        values = contrib[:, :-1]
        margins = self.classifier.predict(processed, output_margin=True)
        np.testing.assert_allclose(base + values.sum(axis=1), margins, rtol=1e-5, atol=1e-4)
        grouped = np.column_stack([values[:, ids].sum(axis=1) for ids in self.groups.values()])
        np.testing.assert_allclose(grouped.sum(axis=1), values.sum(axis=1), rtol=1e-5, atol=1e-4)
        results = self.predictor.predict(X).to_dict("records")
        for i, result in enumerate(results):
            factors = []
            for j, feature in enumerate(self.groups):
                val = X.iloc[i][feature]
                val = None if pd.isna(val) else val.item() if isinstance(val, np.generic) else val
                contribution = float(grouped[i, j])
                factors.append({"feature": feature, "feature_value": val, "shap_value": contribution, "direction": "increases_risk" if contribution > 0 else "decreases_risk" if contribution < 0 else "neutral"})
            factors.sort(key=lambda f: abs(f["shap_value"]), reverse=True)
            result.update(explanation_method="TreeSHAP", explanation_units="raw_log_odds", baseline_raw_log_odds=float(base[i]), raw_log_odds=float(margins[i]), decision_threshold=self.predictor.decision_threshold, top_contributing_features=factors[:top_n], remaining_shap_contribution=float(sum(f["shap_value"] for f in factors[top_n:])))
        return results
