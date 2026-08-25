"""
SHAP explainability for the subtype classifier -- turns "the model said
duplicate_utr" into "the model said duplicate_utr mainly because
n_bank_rows was unusually high and has_orphan_credit was true", which is
what a finance controller actually needs to trust and act on a decision.
"""

import joblib
import numpy as np
import pandas as pd
import shap

from matching_engine import ORDER_FEATURE_COLS

_FRIENDLY_NAMES = {
    "pct_delta": "amount mismatch (% of ledger value)",
    "abs_delta": "amount mismatch (absolute)",
    "n_gateway_rows": "number of gateway settlement legs",
    "n_bank_rows": "number of matched bank credit legs",
    "max_date_delta_lg": "days between order and settlement",
    "max_date_delta_gb": "days between settlement and bank credit",
    "has_orphan_credit": "an unexplained extra bank credit exists",
    "missing_gateway": "no gateway settlement record found",
    "missing_bank": "no bank credit found",
}


class ExceptionExplainer:
    def __init__(self, models_dir="models", background: pd.DataFrame = None):
        self.model = joblib.load(f"{models_dir}/subtype_model.pkl")
        # sklearn's multiclass GradientBoostingClassifier isn't supported by
        # shap's fast TreeExplainer path, so we explain predict_proba directly
        # via the general-purpose (permutation) explainer over a small
        # background sample -- slower per-call, fine for on-demand exception
        # lookups rather than whole-batch scoring.
        if background is None:
            background = pd.DataFrame([{c: 0.0 for c in ORDER_FEATURE_COLS}])
        self.background = shap.sample(background[ORDER_FEATURE_COLS].astype(float), min(20, len(background)))
        self.explainer = shap.Explainer(self.model.predict_proba, self.background)

    def explain(self, feature_row: dict, top_k: int = 3):
        X = pd.DataFrame([feature_row])[ORDER_FEATURE_COLS].astype(float)
        shap_values = self.explainer(X)

        pred_class = self.model.predict(X)[0]
        class_idx = list(self.model.classes_).index(pred_class)
        vals = shap_values.values[0, :, class_idx]

        contribs = sorted(zip(ORDER_FEATURE_COLS, vals), key=lambda x: -abs(x[1]))[:top_k]
        explanation = []
        for feat, val in contribs:
            direction = "pushed toward" if val > 0 else "pushed away from"
            explanation.append({
                "feature": _FRIENDLY_NAMES.get(feat, feat),
                "value": feature_row.get(feat),
                "impact": round(float(val), 4),
                "direction": f"{direction} '{pred_class}'",
            })

        return {"predicted_type": str(pred_class), "top_factors": explanation}
