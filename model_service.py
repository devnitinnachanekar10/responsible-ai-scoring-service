from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "credit_model.joblib"
REF_STATS_PATH = ARTIFACT_DIR / "reference_stats.json"
AUDIT_LOG_PATH = ARTIFACT_DIR / "audit_log.jsonl"

NUMERIC_COLS = [
    "age",
    "annual_income",
    "credit_score",
    "debt_to_income",
    "loan_amount",
    "employment_years",
]
CATEGORICAL_COLS = ["gender", "age_group", "housing_status"]
ALL_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


def _derive_age_group(age: float) -> str:
    if age < 25:
        return "18-24"
    if age < 35:
        return "25-34"
    if age < 50:
        return "35-49"
    return "50+"


def generate_credit_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic credit scoring dataset with sensitive attributes."""
    rng = np.random.default_rng(seed)

    age = rng.integers(19, 68, size=n_samples)
    gender = rng.choice(["Female", "Male", "Non-Binary"], size=n_samples, p=[0.47, 0.48, 0.05])
    housing_status = rng.choice(["Rent", "Mortgage", "Own"], size=n_samples, p=[0.42, 0.38, 0.20])
    annual_income = np.round(rng.lognormal(mean=10.85, sigma=0.45, size=n_samples), 2)
    credit_score = np.clip(rng.normal(loc=685, scale=55, size=n_samples), 480, 850).round(0)
    debt_to_income = np.clip(rng.normal(loc=0.31, scale=0.11, size=n_samples), 0.03, 0.75).round(3)
    loan_amount = np.round(annual_income * np.clip(rng.normal(loc=0.35, scale=0.15, size=n_samples), 0.05, 1.2), 2)
    employment_years = np.clip(rng.exponential(scale=5.0, size=n_samples), 0.0, 35.0).round(1)

    # Creditworthiness propensity (1 = approved / low default risk, 0 = high risk)
    logit = (
        -2.2
        + 0.012 * (credit_score - 650)
        + 0.000015 * (annual_income - 50000)
        - 4.2 * debt_to_income
        - 0.00002 * loan_amount
        + 0.06 * employment_years
        + np.where(housing_status == "Own", 0.35, 0.0)
    )
    prob_approve = 1.0 / (1.0 + np.exp(-logit))
    approved = rng.binomial(n=1, p=prob_approve, size=n_samples)

    df = pd.DataFrame({
        "age": age,
        "age_group": [_derive_age_group(float(a)) for a in age],
        "gender": gender,
        "housing_status": housing_status,
        "annual_income": annual_income,
        "credit_score": credit_score,
        "debt_to_income": debt_to_income,
        "loan_amount": loan_amount,
        "employment_years": employment_years,
        "approved": approved,
    })
    return df


def build_scoring_pipeline() -> Pipeline:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, NUMERIC_COLS),
        ("cat", cat_pipe, CATEGORICAL_COLS),
    ])
    clf = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])


def _compute_explanations(pipeline: Pipeline, df_input: pd.DataFrame) -> list[dict[str, float]]:
    """Compute SHAP values when available, or scaled feature contribution proxies."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(df_input[ALL_FEATURES])
    feat_names = list(preprocessor.get_feature_names_out())

    explanations: list[dict[str, float]] = []
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X_trans)
            if isinstance(shap_vals, list):
                vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
            else:
                vals = np.asarray(shap_vals)
            for row in vals:
                top_idx = np.argsort(np.abs(row))[::-1][:5]
                explanations.append({feat_names[i]: round(float(row[i]), 4) for i in top_idx})
            return explanations
        except Exception:
            pass

    importances = getattr(clf, "feature_importances_", np.ones(len(feat_names)) / max(len(feat_names), 1))
    for row in X_trans:
        contrib = row * importances
        top_idx = np.argsort(np.abs(contrib))[::-1][:5]
        explanations.append({feat_names[i]: round(float(contrib[i]), 4) for i in top_idx})
    return explanations


class ResponsibleAIScoringService:
    def __init__(self) -> None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        self.df_full = generate_credit_dataset()
        self.train_df, self.val_df = train_test_split(
            self.df_full, test_size=0.25, random_state=42, stratify=self.df_full["approved"]
        )
        if MODEL_PATH.exists() and REF_STATS_PATH.exists():
            self.pipeline: Pipeline = joblib.load(MODEL_PATH)
            self.ref_stats: dict[str, Any] = json.loads(REF_STATS_PATH.read_text(encoding="utf-8"))
        else:
            self.train_and_persist()

    def train_and_persist(self) -> None:
        self.pipeline = build_scoring_pipeline()
        self.pipeline.fit(self.train_df[ALL_FEATURES], self.train_df["approved"])

        val_probs = self.pipeline.predict_proba(self.val_df[ALL_FEATURES])[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)

        ref_stats: dict[str, Any] = {
            "baseline_approval_rate": round(float(np.mean(val_preds)), 4),
            "baseline_accuracy": round(float(accuracy_score(self.val_df["approved"], val_preds)), 4),
            "baseline_roc_auc": round(float(roc_auc_score(self.val_df["approved"], val_probs)), 4),
            "numeric_means": {
                col: round(float(self.train_df[col].mean()), 4) for col in NUMERIC_COLS
            },
            "numeric_stds": {
                col: round(float(self.train_df[col].std() + 1e-9), 4) for col in NUMERIC_COLS
            },
        }
        joblib.dump(self.pipeline, MODEL_PATH)
        REF_STATS_PATH.write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")
        self.ref_stats = ref_stats

    def _data_quality_issues(self, record: dict[str, Any]) -> list[str]:
        issues: list[str] = []
        for col in NUMERIC_COLS:
            val = record.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                issues.append(f"missing_{col}")
        if record.get("age", 30) < 18 or record.get("age", 30) > 100:
            issues.append("age_out_of_range")
        if record.get("debt_to_income", 0.3) < 0.0 or record.get("debt_to_income", 0.3) > 1.5:
            issues.append("dti_out_of_range")
        if record.get("annual_income", 50000.0) <= 0:
            issues.append("non_positive_income")
        return issues

    def score_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        age_val = float(payload.get("age", 35))
        record = {
            "age": age_val,
            "age_group": payload.get("age_group") or _derive_age_group(age_val),
            "gender": payload.get("gender", "Male"),
            "housing_status": payload.get("housing_status", "Rent"),
            "annual_income": float(payload.get("annual_income", 55000.0)),
            "credit_score": float(payload.get("credit_score", 680.0)),
            "debt_to_income": float(payload.get("debt_to_income", 0.30)),
            "loan_amount": float(payload.get("loan_amount", 18000.0)),
            "employment_years": float(payload.get("employment_years", 4.0)),
        }
        actual_outcome = payload.get("actual_approved")

        dq_issues = self._data_quality_issues(record)
        df_one = pd.DataFrame([record])
        prob = float(self.pipeline.predict_proba(df_one[ALL_FEATURES])[0, 1])
        pred = int(prob >= 0.5)
        explanations = _compute_explanations(self.pipeline, df_one)[0]

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prediction": pred,
            "approval_probability": round(prob, 4),
            "actual_approved": actual_outcome,
            "data_quality_issues": dq_issues,
            "explanations": explanations,
            "record": record,
        }
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

        return {
            "prediction": pred,
            "decision": "APPROVED" if pred == 1 else "REVIEW_OR_DECLINED",
            "approval_probability": round(prob, 4),
            "explainer": "shap" if HAS_SHAP else "feature_contribution_proxy",
            "top_feature_contributions": explanations,
            "data_quality_issues": dq_issues,
            "audit_logged": True,
        }

    def get_bias_report(self) -> dict[str, Any]:
        """Compute group approval rates and demographic parity differences across sensitive attributes."""
        val = self.val_df.copy()
        val["pred"] = (self.pipeline.predict_proba(val[ALL_FEATURES])[:, 1] >= 0.5).astype(int)

        report: dict[str, Any] = {}
        for attr in ["gender", "age_group"]:
            groups = []
            for grp_val, grp_df in val.groupby(attr):
                rate = float(grp_df["pred"].mean())
                acc = float(accuracy_score(grp_df["approved"], grp_df["pred"]))
                groups.append({
                    "group": str(grp_val),
                    "count": int(len(grp_df)),
                    "approval_rate": round(rate, 4),
                    "accuracy": round(acc, 4),
                })
            rates = [g["approval_rate"] for g in groups] or [0.0]
            dp_diff = round(max(rates) - min(rates), 4)
            report[attr] = {
                "demographic_parity_difference": dp_diff,
                "groups": groups,
            }
        return report

    def get_monitoring_report(self) -> dict[str, Any]:
        """Track prediction drift, data quality issues, and logged performance."""
        events: list[dict[str, Any]] = []
        if AUDIT_LOG_PATH.exists():
            for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))

        total_logged = len(events)
        dq_flagged = sum(1 for e in events if e.get("data_quality_issues"))

        if total_logged > 0:
            live_probs = [e["approval_probability"] for e in events]
            live_preds = [e["prediction"] for e in events]
            live_approval_rate = float(np.mean(live_preds))
            mean_prob = float(np.mean(live_probs))
        else:
            live_approval_rate = self.ref_stats["baseline_approval_rate"]
            mean_prob = self.ref_stats["baseline_approval_rate"]

        prediction_drift = round(abs(live_approval_rate - self.ref_stats["baseline_approval_rate"]), 4)

        labeled_events = [e for e in events if e.get("actual_approved") in (0, 1)]
        if len(labeled_events) >= 2:
            y_true = [int(e["actual_approved"]) for e in labeled_events]
            y_pred = [int(e["prediction"]) for e in labeled_events]
            live_acc: float | None = round(float(accuracy_score(y_true, y_pred)), 4)
        else:
            live_acc = None

        return {
            "reference_metrics": self.ref_stats,
            "live_summary": {
                "total_scored_requests": total_logged,
                "live_approval_rate": round(live_approval_rate, 4),
                "mean_approval_probability": round(mean_prob, 4),
                "prediction_drift_abs": prediction_drift,
                "drift_alert": prediction_drift > 0.15,
                "data_quality_issue_requests": dq_flagged,
                "labeled_live_accuracy": live_acc,
            },
        }
