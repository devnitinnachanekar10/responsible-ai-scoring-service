from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.model_service import ResponsibleAIScoringService

app = FastAPI(
    title="Responsible AI Credit Scoring Service",
    version="1.0.0",
    description="Credit scoring REST API with explainability, bias monitoring, drift tracking, and audit logs.",
)

service = ResponsibleAIScoringService()


class CreditApplication(BaseModel):
    age: float = Field(35, ge=18, le=120)
    age_group: str | None = None
    gender: str = Field("Male")
    housing_status: str = Field("Rent")
    annual_income: float = Field(55000.0)
    credit_score: float = Field(680.0)
    debt_to_income: float = Field(0.30)
    loan_amount: float = Field(18000.0)
    employment_years: float = Field(4.0)
    actual_approved: int | None = Field(default=None, ge=0, le=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "responsible-ai-scoring"}


@app.post("/score")
def score_application(payload: CreditApplication) -> dict[str, Any]:
    return service.score_record(payload.model_dump())


@app.get("/metrics/bias")
def bias_metrics() -> dict[str, Any]:
    return service.get_bias_report()


@app.get("/metrics/monitoring")
def monitoring_metrics() -> dict[str, Any]:
    return service.get_monitoring_report()


@app.get("/dashboard", response_class=HTMLResponse)
def bias_dashboard() -> str:
    bias = service.get_bias_report()
    mon = service.get_monitoring_report()
    gender_rows = "".join(
        f"<tr><td>{g['group']}</td><td>{g['count']}</td><td>{g['approval_rate']:.2%}</td><td>{g['accuracy']:.2%}</td></tr>"
        for g in bias["gender"]["groups"]
    )
    age_rows = "".join(
        f"<tr><td>{g['group']}</td><td>{g['count']}</td><td>{g['approval_rate']:.2%}</td><td>{g['accuracy']:.2%}</td></tr>"
        for g in bias["age_group"]["groups"]
    )
    live = mon["live_summary"]
    ref = mon["reference_metrics"]
    return f"""
    <!doctype html>
    <html>
    <head>
      <title>Responsible AI Bias & Monitoring Dashboard</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
        h1, h2 {{ color: #38bdf8; }}
        table {{ border-collapse: collapse; width: 65%; margin-bottom: 1.5rem; }}
        th, td {{ border: 1px solid #334155; padding: 0.6rem; text-align: left; }}
        th {{ background: #1e293b; }}
        .card {{ background: #1e293b; padding: 1rem 1.25rem; border-radius: 8px; margin-bottom: 1.5rem; width: 65%; }}
      </style>
    </head>
    <body>
      <h1>Responsible AI Scoring Service — Bias & Monitoring Dashboard</h1>
      <div class="card">
        <h2>Model & Drift Monitoring</h2>
        <p><strong>Baseline ROC AUC:</strong> {ref['baseline_roc_auc']} | <strong>Baseline Accuracy:</strong> {ref['baseline_accuracy']:.2%}</p>
        <p><strong>Total Scored Requests:</strong> {live['total_scored_requests']} | <strong>Live Approval Rate:</strong> {live['live_approval_rate']:.2%}</p>
        <p><strong>Prediction Drift (abs):</strong> {live['prediction_drift_abs']} | <strong>Drift Alert:</strong> {live['drift_alert']} | <strong>Data Quality Issues:</strong> {live['data_quality_issue_requests']}</p>
      </div>
      <h2>Bias Metrics — Gender (DP Diff: {bias['gender']['demographic_parity_difference']})</h2>
      <table>
        <tr><th>Group</th><th>Count</th><th>Approval Rate</th><th>Accuracy</th></tr>
        {gender_rows}
      </table>
      <h2>Bias Metrics — Age Group (DP Diff: {bias['age_group']['demographic_parity_difference']})</h2>
      <table>
        <tr><th>Group</th><th>Count</th><th>Approval Rate</th><th>Accuracy</th></tr>
        {age_rows}
      </table>
    </body>
    </html>
    """
