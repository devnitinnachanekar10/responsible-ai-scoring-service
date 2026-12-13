# Responsible AI Scoring Service

## Objective
Build and deploy a credit scoring machine learning model as a **FastAPI** REST API with integrated responsible AI safeguards, including feature attribution explainability, fairness/bias monitoring across sensitive attributes (`gender` and `age_group`), prediction drift and data quality tracking, JSONL audit logging, Docker containerization, and a deployment guide.

---

## Key Features & Endpoints
* **`GET /health`** — Returns service health status.
* **`POST /score`** — Scores incoming credit applications, returns approval probability and decision, provides top feature contributions (SHAP when installed, with feature contribution fallback), checks data quality flags, and appends an entry to `artifacts/audit_log.jsonl`.
* **`GET /metrics/bias`** — Computes group approval rates, accuracy, and demographic parity differences across `gender` and `age_group`.
* **`GET /metrics/monitoring`** — Compares live predictions against reference baseline metrics (`ROC AUC`, accuracy, approval rate) and reports prediction drift, drift alerts, data quality flags, and labeled live accuracy.
* **`GET /dashboard`** — Serves an HTML dashboard summarizing drift/monitoring metrics and group fairness tables.

---

## Project Structure
* `app/main.py` — FastAPI application, request schemas, API endpoints, and HTML dashboard
* `app/model_service.py` — Credit scoring pipeline, explainability, fairness calculations, monitoring logic, and audit logging
* `artifacts/credit_model.joblib` — Persisted trained scikit-learn pipeline
* `artifacts/reference_stats.json` — Baseline metrics and reference feature distributions
* `artifacts/audit_log.jsonl` — Append-only audit log of scored requests
* `Dockerfile` — Container build and runtime configuration
* `DEPLOYMENT.md` — Environment setup, security best practices, and rollback strategies

---

## How to Run Locally
1. Install dependencies:
   ```bash
   python -m pip install fastapi uvicorn numpy pandas scikit-learn joblib pydantic
