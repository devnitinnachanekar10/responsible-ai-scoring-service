# Deployment Guide — Responsible AI Scoring Service

## 1. Environment Setup
- **Local / Python Setup:** Install required dependencies (`fastapi`, `uvicorn`, `numpy`, `pandas`, `scikit-learn`, `joblib`, and `pydantic`; optional: `shap`).
- **Run Service Locally:**
  ```bash
  python -m uvicorn app.main:app --reload --port 8000