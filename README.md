# Hotel Booking Cancellation — Streamlit App

Predicts whether a hotel booking will be cancelled, using a Random Forest trained on real data
(ROC-AUC ~0.84, recall ~0.76). Includes a dashboard, a prediction form, and manager recommendations.

## Files
- `app.py` — the Streamlit application
- `rf_model.pkl` — trained Random Forest (best model, real data)
- `feature_columns.json` — training feature order (for input alignment)
- `model_metrics.json` — metrics shown in the app
- `dashboard_stats.json` — pre-computed stats for the dashboard charts
- `requirements.txt` — dependencies
- `app_dashboard.png`, `app_predict.png` — screenshots

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501  (stop with Ctrl+C).

## Deploy a free public link (Streamlit Community Cloud)
1. Put all files in this folder into a public GitHub repo.
2. Go to https://share.streamlit.io , sign in with GitHub.
3. New app -> pick the repo, set main file to `app.py`, Deploy.
4. You get a shareable URL like `https://<your-app>.streamlit.app`.
