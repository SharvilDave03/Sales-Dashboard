# AI Sales Intelligence Dashboard (Python + ML + Streamlit)

This repo contains an end-to-end, portfolio-ready project:
- Generate or load sales opportunities data
- Train an ML model to predict **win probability**
- Explain predictions with simple feature contributions
- Serve predictions in a **Streamlit** dashboard

## 1) Setup

### Option A: Local (recommended)
```bash
python -m venv .venv
# mac/linux:
source .venv/bin/activate
# windows:
# .venv\Scripts\activate

pip install -r requirements.txt
```

## 2) Quickstart

### Generate sample data
```bash
python src/data/make_sample_data.py --rows 5000 --out data/opportunities.csv
```

### Train model
```bash
python src/model/train.py --data data/opportunities.csv --out models
```

### Run the Streamlit app
```bash
streamlit run app.py
```

The app will:
- load the trained model from `models/`
- let you upload a CSV or use the sample data
- predict win probabilities
- show a leaderboard + per-deal explanations

## 3) Project layout

- `app.py` Streamlit UI
- `src/data/make_sample_data.py` creates realistic-ish opportunity data
- `src/model/train.py` trains a model and saves artifacts
- `src/model/predict.py` shared inference utilities
- `models/` saved model + metadata
- `data/` sample input data

## 4) Portfolio tips

Add to your resume as:
> Built an end-to-end ML pipeline in Python to predict B2B deal win probability and deployed an interactive Streamlit dashboard for stakeholders.

Add screenshots + a short Loom demo to your GitHub README.
