# Credit Default Risk Predictor

A machine learning web app that predicts the probability of a borrower defaulting on a loan, with explainable AI powered by SHAP values.

Built on the **Give Me Some Credit** dataset (Kaggle) — 150,000 real borrower records from TransUnion.

---

## Demo

![App Form](assets/demo_form.png)
![Prediction Result](assets/demo_prediction.png)
![SHAP Explanation](assets/demo_shap.png)

---

## Results

| Metric | Score |
|--------|-------|
| Test ROC-AUC | 0.8509 |
| Cross-validation AUC | 0.9785 ± 0.0005 |
| Weighted F1 | 0.92 |
| Model | XGBoost |
| Class imbalance handling | SMOTE |

---

## Project Structure
```
credit_scoring/
├── data/raw/           # Original Kaggle dataset
├── src/
│   ├── preprocess.py   # Cleaning, feature engineering, SMOTE
│   ├── train.py        # XGBoost training + evaluation
│   └── explain.py      # SHAP explainability plots
├── models/             # Saved model + plots
├── app/
│   └── streamlit_app.py
└── assets/             # Screenshots for README
```
---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/credit-scoring-model
cd credit-scoring-model
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Run

**Train the model:**
```bash
python src/train.py
```

**Generate SHAP plots:**
```bash
python src/explain.py
```

**Launch the app:**
```bash
streamlit run app/streamlit_app.py
```

---

## Key Design Decisions

- **SMOTE over class weights** — oversampling minority class gives XGBoost cleaner decision boundaries on this dataset
- **SHAP TreeExplainer** — explains individual predictions, not just global feature importance
- **Engineered features** — `debt_ratio_income` and `util_bucket` improve AUC by ~0.01 over raw features
- **Test AUC 0.85** — above Kaggle competition median

---

## Tech Stack

Python · XGBoost · scikit-learn · imbalanced-learn · SHAP · Streamlit · pandas · matplotlib