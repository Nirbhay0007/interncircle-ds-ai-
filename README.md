# Data Science & AI Internship — InternCircle (`IC-2026-615AD3D2FF055E36`)

Complete portfolio of all 5 Data Science & AI internship projects for **InternCircle**, structured for mentor review and deployment.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── project_01_eda_titanic/
│   └── titanic_eda.ipynb
├── project_02_data_visualization/
│   ├── charts/
│   │   └── tips_overview.png
│   └── visualization.ipynb
├── project_03_sales_churn_analysis/
│   ├── business_brief.md
│   ├── charts/
│   │   ├── monthly_revenue_trend.png
│   │   └── category_and_pareto.png
│   └── churn_sales_analysis.ipynb
├── project_04_ml_classifier/
│   ├── charts/
│   │   ├── confusion_matrix.png
│   │   └── depth_overfitting.png
│   ├── models/
│   │   └── model.joblib
│   └── ml_pipeline.ipynb
└── project_05_ml_web_app/
    ├── app.py
    ├── model.joblib
    └── requirements.txt
```

## Projects Overview

1. **Project 01 — Exploratory Data Analysis (EDA) on Titanic** ([`project_01_eda_titanic/titanic_eda.ipynb`](project_01_eda_titanic/titanic_eda.ipynb))
   - Answers 3 core survival questions using Pandas (`shape`, `head`, `info`, `describe`, missing-value imputation, duplicate checks, and `groupby` aggregations).
2. **Project 02 — Data Visualization with Matplotlib & Seaborn** ([`project_02_data_visualization/visualization.ipynb`](project_02_data_visualization/visualization.ipynb))
   - 2×2 visual storytelling dashboard on the `tips` dataset (histogram, box plot, scatter plot, and annotated correlation heatmap) saved at 150 DPI.
3. **Project 03 — Customer Churn / Sales Trend Analysis** ([`project_03_sales_churn_analysis/churn_sales_analysis.ipynb`](project_03_sales_churn_analysis/churn_sales_analysis.ipynb))
   - End-to-end e-commerce order analysis with date feature engineering, month-over-month growth, category pivot tables, Pareto top-10% customer revenue share, and a one-page business brief ([`business_brief.md`](project_03_sales_churn_analysis/business_brief.md)).
4. **Project 04 — First Machine Learning Classifier** ([`project_04_ml_classifier/ml_pipeline.ipynb`](project_04_ml_classifier/ml_pipeline.ipynb))
   - Stratified 80/20 split, majority-class baseline comparison, `DecisionTreeClassifier`, confusion matrix, overfitting sweep across `max_depth` 1–12, and exported `model.joblib`.
5. **Project 05 — Interactive ML Web App (Streamlit)** ([`project_05_ml_web_app/app.py`](project_05_ml_web_app/app.py))
   - Loads `model.joblib` with `@st.cache_resource`, provides interactive widgets (`pclass`, `sex`, `age`, `fare`), and displays predicted survival probability with graceful error handling.

## Quick Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run the Streamlit app locally:

```bash
streamlit run project_05_ml_web_app/app.py
```
