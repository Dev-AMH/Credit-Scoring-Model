# 💳 Credit Scoring Model Analyzer

A complete credit scoring web application where **Logistic Regression, Decision Tree,
and Random Forest are implemented entirely from scratch** in Python/NumPy — no
scikit-learn, no external AI APIs.

---

## 🧠 What's implemented from scratch

| Component | File | Details |
|---|---|---|
| Logistic Regression | `models/logistic_regression.py` | Batch gradient descent, sigmoid, L2 regularization |
| Decision Tree | `models/decision_tree.py` | CART algorithm, Gini impurity, recursive splitting |
| Random Forest | `models/random_forest.py` | Bagging + random feature subsets of Decision Trees |
| Preprocessing | `utils/preprocessing.py` | Mean/median imputation, label encoding, StandardScaler, train/test split |
| Metrics | `utils/metrics.py` | Accuracy, Precision, Recall, F1, Confusion Matrix, ROC Curve, ROC AUC |

The only external libraries used are **NumPy** (array math), **Pandas** (data
handling), **Plotly** (charts), and **Streamlit** (UI) — none of these implement
the ML algorithms themselves.

---

## 📁 Project Structure

```
credit-scoring-streamlit/
├── app.py                      ← Main Streamlit app
├── requirements.txt            ← Python dependencies
├── README.md
├── data/
│   └── sample_credit_data.csv  ← Example dataset
├── models/
│   ├── __init__.py
│   ├── logistic_regression.py  ← Logistic Regression from scratch
│   ├── decision_tree.py         ← Decision Tree (CART) from scratch
│   └── random_forest.py         ← Random Forest from scratch
└── utils/
    ├── __init__.py
    ├── preprocessing.py         ← Imputation, encoding, scaling, split
    └── metrics.py                ← All evaluation metrics
```

---

## 🚀 Run Locally

```bash
# 1. Clone / unzip the project, then cd into it
cd credit-scoring-streamlit

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this project to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"**.
4. Select your repository, branch, and set the main file path to:
   ```
   app.py
   ```
5. Click **Deploy**. Streamlit Cloud will automatically install `requirements.txt`
   and launch your app.

That's it — no API keys, no backend server, no extra configuration needed.

---

## 📊 How to Use the App

1. **Upload a CSV** dataset (or click "Use Demo Dataset" to try it instantly).
2. Review the **Dataset Overview** — rows, columns, missing values, data types.
3. Select the **target column** (the binary label to predict, e.g. `default`,
   `creditworthy`, `loan_status`).
4. Explore **Feature Analysis** — histograms, correlation heatmap, box plots,
   class balance pie chart.
5. Click **🚀 Train All Models** — trains Logistic Regression, Decision Tree,
   and Random Forest simultaneously (with a live progress bar).
6. Review:
   - **Model Training Results** — Accuracy, Precision, Recall, F1, ROC AUC,
     Confusion Matrix per model
   - **ROC Curve Comparison** — all 3 models on one chart
   - **Model Comparison** — ranked table with 🏆 winner badge + bar charts
   - **Feature Importance** — per-model importance rankings
7. Use the **Prediction** section to enter applicant details and get:
   - Creditworthy / Not Creditworthy verdict
   - Confidence %
   - Risk Score (0–100)
   - SHAP-style feature contribution bars
8. **Download**:
   - Model metrics as CSV
   - The best-performing trained model as `.pkl`
   - Full results as JSON

---

## 📋 Dataset Requirements

- CSV file with a header row
- A **binary** target column (exactly 2 unique values), e.g.:
  - `default`: 0 / 1
  - `credit_risk`: good / bad
  - `loan_status`: approved / rejected
- Any mix of numeric and categorical feature columns
- Missing values are automatically imputed

### Example schema (included demo / `data/sample_credit_data.csv`)

```
age, income, loan_amount, credit_history, employment_years, debt_ratio, num_accounts, default
```

---

## ⚙️ Tunable Settings (Sidebar)

| Setting | Affects |
|---|---|
| Missing value imputation (mean/median) | Preprocessing |
| Decision Tree / Random Forest max depth | Tree complexity |
| Min samples to split | Overfitting control |
| Number of trees (Random Forest) | Ensemble size |
| Logistic Regression iterations & learning rate | Gradient descent convergence |

---

## 🔒 Notes

- All computation happens **locally / server-side in Python** — nothing is sent
  to any third-party AI API.
- Datasets are processed in memory only and are not persisted.
- For very large datasets (>50k rows), increase the iteration count cautiously —
  the from-scratch Decision Tree / Random Forest are recursive Python implementations
  and may be slower than optimized C-based libraries.

---

## 📄 License

MIT — free to use, modify, and deploy.
