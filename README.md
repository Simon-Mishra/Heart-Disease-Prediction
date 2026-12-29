# Heart Disease Prediction Using Machine Learning
### SVM, Random Forest and Logistic Regression

Predicts whether a patient has heart disease (1) or not (0) from 13 health
measurements, and compares three supervised learning algorithms.

---

## 1. Setup

1. Install Python 3.9 or newer.
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   ```
3. The dataset is already included: `data/processed.cleveland.data`
   — the official **UCI Heart Disease dataset** (Cleveland Clinic Foundation,
   303 real patients, 14 attributes). `data/heart-disease.names` is its original
   description file. Source: https://archive.ics.uci.edu/dataset/45/heart+disease
   - The original label `num` goes from 0 (no disease) to 4 (severe); it is
     converted to `target` = 0 (absent) / 1 (present, num 1–4), the standard task.
   - 6 missing values (`ca`: 4, `thal`: 2) are filled with the most frequent value.

## 2. Run

Run everything in one go:
```
python run_all.py
```
or each part separately, in order:
```
python part1_preprocessing.py     # Simon
python part2_model_training.py    # Shreya
python part3_comparison.py        # Vaishnavi
python app_ui.py                  # simple desktop UI
```

### Website (CardioPredict)
```
pip install flask
python webapp/app.py
```
Then open **http://127.0.0.1:5000** in your browser (or double-click `run_website.bat`).

**Login:** `admin` / `admin123` (created automatically). New doctors can register
from the *Create account* link on the login page.

**Pages**
| Page | Who | What |
|---|---|---|
| Home | everyone | Project overview and best model |
| Models | everyone | Metrics table, confusion matrices, cross-validation, conclusion, graphs |
| Dataset | everyone | Attributes, preprocessing steps, EDA graphs |
| About | everyone | Team, algorithms, technology stack |
| Contact | everyone | Contact form (messages saved to the database) |
| Dashboard | logged in | Totals, 14-day chart, risk distribution, recent predictions |
| Predict | logged in | Patient details + 13 measurements → prediction from 3 models, saved automatically |
| History | logged in | All saved predictions with search, filter, view, report, export to Excel (CSV) |
| Report | logged in | Printable A4 report for one patient → *Print / Save as PDF* |
| Users, Messages | admin only | Registered accounts; messages from the Contact page |

Only the **admin** can delete records.

**Database:** SQLite (built into Python, nothing to install). The file
`webapp/instance/cardiopredict.db` is created automatically the first time the site
starts. Tables: `users`, `predictions`, `messages`. To start again with an empty
database, stop the website and delete the `webapp/instance` folder.

**Demo data (optional):** `python webapp/seed_demo.py` adds the 61 test-set patients
with sample names so the Dashboard and History have data to show.
Remove them with `python webapp/seed_demo.py --clear`.

**Put it online:** see `DEPLOY.md` (free hosting on PythonAnywhere).

Press `Ctrl + C` in the terminal to stop the website.
All graphs go to `outputs/figures/`, the numbers to `outputs/results.json`,
`outputs/comparison_table.csv` and `outputs/results_summary.txt`.
Results from the included run are already in `outputs/` (and `outputs/run_log.txt`).
Running again on the same data gives the same numbers (fixed random seed).

## 3. Files

| File | Who | What it does |
|---|---|---|
| `common.py` | all | Shared settings: file paths, feature lists, random seed |
| `part1_preprocessing.py` | Simon | Loads data, fixes invalid codes, missing values, duplicates, EDA graphs |
| `part2_model_training.py` | Shreya | 80/20 split, trains SVM, Random Forest, Logistic Regression with 5-fold grid search, evaluates |
| `part3_comparison.py` | Vaishnavi | Comparison bar chart, confusion matrices, ROC curves, cross-validation, feature importance, best model |
| `app_ui.py` | Vaishnavi (optional) | Simple desktop form (Tkinter) |
| `webapp/app.py` | Vaishnavi | Flask website: pages, login, prediction |
| `webapp/database.py` | Vaishnavi | SQLite database: users, predictions, messages |
| `webapp/seed_demo.py` | — | Optional demo records for the dashboard |
| `webapp/templates/`, `webapp/static/` | Vaishnavi | HTML pages and CSS |
| `DEPLOY.md` | — | How to host the website online for free |
| `run_website.bat` | — | Double-click to start the website on Windows |
| `run_all.py` | — | Runs parts 1–3 in order |

---

## 4. Presentation guide

### 👩 Simon — Introduction, Dataset, Preprocessing, EDA
- **Problem statement:** Heart disease is a leading cause of death worldwide. Early
  detection from routine measurements can help doctors prioritise patients.
- **Objective:** Build and compare ML models that predict heart disease from 13 attributes.
- **Dataset:** UCI Cleveland Heart Disease data — 303 patients, 164 without and 139 with disease; attributes listed in `common.py`.
- **Preprocessing:** label `num` (0–4) converted to 0/1; 6 missing values (`?`) filled
  with the most frequent value; duplicates checked (none);
  scaling + one-hot encoding are done inside the model pipeline *after* the split,
  so no test information leaks into training.
- **EDA graphs:** `eda_1` … `eda_5` (class balance, distributions, correlation heatmap,
  categorical features vs target, boxplots).

### 👩 Shreya — ML concepts and model training
- **Machine learning:** computers learn patterns from data instead of fixed rules.
- **Supervised learning:** trained on labelled examples (we know who had the disease).
- **SVM:** finds the boundary (hyperplane) with the widest margin between the two
  classes; the RBF kernel lets it draw curved boundaries.
- **Random Forest:** many decision trees, each trained on a random sample of rows and
  features; the final answer is the majority vote.
- **Logistic Regression:** a linear model that outputs a probability (0–1) using the
  sigmoid function; class = 1 if probability ≥ 0.5. Simple, fast, easy to interpret.
- **Training:** 80% training / 20% testing (stratified), best settings chosen by
  5-fold cross-validation on the training data only (GridSearchCV).

### 👩 Vaishnavi — Comparison, Results, Conclusion, Future scope
- **Metrics:** Accuracy, Precision, Recall (sensitivity), F1-score, ROC-AUC.
- **Graphs:** `cmp_1` bar chart, `cmp_2` confusion matrices, `cmp_3` ROC curves,
  `cmp_4` cross-validation boxplot, `cmp_5` feature importance.
- **Confusion matrix:** TN, FP, FN, TP. **False negatives matter most** — a sick
  patient predicted as healthy. That is why the best model is chosen by
  **F1-score, then Recall**, not accuracy alone.
- **Cross-validation:** the test set is small, so 30 repeated CV runs check that the
  winner is not just lucky on one split. If the gap between models is only 1–3 %,
  say the models perform similarly.
- **Conclusion:** read it from `results_summary.txt` (best model + top features).
- **Limitations:** small dataset (303 patients, only 61 in the test set) from one hospital, collected in 1988;
  results may not generalise to other populations; no external validation; not a
  medical diagnosis tool.
- **Future scope:** larger multi-hospital datasets, more algorithms (XGBoost, KNN,
  neural networks), explainability (SHAP), web/mobile app, integration with
  wearable/ECG data.
- **Demo:** log in → Dashboard → Predict (High risk sample → Predict & save) → Print report → History → Export.

---
*For academic purposes only — not a medical diagnostic tool.*
