"""
CardioPredict - Web application for the Heart Disease Prediction project.

Run from the project folder (after run_all.py):
    python webapp/app.py
Then open http://127.0.0.1:5000 in your browser.
"""
import csv
import io
import json
import os
import secrets
import sys
from datetime import date, timedelta
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import (Flask, Response, abort, flash, g, redirect, render_template, request,
                   send_from_directory, session, url_for)

import database as db

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (CLEAN_DATA, FEATURES, FIG_DIR, MODEL_DIR, MODEL_NAMES,  # noqa: E402
                    OUTPUT_DIR, TARGET)

app = Flask(__name__)


def load_secret_key():
    """Secret key for login sessions - kept in instance/secret_key so logins survive restarts."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    db.INSTANCE_DIR.mkdir(exist_ok=True)
    key_file = db.INSTANCE_DIR / "secret_key"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


app.config["SECRET_KEY"] = load_secret_key()
db.init_db()
app.teardown_appcontext(db.close_db)


@app.template_filter("num")
def num_filter(v):
    """Show 67.0 as 67 but keep 1.5 as 1.5."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v

WIDE_FIGURES = {"cmp_1_metrics_bar_chart.png", "cmp_2_confusion_matrices.png",
                "eda_2_numeric_distributions.png", "eda_4_categorical_vs_target.png",
                "eda_5_boxplots.png"}

MODEL_COLORS = {"SVM": "#2a78d6", "Random Forest": "#eb6834",
                "Logistic Regression": "#1baf7a"}

TEAM = [
    {"name": "Simon", "role": "Data Collection & Preprocessing",
     "work": ["Dataset collection (UCI Cleveland)", "Cleaning & missing values",
              "Exploratory data analysis"]},
    {"name": "Shreya", "role": "Model Implementation",
     "work": ["Train / test split", "SVM, Random Forest, Logistic Regression",
              "Hyperparameter tuning & evaluation"]},
    {"name": "Vaishnavi", "role": "Comparison, Results & Interface",
     "work": ["Model comparison & graphs", "Confusion matrix analysis",
              "Conclusion & web application"]},
]

# ------------------------------------------------------------------ form definition
NUMERIC_INPUTS = {
    "age": ("Age", "years", 1, 120, 1, 54),
    "trestbps": ("Resting blood pressure", "mm Hg", 60, 250, 1, 130),
    "chol": ("Serum cholesterol", "mg/dl", 80, 700, 1, 240),
    "thalach": ("Maximum heart rate", "bpm", 50, 250, 1, 150),
    "oldpeak": ("ST depression (oldpeak)", "mm", 0, 10, 0.1, 1.0),
}
SELECT_INPUTS = {
    "sex": ("Sex", [(1, "Male"), (0, "Female")]),
    "cp": ("Chest pain type", [(1, "Typical angina"), (2, "Atypical angina"),
                               (3, "Non-anginal pain"), (4, "Asymptomatic")]),
    "fbs": ("Fasting blood sugar > 120 mg/dl", [(0, "No"), (1, "Yes")]),
    "restecg": ("Resting ECG", [(0, "Normal"), (1, "ST-T wave abnormality"),
                                (2, "Left ventricular hypertrophy")]),
    "exang": ("Exercise-induced angina", [(0, "No"), (1, "Yes")]),
    "slope": ("Slope of peak exercise ST", [(1, "Upsloping"), (2, "Flat"),
                                            (3, "Downsloping")]),
    "ca": ("Major vessels coloured (fluoroscopy)", [(0, "0"), (1, "1"), (2, "2"), (3, "3")]),
    "thal": ("Thalassemia (thallium test)", [(3, "Normal"), (6, "Fixed defect"),
                                             (7, "Reversible defect")]),
}
FORM_SECTIONS = [
    ("Personal details", ["age", "sex"]),
    ("Clinical measurements", ["trestbps", "chol", "fbs", "restecg", "cp"]),
    ("Exercise stress test", ["thalach", "exang", "oldpeak", "slope"]),
    ("Imaging tests", ["ca", "thal"]),
]

SAMPLE_NAMES = {"low": "Sample Patient A", "high": "Sample Patient B"}

SAMPLES = {
    "low": {"age": 41, "sex": 0, "cp": 2, "trestbps": 130, "chol": 204, "fbs": 0,
            "restecg": 2, "thalach": 172, "exang": 0, "oldpeak": 1.4, "slope": 1,
            "ca": 0, "thal": 3},
    "high": {"age": 67, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286, "fbs": 0,
             "restecg": 2, "thalach": 108, "exang": 1, "oldpeak": 1.5, "slope": 2,
             "ca": 3, "thal": 3},
}

FIGURES = {
    "cmp_1_metrics_bar_chart.png": ("Evaluation metrics",
        "Accuracy, precision, recall, F1-score and ROC-AUC of each model on the 61 test patients."),
    "cmp_2_confusion_matrices.png": ("Confusion matrices",
        "TN / FP / FN / TP for each model. False negatives (sick patients missed) are the costliest error."),
    "cmp_3_roc_curves.png": ("ROC curves",
        "True positive rate against false positive rate at every threshold; a larger area is better."),
    "cmp_4_cross_validation_boxplot.png": ("Cross-validation stability",
        "Accuracy over 30 runs of repeated 10-fold cross-validation on all 303 patients."),
    "cmp_5_feature_importance.png": ("Feature importance",
        "Which measurements the Random Forest relied on most."),
}
EDA_FIGURES = {
    "eda_1_target_distribution.png": ("Class distribution", "Patients with and without heart disease."),
    "eda_3_correlation_heatmap.png": ("Correlation heatmap", "How strongly each attribute moves with the others and with the target."),
    "eda_2_numeric_distributions.png": ("Numeric features", "Distributions of age, blood pressure, cholesterol, heart rate and ST depression by class."),
    "eda_4_categorical_vs_target.png": ("Categorical features", "Disease counts for each category of the coded attributes."),
    "eda_5_boxplots.png": ("Boxplots", "Spread and outliers of the numeric attributes by class."),
}

ATTRIBUTES = [
    ("age", "Age", "Years"),
    ("sex", "Sex", "1 = male, 0 = female"),
    ("cp", "Chest pain type", "1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic"),
    ("trestbps", "Resting blood pressure", "mm Hg on admission"),
    ("chol", "Serum cholesterol", "mg/dl"),
    ("fbs", "Fasting blood sugar", "1 if > 120 mg/dl"),
    ("restecg", "Resting ECG", "0 normal, 1 ST-T abnormality, 2 LV hypertrophy"),
    ("thalach", "Maximum heart rate", "Achieved during exercise test"),
    ("exang", "Exercise-induced angina", "1 = yes, 0 = no"),
    ("oldpeak", "ST depression", "Induced by exercise relative to rest"),
    ("slope", "ST slope", "1 upsloping, 2 flat, 3 downsloping"),
    ("ca", "Major vessels", "0-3, coloured by fluoroscopy"),
    ("thal", "Thalassemia", "3 normal, 6 fixed defect, 7 reversible defect"),
    ("target", "Heart disease", "1 = present, 0 = absent (label)"),
]


# ------------------------------------------------------------------ loading
def model_file(name):
    return MODEL_DIR / (name.lower().replace(" ", "_") + ".joblib")


def load_models():
    missing = [n for n in MODEL_NAMES if not model_file(n).exists()]
    if missing:
        raise SystemExit("Trained models not found. Run 'python run_all.py' first.")
    return {n: joblib.load(model_file(n)) for n in MODEL_NAMES}


def load_json(name):
    path = OUTPUT_DIR / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


MODELS = load_models()
RESULTS = load_json("results.json")
EXTRA = load_json("comparison_extra.json") or {}


def dataset_stats():
    df = pd.read_csv(CLEAN_DATA)
    counts = df[TARGET].value_counts()
    return {"rows": len(df), "features": len(FEATURES),
            "healthy": int(counts.get(0, 0)), "disease": int(counts.get(1, 0))}


STATS = dataset_stats()


def best_model():
    return max(MODEL_NAMES, key=lambda m: (RESULTS[m]["f1_score"], RESULTS[m]["recall"]))


# ------------------------------------------------------------------ helpers
def parse_form(form):
    values, errors = {}, {}
    for key, (label, unit, lo, hi, step, default) in NUMERIC_INPUTS.items():
        raw = form.get(key, "").strip()
        try:
            v = float(raw)
            if not lo <= v <= hi:
                errors[key] = f"Enter a value between {lo} and {hi}."
            values[key] = v
        except ValueError:
            errors[key] = "Enter a number."
            values[key] = raw
    for key, (label, options) in SELECT_INPUTS.items():
        allowed = {str(v) for v, _ in options}
        raw = form.get(key, "")
        if raw not in allowed:
            errors[key] = "Choose an option."
        values[key] = int(raw) if raw in allowed else raw
    return values, errors


def parse_patient(form):
    patient = {k: form.get(k, "").strip() for k in ("patient_name", "patient_code", "phone", "notes")}
    errors = {}
    if not patient["patient_name"]:
        errors["patient_name"] = "Enter the patient's name."
    elif len(patient["patient_name"]) > 80:
        errors["patient_name"] = "Name is too long."
    if patient["phone"] and not patient["phone"].replace("+", "").replace(" ", "").replace("-", "").isdigit():
        errors["phone"] = "Phone number can contain only digits, +, - and spaces."
    patient["notes"] = patient["notes"][:500]
    return patient, errors


def readable_values(row):
    """(label, display value) pairs for a saved prediction, for the report page."""
    out = []
    for key, (label, unit, *_rest) in NUMERIC_INPUTS.items():
        out.append((label, f"{num_filter(row[key])} {unit}"))
    for key, (label, options) in SELECT_INPUTS.items():
        text = dict(options).get(row[key], row[key])
        out.append((label, text))
    order = ["Age", "Sex", "Resting blood pressure", "Serum cholesterol",
             "Fasting blood sugar > 120 mg/dl", "Resting ECG", "Chest pain type",
             "Maximum heart rate", "Exercise-induced angina", "ST depression (oldpeak)",
             "Slope of peak exercise ST", "Major vessels coloured (fluoroscopy)",
             "Thalassemia (thallium test)"]
    return sorted(out, key=lambda p: order.index(p[0]) if p[0] in order else 99)


def row_to_values(row):
    return {k: row[k] for k in db.FEATURE_COLUMNS}


def row_to_result(row):
    models = [{"name": n, "prob": row[c], "pred": int(row[c] >= 0.5), "color": MODEL_COLORS[n]}
              for n, c in (("SVM", "svm_prob"), ("Random Forest", "rf_prob"),
                           ("Logistic Regression", "lr_prob"))]
    return {"models": models, "votes": row["votes"], "avg": row["avg_prob"],
            "level": row["risk_level"], "disease": bool(row["result"])}


# ------------------------------------------------------------------ login
@app.before_request
def load_logged_in_user():
    uid = session.get("user_id")
    g.user = db.get_user(uid) if uid else None


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            flash("Please log in to continue.", "info")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if g.user["role"] != "admin":
            flash("Only the administrator can do that.", "error")
            return redirect(url_for("dashboard"))
        return view(*args, **kwargs)
    return wrapped


def risk_notes(v):
    """Plain-language notes on inputs that are outside common healthy ranges."""
    notes = []
    if v["trestbps"] >= 140:
        notes.append(f"Resting blood pressure {v['trestbps']:.0f} mm Hg is in the high range (140 or above).")
    if v["chol"] >= 240:
        notes.append(f"Cholesterol {v['chol']:.0f} mg/dl is high (240 or above).")
    if v["exang"] == 1:
        notes.append("Chest pain during exercise (exercise-induced angina) is present.")
    if v["oldpeak"] >= 2:
        notes.append(f"ST depression of {v['oldpeak']:.1f} indicates a notable ECG change under stress.")
    if v["ca"] >= 1:
        notes.append(f"{v['ca']} major vessel(s) showed narrowing on fluoroscopy.")
    if v["thal"] in (6, 7):
        notes.append("Thallium test shows a perfusion defect.")
    if v["cp"] == 4:
        notes.append("Asymptomatic chest pain type - in this dataset it is strongly linked to disease.")
    predicted_max = 220 - v["age"]
    if v["thalach"] < 0.7 * predicted_max:
        notes.append(f"Maximum heart rate {v['thalach']:.0f} is low for age {v['age']:.0f} "
                     f"(age-predicted max about {predicted_max:.0f}).")
    return notes


def predict(values):
    row = pd.DataFrame([values])[FEATURES]
    out = []
    for name, model in MODELS.items():
        prob = float(model.predict_proba(row)[0, 1])
        out.append({"name": name, "prob": prob, "pred": int(model.predict(row)[0]),
                    "color": MODEL_COLORS[name]})
    votes = sum(r["pred"] for r in out)
    avg = sum(r["prob"] for r in out) / len(out)
    if avg >= 0.7:
        level = "High"
    elif avg >= 0.4:
        level = "Moderate"
    else:
        level = "Low"
    return {"models": out, "votes": votes, "avg": avg, "level": level,
            "disease": votes >= 2}


# ------------------------------------------------------------------ routes
@app.context_processor
def inject_globals():
    if "user" not in g:                      # e.g. 404 pages, where before_request did not run
        uid = session.get("user_id")
        g.user = db.get_user(uid) if uid else None
    unread = 0
    if g.get("user") is not None and g.user["role"] == "admin":
        unread = db.get_db().execute("SELECT COUNT(*) FROM messages WHERE is_read = 0").fetchone()[0]
    return {"wide_figures": WIDE_FIGURES, "user": g.get("user"), "unread": unread}


@app.route("/")
def home():
    best = best_model()
    return render_template("index.html", active="home", stats=STATS, best=best,
                           best_acc=RESULTS[best]["accuracy"], models=MODEL_NAMES,
                           colors=MODEL_COLORS)


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict_page():
    sample = request.args.get("sample")
    values = dict(SAMPLES.get(sample) or {k: d[-1] for k, d in NUMERIC_INPUTS.items()})
    if not sample:
        values.update({k: opts[0][0] for k, (_, opts) in SELECT_INPUTS.items()})
    patient = {"patient_name": SAMPLE_NAMES.get(sample, ""), "patient_code": "",
               "phone": "", "notes": ""}
    errors = {}
    if request.method == "POST":
        patient, p_errors = parse_patient(request.form)
        values, errors = parse_form(request.form)
        errors.update(p_errors)
        if not errors:
            result = predict(values)
            pid = db.save_prediction(g.user["id"], patient, values, result)
            flash(f"Prediction saved as record #{pid}.", "success")
            return redirect(url_for("view_prediction", pid=pid))
        flash("Please correct the highlighted fields.", "error")
    return render_template("predict.html", active="predict", sections=FORM_SECTIONS,
                           numeric=NUMERIC_INPUTS, selects=SELECT_INPUTS, values=values,
                           patient=patient, errors=errors, result=None, notes=[], record=None)


@app.route("/prediction/<int:pid>")
@login_required
def view_prediction(pid):
    row = db.get_prediction(pid)
    if row is None:
        abort(404)
    values = row_to_values(row)
    patient = {k: row[k] or "" for k in ("patient_name", "patient_code", "phone", "notes")}
    return render_template("predict.html", active="predict", sections=FORM_SECTIONS,
                           numeric=NUMERIC_INPUTS, selects=SELECT_INPUTS, values=values,
                           patient=patient, errors={}, result=row_to_result(row),
                           notes=risk_notes(values), record=row)


@app.route("/report/<int:pid>")
@login_required
def report(pid):
    row = db.get_prediction(pid)
    if row is None:
        abort(404)
    return render_template("report.html", row=row, result=row_to_result(row),
                           values=readable_values(row), notes=risk_notes(row_to_values(row)))


@app.route("/history")
@login_required
def history():
    q = request.args.get("q", "").strip()
    result = request.args.get("result", "")
    rows = db.search_predictions(q, result)
    return render_template("history.html", active="history", rows=rows, q=q, result=result)


@app.route("/history/<int:pid>/delete", methods=["POST"])
@admin_required
def delete_prediction(pid):
    db.delete_prediction(pid)
    flash(f"Record #{pid} deleted.", "success")
    return redirect(request.referrer or url_for("history"))


@app.route("/history/export.csv")
@login_required
def export_csv():
    rows = db.search_predictions(request.args.get("q", "").strip(), request.args.get("result", ""))
    buf = io.StringIO()
    w = csv.writer(buf)
    header = (["Record ID", "Date & time", "Patient name", "Patient ID", "Phone"]
              + db.FEATURE_COLUMNS
              + ["SVM probability %", "Random Forest probability %",
                 "Logistic Regression probability %", "Models predicting disease",
                 "Average probability %", "Risk level", "Result", "Doctor", "Notes"])
    w.writerow(header)
    for r in rows:
        w.writerow([r["id"], r["created_at"], r["patient_name"], r["patient_code"], r["phone"]]
                   + [num_filter(r[c]) for c in db.FEATURE_COLUMNS]
                   + [round(r["svm_prob"] * 100, 1), round(r["rf_prob"] * 100, 1),
                      round(r["lr_prob"] * 100, 1), r["votes"], round(r["avg_prob"] * 100, 1),
                      r["risk_level"], "Disease likely" if r["result"] else "Disease unlikely",
                      r["doctor"], r["notes"]])
    data = "\ufeff" + buf.getvalue()          # BOM so Excel opens it correctly
    name = f"cardiopredict_history_{date.today()}.csv"
    return Response(data, mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@app.route("/dashboard")
@login_required
def dashboard():
    stats = db.dashboard_stats()
    days = []
    for i in range(13, -1, -1):
        d = date.today() - timedelta(days=i)
        n, pos = stats["daily"].get(d.isoformat(), (0, 0))
        days.append({"label": d.strftime("%d %b"), "n": n, "pos": pos, "neg": n - pos})
    peak = max([d["n"] for d in days] + [1])
    best = best_model()
    return render_template("dashboard.html", active="dashboard", stats=stats, days=days,
                           peak=peak, recent=db.search_predictions(limit=6),
                           best=best, best_acc=RESULTS[best]["accuracy"])


# ------------------------------------------------------------------ accounts
@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        user = db.authenticate(request.form.get("username", ""), request.form.get("password", ""))
        if user:
            session.clear()
            session["user_id"] = user["id"]
            flash(f"Welcome, {user['full_name']}!", "success")
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//")
                            else url_for("dashboard"))
        flash("Incorrect username or password.", "error")
    return render_template("login.html", active="login", mode="login")


@app.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("dashboard"))
    form = {"full_name": "", "username": ""}
    if request.method == "POST":
        form = {k: request.form.get(k, "").strip() for k in ("full_name", "username")}
        pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
        uname = form["username"].lower()
        if not form["full_name"] or not uname:
            flash("Fill in all the fields.", "error")
        elif not uname.replace("_", "").replace(".", "").isalnum() or len(uname) < 3:
            flash("Username must be at least 3 letters/numbers (you can use _ and .).", "error")
        elif len(pw) < 6:
            flash("Password must be at least 6 characters.", "error")
        elif pw != pw2:
            flash("Passwords do not match.", "error")
        elif not db.create_user(uname, pw, form["full_name"]):
            flash("That username is already taken.", "error")
        else:
            flash("Account created. You can log in now.", "success")
            return redirect(url_for("login"))
    return render_template("login.html", active="login", mode="register", form=form)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.route("/users")
@admin_required
def users():
    return render_template("users.html", active="dashboard", users=db.list_users())


# ------------------------------------------------------------------ contact
@app.route("/contact", methods=["GET", "POST"])
def contact():
    form = {"name": "", "email": "", "subject": "", "message": ""}
    if request.method == "POST":
        form = {k: request.form.get(k, "").strip() for k in form}
        if not form["name"] or not form["message"]:
            flash("Please enter your name and a message.", "error")
        elif "@" not in form["email"] or "." not in form["email"].split("@")[-1]:
            flash("Please enter a valid email address.", "error")
        else:
            db.save_message(form["name"][:80], form["email"][:120], form["subject"][:120],
                            form["message"][:2000])
            flash("Thank you! Your message has been sent.", "success")
            return redirect(url_for("contact"))
    return render_template("contact.html", active="contact", form=form)


@app.route("/messages")
@admin_required
def messages():
    rows = db.list_messages()
    db.mark_messages_read()
    return render_template("messages.html", active="dashboard", rows=rows)


@app.route("/messages/<int:mid>/delete", methods=["POST"])
@admin_required
def delete_message(mid):
    db.delete_message(mid)
    flash("Message deleted.", "success")
    return redirect(url_for("messages"))


@app.errorhandler(404)
def not_found(_e):
    return render_template("error.html", code=404, text="Page not found."), 404


@app.route("/results")
def results_page():
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
               ("f1_score", "F1-score"), ("roc_auc", "ROC-AUC")]
    best_per_metric = {k: max(MODEL_NAMES, key=lambda m: RESULTS[m][k]) for k, _ in metrics}
    cms = {}
    for m in MODEL_NAMES:
        (tn, fp), (fn, tp) = RESULTS[m]["confusion_matrix"]
        cms[m] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
                  "spec": tn / (tn + fp) if tn + fp else 0,
                  "sens": tp / (tp + fn) if tp + fn else 0}
    return render_template("results.html", active="results", results=RESULTS,
                           metrics=metrics, models=MODEL_NAMES, colors=MODEL_COLORS,
                           best=best_model(), best_per_metric=best_per_metric, cms=cms,
                           cv=EXTRA.get("cv"), best_cv=EXTRA.get("best_cv"),
                           importance=list((EXTRA.get("feature_importance") or {}).items())[:5],
                           figures=FIGURES)


@app.route("/dataset")
def dataset_page():
    return render_template("dataset.html", active="dataset", stats=STATS,
                           attributes=ATTRIBUTES, figures=EDA_FIGURES)


@app.route("/about")
def about_page():
    return render_template("about.html", active="about", team=TEAM)


@app.route("/figures/<path:name>")
def figure(name):
    if not name.endswith(".png"):
        abort(404)
    return send_from_directory(FIG_DIR, name)


if __name__ == "__main__":
    print("\n  CardioPredict is running -> open http://127.0.0.1:5000 in your browser")
    print(f"  Default login: {db.DEFAULT_ADMIN['username']} / {db.DEFAULT_ADMIN['password']}\n")
    app.run(debug=False, port=5000)
