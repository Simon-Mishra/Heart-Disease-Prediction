"""
OPTIONAL - Simple user interface (Vaishnavi)
Enter a patient's health measurements and see the predicted class from all three models.

Run after Part 2:   python app_ui.py
Uses Tkinter, which comes with standard Python on Windows and macOS.
"""
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd

from common import MODEL_DIR, MODEL_NAMES, FEATURES

# (label, key, widget type, options / default)
FIELDS = [
    ("Age (years)", "age", "entry", "54"),
    ("Sex", "sex", "combo", {"Male": 1, "Female": 0}),
    ("Chest pain type", "cp", "combo",
     {"1 - Typical angina": 1, "2 - Atypical angina": 2,
      "3 - Non-anginal pain": 3, "4 - Asymptomatic": 4}),
    ("Resting blood pressure (mm Hg)", "trestbps", "entry", "130"),
    ("Cholesterol (mg/dl)", "chol", "entry", "240"),
    ("Fasting blood sugar > 120 mg/dl", "fbs", "combo", {"No": 0, "Yes": 1}),
    ("Resting ECG", "restecg", "combo",
     {"0 - Normal": 0, "1 - ST-T abnormality": 1, "2 - LV hypertrophy": 2}),
    ("Maximum heart rate", "thalach", "entry", "150"),
    ("Exercise-induced angina", "exang", "combo", {"No": 0, "Yes": 1}),
    ("ST depression (oldpeak)", "oldpeak", "entry", "1.0"),
    ("Slope of ST segment", "slope", "combo",
     {"1 - Upsloping": 1, "2 - Flat": 2, "3 - Downsloping": 3}),
    ("Major vessels coloured (0-3)", "ca", "combo", {"0": 0, "1": 1, "2": 2, "3": 3}),
    ("Thalassemia", "thal", "combo",
     {"3 - Normal": 3, "6 - Fixed defect": 6, "7 - Reversible defect": 7}),
]

RANGES = {"age": (1, 120), "trestbps": (60, 250), "chol": (80, 700),
          "thalach": (50, 250), "oldpeak": (0, 10)}


def load_models():
    models = {}
    for name in MODEL_NAMES:
        path = MODEL_DIR / (name.lower().replace(" ", "_") + ".joblib")
        if not path.exists():
            raise FileNotFoundError("Trained models not found. Run part2_model_training.py first.")
        models[name] = joblib.load(path)
    return models


def predict(models, values):
    """values: dict of feature -> number. Returns {model: (class, probability_of_disease)}."""
    row = pd.DataFrame([values])[FEATURES]
    out = {}
    for name, model in models.items():
        prob = float(model.predict_proba(row)[0, 1])
        out[name] = (int(model.predict(row)[0]), prob)
    return out


class App(tk.Tk):
    def __init__(self, models):
        super().__init__()
        self.models = models
        self.title("Heart Disease Prediction")
        self.resizable(False, False)
        self.widgets = {}

        frame = ttk.Frame(self, padding=16)
        frame.grid()
        ttk.Label(frame, text="Heart Disease Prediction",
                  font=("Segoe UI", 16, "bold")).grid(row=0, column=0, columnspan=2, pady=(0, 10))

        for i, (label, key, kind, opt) in enumerate(FIELDS, start=1):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", pady=3, padx=(0, 12))
            if kind == "entry":
                w = ttk.Entry(frame, width=28)
                w.insert(0, opt)
            else:
                w = ttk.Combobox(frame, values=list(opt), state="readonly", width=26)
                w.current(0)
            w.grid(row=i, column=1, pady=3)
            self.widgets[key] = (w, kind, opt)

        n = len(FIELDS) + 1
        ttk.Button(frame, text="Predict", command=self.on_predict).grid(
            row=n, column=0, columnspan=2, pady=12, sticky="ew")
        self.result = tk.Text(frame, width=55, height=8, font=("Consolas", 10),
                              state="disabled", relief="flat", background="#f4f4f2")
        self.result.grid(row=n + 1, column=0, columnspan=2)

    def read_values(self):
        values = {}
        for key, (w, kind, opt) in self.widgets.items():
            if kind == "entry":
                try:
                    v = float(w.get())
                except ValueError:
                    raise ValueError(f"Please enter a number for '{key}'.")
                lo, hi = RANGES[key]
                if not lo <= v <= hi:
                    raise ValueError(f"'{key}' should be between {lo} and {hi}.")
                values[key] = v
            else:
                values[key] = opt[w.get()]
        return values

    def on_predict(self):
        try:
            values = self.read_values()
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return
        res = predict(self.models, values)
        lines = [f"{'Model':<21}{'Prediction':<20}P(disease)", "-" * 50]
        votes = 0
        for name, (cls, prob) in res.items():
            votes += cls
            label = "HEART DISEASE" if cls == 1 else "No heart disease"
            lines.append(f"{name:<21}{label:<20}{prob * 100:5.1f} %")
        lines.append("-" * 50)
        final = "HEART DISEASE (high risk)" if votes >= 2 else "No heart disease (low risk)"
        lines.append(f"Majority vote: {final}")
        lines.append("\nFor study purposes only - not a medical diagnosis.")
        self.result.configure(state="normal")
        self.result.delete("1.0", tk.END)
        self.result.insert(tk.END, "\n".join(lines))
        self.result.configure(state="disabled")


if __name__ == "__main__":
    try:
        trained = load_models()
    except FileNotFoundError as err:
        raise SystemExit(str(err))
    App(trained).mainloop()
