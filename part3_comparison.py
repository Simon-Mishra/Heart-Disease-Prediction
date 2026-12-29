"""
PART 3 - Vaishnavi
Model Comparison, Results and Conclusion

Input : outputs/results.json, outputs/predictions.json, outputs/models/ (from Part 2)
Output: comparison graphs in outputs/figures/ and outputs/results_summary.txt
"""
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from common import (CLEAN_DATA, OUTPUT_DIR, FIG_DIR, MODEL_DIR, TARGET, FEATURES,
                    MODEL_NAMES, RANDOM_STATE, make_dirs)

# One fixed colour per model, used in every graph
COLORS = {"SVM": "#2a78d6", "Random Forest": "#eb6834", "Logistic Regression": "#1baf7a"}
METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
METRIC_LABELS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8984", "axes.grid": True, "grid.color": "#e6e5e0",
    "axes.axisbelow": True, "font.size": 10,
})


def load_results():
    results_file = OUTPUT_DIR / "results.json"
    if not results_file.exists():
        sys.exit("results.json not found. Run part2_model_training.py first.")
    with open(results_file) as f:
        results = json.load(f)
    with open(OUTPUT_DIR / "predictions.json") as f:
        predictions = json.load(f)
    return results, predictions


# ---------------------------------------------------------------- 1. Metric table
def comparison_table(results):
    table = pd.DataFrame({m: {k: results[m][k] for k in METRICS} for m in MODEL_NAMES}).T
    table.columns = METRIC_LABELS
    print("=" * 70)
    print("PERFORMANCE COMPARISON ON TEST DATA")
    print("=" * 70)
    print((table * 100).round(2).astype(str).add(" %").to_string())
    table.round(4).to_csv(OUTPUT_DIR / "comparison_table.csv")
    return table


# ---------------------------------------------------------------- 2. Bar chart
def plot_metric_bars(table):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(METRIC_LABELS))
    width = 0.26
    for i, model in enumerate(MODEL_NAMES):
        values = table.loc[model].values * 100
        bars = ax.bar(x + (i - 1) * (width + 0.01), values, width, label=model,
                      color=COLORS[model], edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2, color="#52514e")
    ax.set_xticks(x, METRIC_LABELS)
    ax.set_ylabel("Score (%)")
    low = max(0, np.floor(table.values.min() * 100 / 10) * 10 - 10)
    ax.set_ylim(low, 100)
    ax.set_title("SVM vs Random Forest vs Logistic Regression - Test Set Metrics",
                 fontsize=13, loc="left", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmp_1_metrics_bar_chart.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. Confusion matrices
def plot_confusion_matrices(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    labels = ["No disease", "Disease"]
    print("\n" + "=" * 70)
    print("CONFUSION MATRIX ANALYSIS")
    print("=" * 70)
    for ax, model in zip(axes, MODEL_NAMES):
        cm = np.array(results[model]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.grid(False)
        names = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                colour = "white" if cm[i, j] > cm.max() / 2 else "#0b0b0b"
                ax.text(j, i, f"{names[i][j]}\n{cm[i, j]}", ha="center", va="center",
                        fontsize=13, color=colour, fontweight="bold")
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(model, fontsize=12)
        for s in ax.spines.values():
            s.set_visible(False)

        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) else 0
        sensitivity = tp / (tp + fn) if (tp + fn) else 0
        print(f"\n{model}")
        print(f"  Correct predictions : {tn + tp} of {cm.sum()}")
        print(f"  True Positives  (disease found correctly)     : {tp}")
        print(f"  True Negatives  (healthy found correctly)     : {tn}")
        print(f"  False Positives (healthy flagged as disease)  : {fp}")
        print(f"  False Negatives (disease MISSED - most risky)  : {fn}")
        print(f"  Sensitivity (recall) : {sensitivity * 100:.2f} %")
        print(f"  Specificity          : {specificity * 100:.2f} %")
    fig.suptitle("Confusion Matrices on Test Data", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmp_2_confusion_matrices.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 4. ROC curves
def plot_roc(results, predictions):
    y_true = predictions["y_true"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for model in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(y_true, predictions[model]["y_prob"])
        ax.plot(fpr, tpr, linewidth=2, color=COLORS[model],
                label=f"{model} (AUC = {results[model]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8a8984", linewidth=1,
            label="Random guess (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves", fontsize=13, loc="left")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmp_3_roc_curves.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 5. Cross-validation
def cross_validation_check():
    """
    The test set is small, so one split can be lucky or unlucky.
    Repeated 10-fold CV on the whole clean dataset gives a more reliable comparison.
    """
    df = pd.read_csv(CLEAN_DATA)
    X, y = df[FEATURES], df[TARGET]
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=RANDOM_STATE)

    print("\n" + "=" * 70)
    print("REPEATED 10-FOLD CROSS-VALIDATION (3 repeats = 30 runs per model)")
    print("=" * 70)
    cv_scores, summary = {}, {}
    for model in MODEL_NAMES:
        pipe = joblib.load(MODEL_DIR / (model.lower().replace(" ", "_") + ".joblib"))
        s = cross_validate(pipe, X, y, cv=cv, n_jobs=-1,
                           scoring=["accuracy", "f1", "recall"])
        cv_scores[model] = s["test_accuracy"] * 100
        summary[model] = {k: (s[f"test_{k}"].mean(), s[f"test_{k}"].std())
                          for k in ["accuracy", "f1", "recall"]}
        print(f"{model:<20} Accuracy {summary[model]['accuracy'][0] * 100:6.2f} "
              f"+/- {summary[model]['accuracy'][1] * 100:.2f} %   "
              f"F1 {summary[model]['f1'][0] * 100:6.2f} %   "
              f"Recall {summary[model]['recall'][0] * 100:6.2f} %")

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot([cv_scores[m] for m in MODEL_NAMES], patch_artist=True, widths=0.5,
                    medianprops={"color": "#0b0b0b", "linewidth": 2})
    for patch, model in zip(bp["boxes"], MODEL_NAMES):
        patch.set_facecolor(COLORS[model])
        patch.set_alpha(0.75)
    ax.set_xticks([1, 2, 3], MODEL_NAMES)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy across 30 cross-validation runs", fontsize=13, loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmp_4_cross_validation_boxplot.png", dpi=150)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------- 6. Feature importance
def plot_feature_importance():
    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    names = rf.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names)
    # add one-hot columns back together so each original feature gets one bar
    imp = imp.groupby(lambda n: n.split("_")[0] if n.split("_")[0] in FEATURES else n).sum()
    imp = imp.sort_values()

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(imp.index, imp.values * 100, color=COLORS["Random Forest"], height=0.6)
    ax.set_xlabel("Importance (%)")
    ax.set_title("Which health measurements matter most? (Random Forest)",
                 fontsize=12, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmp_5_feature_importance.png", dpi=150)
    plt.close(fig)
    print("\nTop 5 most important features (Random Forest):")
    for f, v in imp.sort_values(ascending=False).head(5).items():
        print(f"  {f:<9} {v * 100:.2f} %")
    return imp.sort_values(ascending=False)


# ---------------------------------------------------------------- 7. Best model
def choose_best(table, cv_summary):
    """
    Rank by F1-score (balances precision and recall); ties broken by recall,
    because missing a heart disease patient (false negative) is the costliest mistake.
    """
    ranking = table.sort_values(["F1-score", "Recall", "ROC-AUC"], ascending=False)
    best = ranking.index[0]
    print("\n" + "=" * 70)
    print("RANKING (by F1-score, then Recall)")
    print("=" * 70)
    for i, m in enumerate(ranking.index, 1):
        print(f"  {i}. {m:<20} F1 {ranking.loc[m, 'F1-score'] * 100:.2f} %   "
              f"Recall {ranking.loc[m, 'Recall'] * 100:.2f} %")

    cv_best = max(cv_summary, key=lambda m: cv_summary[m]["f1"][0])
    gap = abs(ranking.iloc[0]["Accuracy"] - ranking.iloc[-1]["Accuracy"]) * 100
    return best, cv_best, gap


def write_summary(table, best, cv_best, gap, cv_summary, importance):
    lines = []
    lines.append("HEART DISEASE PREDICTION - RESULTS SUMMARY")
    lines.append("=" * 60)
    lines.append("\nTest-set performance (%):")
    lines.append((table * 100).round(2).to_string())
    lines.append("\nRepeated 10-fold cross-validation accuracy (mean +/- std):")
    for m in MODEL_NAMES:
        mean, std = cv_summary[m]["accuracy"]
        lines.append(f"  {m:<20} {mean * 100:.2f} +/- {std * 100:.2f} %")
    lines.append(f"\nBest model on the test set: {best}")
    lines.append(f"Best model in cross-validation (F1): {cv_best}")
    if best == cv_best:
        lines.append(f"Both evaluations agree -> {best} is the recommended model.")
    else:
        lines.append("The two evaluations disagree, so the models perform very "
                     "similarly; the difference is within normal variation.")
    lines.append(f"Accuracy gap between best and worst model: {gap:.2f} percentage points.")
    lines.append("\nMost important features (Random Forest): "
                 + ", ".join(importance.index[:5]))
    text = "\n".join(lines)
    (OUTPUT_DIR / "results_summary.txt").write_text(text + "\n")

    # Saved for the website
    extra = {
        "best_test": best, "best_cv": cv_best,
        "cv": {m: {k: {"mean": v[0], "std": v[1]} for k, v in cv_summary[m].items()}
               for m in MODEL_NAMES},
        "feature_importance": importance.round(4).to_dict(),
    }
    with open(OUTPUT_DIR / "comparison_extra.json", "w") as f:
        json.dump(extra, f, indent=2)
    print("\n" + text)


def main():
    make_dirs()
    results, predictions = load_results()
    table = comparison_table(results)
    plot_metric_bars(table)
    plot_confusion_matrices(results)
    plot_roc(results, predictions)
    cv_summary = cross_validation_check()
    importance = plot_feature_importance()
    best, cv_best, gap = choose_best(table, cv_summary)
    write_summary(table, best, cv_best, gap, cv_summary, importance)
    print(f"\nComparison graphs saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()
