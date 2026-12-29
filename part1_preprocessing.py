"""
PART 1 - Simon
Dataset Collection, Data Preprocessing and Exploratory Data Analysis (EDA)

Input : data/processed.cleveland.data  (UCI Heart Disease dataset, Cleveland Clinic)
Output: data/heart_clean.csv and EDA graphs in outputs/figures/
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import (RAW_DATA, COLUMN_NAMES, CLEAN_DATA, FIG_DIR, TARGET, FEATURES,
                    NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES,
                    FEATURE_DESCRIPTIONS, make_dirs)

sns.set_theme(style="whitegrid")


def load_dataset():
    if not RAW_DATA.exists():
        sys.exit(f"Dataset not found: {RAW_DATA}\n"
                 "Put 'processed.cleveland.data' from the UCI Heart Disease archive "
                 "in the data/ folder.")
    # No header row in the UCI file; missing values are written as '?'
    df = pd.read_csv(RAW_DATA, header=None, names=COLUMN_NAMES, na_values="?")

    # 'num' is 0 (no disease) to 4 (severe). The standard task is presence vs absence.
    print("Original label 'num' (0 = no disease, 1-4 = disease severity):")
    print(df["num"].value_counts().sort_index().to_string())
    df[TARGET] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    print("Converted to target: 0 = no disease, 1 = disease (num 1-4)\n")
    return df[FEATURES + [TARGET]]


def describe_dataset(df):
    print("=" * 60)
    print("STEP 1: DATASET DESCRIPTION")
    print("=" * 60)
    print(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}\n")
    for col in df.columns:
        print(f"  {col:<9} - {FEATURE_DESCRIPTIONS[col]}")
    print("\nFirst 5 records:")
    print(df.head().to_string())
    print("\nStatistical summary:")
    print(df.describe().round(2).to_string())


def clean_dataset(df):
    print("\n" + "=" * 60)
    print("STEP 2: DATA CLEANING")
    print("=" * 60)

    print("Missing values per column ('?' in the original file):")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.sum() else "  None")

    # Fill missing values: median for numbers, most frequent value for categories
    for col in NUMERIC_FEATURES:
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES + BINARY_FEATURES + [TARGET]:
        df[col] = df[col].fillna(df[col].mode()[0])

    dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\nDuplicate records removed: {dupes}")

    for col in CATEGORICAL_FEATURES + BINARY_FEATURES + [TARGET]:
        df[col] = df[col].astype(int)

    print(f"Final dataset shape: {df.shape}")
    return df


def outlier_report(df):
    print("\nOutliers (IQR rule) - kept, because they are real patient values:")
    for col in NUMERIC_FEATURES:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        print(f"  {col:<9} {n}")


def eda(df):
    print("\n" + "=" * 60)
    print("STEP 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    counts = df[TARGET].value_counts().sort_index()
    print(f"Class balance -> No disease: {counts.get(0, 0)}, Disease: {counts.get(1, 0)}")

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=TARGET, data=df, hue=TARGET, palette=["#4C9F70", "#D1495B"],
                  legend=False, ax=ax)
    ax.set_xticks([0, 1], ["No disease (0)", "Disease (1)"])
    ax.set_title("Target Class Distribution")
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_1_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Histograms of numeric features
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flat, NUMERIC_FEATURES):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax,
                     palette=["#4C9F70", "#D1495B"])
        ax.set_title(FEATURE_DESCRIPTIONS[col])
    axes.flat[-1].axis("off")
    fig.suptitle("Distribution of Numeric Features by Target", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_2_numeric_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_3_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    corr = df.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    print("\nFeatures most correlated with heart disease:")
    print(corr.round(3).to_string())

    # 4. Disease rate by categorical / binary feature
    cat_cols = CATEGORICAL_FEATURES + BINARY_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, cat_cols):
        sns.countplot(x=col, hue=TARGET, data=df, ax=ax,
                      palette=["#4C9F70", "#D1495B"])
        ax.set_title(col)
        ax.legend(title="target", fontsize=8)
    fig.suptitle("Categorical Features vs Heart Disease", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_4_categorical_vs_target.png", dpi=150)
    plt.close(fig)

    # 5. Boxplots (outliers)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, col in zip(axes, NUMERIC_FEATURES):
        sns.boxplot(x=TARGET, y=col, data=df, hue=TARGET, ax=ax,
                    palette=["#4C9F70", "#D1495B"], legend=False)
        ax.set_title(col)
    fig.suptitle("Boxplots of Numeric Features by Target", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_5_boxplots.png", dpi=150)
    plt.close(fig)

    print(f"\nEDA graphs saved in: {FIG_DIR}")


def main():
    make_dirs()
    df = load_dataset()
    describe_dataset(df)
    df = clean_dataset(df)
    outlier_report(df)
    eda(df)
    df.to_csv(CLEAN_DATA, index=False)
    print(f"\nClean dataset saved to: {CLEAN_DATA}")
    print("Scaling and encoding are done inside the model pipeline in Part 2, "
          "after the train/test split, so no test information leaks into training.")


if __name__ == "__main__":
    main()
