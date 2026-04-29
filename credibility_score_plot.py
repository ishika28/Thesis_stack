# =====================================
# Credibility Score Visualization Script
# (manual candidate lists like your last fix)
# =====================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# PATH CONFIG
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

OUT_DIR = DATASET_DIR / "graph_pyg_parent_asin_feature"
CSV_FILE = OUT_DIR / "credibility_scores_minmax_with_user_id_new_label.csv"

PLOT_DIR = OUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(CSV_FILE)

print("\nColumns in CSV:")
print(list(df.columns))
print("\nHead:")
print(df.head())

# =========================
# FIND LABEL COLUMN (your approach)
# =========================
possible_labels = [
    "label", "label_x", "label_y",
    "new_label", "new_label_x", "new_label_y",
    "is_fake", "is_fake_x", "is_fake_y",
    "fake", "fake_x", "fake_y",
    "class", "class_x", "class_y",
    "target", "target_x", "target_y",
    "y", "y_x", "y_y"
]

label_col = None
for c in possible_labels:
    if c in df.columns:
        label_col = c
        break

print("\nDetected label_col:", label_col)

# =========================
# FIND CREDIBILITY COLUMN (same approach)
# =========================
possible_scores = [
    "credibility_score", "credibility_score_x", "credibility_score_y",
    "credibility", "credibility_x", "credibility_y",
    "cred_score", "cred_score_x", "cred_score_y",
    "score", "score_x", "score_y",
    "final_score", "final_score_x", "final_score_y",
    "minmax", "minmax_x", "minmax_y",
    "credibility_minmax", "credibility_minmax_x", "credibility_minmax_y",
    "credibility_min_max", "credibility_min_max_x", "credibility_min_max_y",
    "credibility_norm", "credibility_norm_x", "credibility_norm_y",
    "credibility_normalized", "credibility_normalized_x", "credibility_normalized_y",
]

score_col = None
for c in possible_scores:
    if c in df.columns:
        score_col = c
        break

# fallback: any column containing "cred" in name
if score_col is None:
    for c in df.columns:
        if "cred" in c.lower():
            score_col = c
            break

print("Detected score_col:", score_col)

if score_col is None:
    raise ValueError(
        "Could not find credibility column. "
        "Please check printed columns and add the correct one to possible_scores."
    )

# =========================
# CLEAN LABEL VALUES (optional but helpful)
# =========================
# If label is numeric like 0/1, keep it. If it's string like 'fake'/'genuine', keep it.
# But we will also remove 'unlabeled' if present for the boxplot.
df_plot = df.copy()

if label_col is not None:
    df_plot[label_col] = df_plot[label_col].astype(str).str.strip().str.lower()

# =========================
# OPTION 1: Distribution of Credibility Scores
# =========================
plt.figure(figsize=(8, 6))
plt.hist(df_plot[score_col].dropna(), bins=30)
plt.title("Distribution of User Credibility Scores")
plt.xlabel("Credibility Score")
plt.ylabel("Number of Users")
plt.tight_layout()

dist_path = PLOT_DIR / "credibility_distribution.png"
plt.savefig(dist_path, dpi=300)
plt.close()
print("Saved:", dist_path)

# =========================
# OPTION 2: Credibility vs Label (Boxplot)
# =========================
if label_col is not None:
    # remove unlabeled if present (common in your dataset)
    tmp = df_plot[df_plot[label_col] != "unlabeled"].copy()

    # If you used numeric labels, you can map them (optional):
    # e.g., 0=fake, 1=genuine
    # tmp[label_col] = tmp[label_col].replace({"0": "fake", "1": "genuine"})

    if tmp[label_col].nunique() >= 2:
        plt.figure(figsize=(8, 6))
        tmp.boxplot(column=score_col, by=label_col)
        plt.title("Credibility Score by User Type")
        plt.suptitle("")
        plt.xlabel("User Label")
        plt.ylabel("Credibility Score")
        plt.tight_layout()

        box_path = PLOT_DIR / "credibility_by_label.png"
        plt.savefig(box_path, dpi=300)
        plt.close()
        print("Saved:", box_path)
    else:
        print("\nNot enough distinct label classes for a boxplot (need >=2).")
else:
    print("\nLabel column not found -> skipping Option 2.")

print("\nDone. Plots saved to:", PLOT_DIR)