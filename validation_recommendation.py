import pandas as pd
import json
from pathlib import Path
from collections import Counter

# ===============================
# PATHS
# ===============================
BASE_DIR = Path("/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System")

# baseline LightGCN per-user metrics
BASELINE_METRICS = BASE_DIR / "dataset/lightgcn_pipeline_parent/per_user_recommendation_metrics_baseline.csv"

# credibility-aware LightGCN per-user metrics
CRED_AWARE_METRICS = BASE_DIR / "dataset/lightgcn_pipeline_cu_message_feature_parent/per_user_recommendation_metrics.csv"

# credibility score file
CREDIBILITY_CSV = BASE_DIR / "dataset/graph_pyg_parent_asin_feature/credibility_scores_minmax_with_user_id_new_label.csv"

# raw interactions
RAW_JSONL = BASE_DIR / "dataset/Clothing_Shoes_and_Jewelry.jsonl"

# outputs
OUTPUT_SUMMARY = BASE_DIR / "dataset/baseline_vs_credibility_aware_validation.csv"
OUTPUT_USER_LEVEL = BASE_DIR / "dataset/baseline_vs_credibility_aware_user_level.csv"


# ===============================
# LOAD DATA
# ===============================
baseline_df = pd.read_csv(BASELINE_METRICS)
credaware_df = pd.read_csv(CRED_AWARE_METRICS)
cred_df = pd.read_csv(CREDIBILITY_CSV)

print("Baseline columns:", baseline_df.columns.tolist())
print("Cred-aware columns:", credaware_df.columns.tolist())
print("Credibility columns:", cred_df.columns.tolist())

# expected:
# baseline_df:   user_idx, precision10, recall10, ndcg10, precision20, recall20, ndcg20
# credaware_df:  user_idx, precision10, recall10, ndcg10, precision20, recall20, ndcg20
# cred_df:       user_id, user_idx, credibility

required_metric_cols = {
    "user_idx", "precision10", "recall10", "ndcg10",
    "precision20", "recall20", "ndcg20"
}
required_cred_cols = {"user_id", "user_idx", "credibility"}

missing_base = required_metric_cols - set(baseline_df.columns)
missing_credaware = required_metric_cols - set(credaware_df.columns)
missing_cred = required_cred_cols - set(cred_df.columns)

if missing_base:
    raise ValueError(f"Missing columns in baseline metrics file: {missing_base}")
if missing_credaware:
    raise ValueError(f"Missing columns in cred-aware metrics file: {missing_credaware}")
if missing_cred:
    raise ValueError(f"Missing columns in credibility CSV: {missing_cred}")


# ===============================
# RENAME METRIC COLUMNS
# ===============================
baseline_df = baseline_df.rename(columns={
    "precision10": "precision10_base",
    "recall10": "recall10_base",
    "ndcg10": "ndcg10_base",
    "precision20": "precision20_base",
    "recall20": "recall20_base",
    "ndcg20": "ndcg20_base",
})

credaware_df = credaware_df.rename(columns={
    "precision10": "precision10_cred",
    "recall10": "recall10_cred",
    "ndcg10": "ndcg10_cred",
    "precision20": "precision20_cred",
    "recall20": "recall20_cred",
    "ndcg20": "ndcg20_cred",
})


# ===============================
# MERGE BOTH MODELS
# ===============================
df = baseline_df.merge(credaware_df, on="user_idx", how="inner")
print("After baseline + cred-aware merge:", df.shape)

# add user_id + credibility
df = df.merge(
    cred_df[["user_id", "user_idx", "credibility"]],
    on="user_idx",
    how="inner"
)
print("After adding credibility:", df.shape)


# ===============================
# BUILD INTERACTION COUNTS
# ===============================
user_interactions = Counter()

with open(RAW_JSONL, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        uid = rec.get("user_id")
        iid = rec.get("parent_asin")
        rating = rec.get("rating")

        if uid is None or iid is None or rating is None:
            continue

        try:
            rating = float(rating)
        except Exception:
            continue

        # same threshold as LightGCN positive interaction
        if rating >= 4.0:
            user_interactions[uid] += 1

interaction_df = pd.DataFrame(
    user_interactions.items(),
    columns=["user_id", "interaction_count"]
)

print("interaction_df shape:", interaction_df.shape)

df = df.merge(interaction_df, on="user_id", how="left")
df["interaction_count"] = df["interaction_count"].fillna(0).astype(int)

print("After adding interaction_count:", df.shape)


# ===============================
# ACTIVITY BUCKETS
# ===============================
def bucket_interactions(x):
    if x <= 5:
        return "Low Activity"
    elif x <= 20:
        return "Medium Activity"
    else:
        return "High Activity"

df["activity_bucket"] = df["interaction_count"].apply(bucket_interactions)


# ===============================
# CREDIBILITY GROUPS
# ===============================
try:
    df["cred_group"] = pd.qcut(
        df["credibility"],
        q=3,
        labels=["Low Credibility", "Medium Credibility", "High Credibility"],
        duplicates="drop"
    )
except ValueError:
    ranks = df["credibility"].rank(method="first")
    df["cred_group"] = pd.qcut(
        ranks,
        q=3,
        labels=["Low Credibility", "Medium Credibility", "High Credibility"]
    )


# ===============================
# USER-LEVEL IMPROVEMENTS
# ===============================
metric_pairs = [
    ("precision10_base", "precision10_cred", "precision10_diff"),
    ("recall10_base", "recall10_cred", "recall10_diff"),
    ("ndcg10_base", "ndcg10_cred", "ndcg10_diff"),
    ("precision20_base", "precision20_cred", "precision20_diff"),
    ("recall20_base", "recall20_cred", "recall20_diff"),
    ("ndcg20_base", "ndcg20_cred", "ndcg20_diff"),
]

for base_col, cred_col, diff_col in metric_pairs:
    df[diff_col] = df[cred_col] - df[base_col]


# ===============================
# SUMMARY TABLE
# ===============================
agg_dict = {
    "precision10_base": "mean",
    "recall10_base": "mean",
    "ndcg10_base": "mean",
    "precision20_base": "mean",
    "recall20_base": "mean",
    "ndcg20_base": "mean",

    "precision10_cred": "mean",
    "recall10_cred": "mean",
    "ndcg10_cred": "mean",
    "precision20_cred": "mean",
    "recall20_cred": "mean",
    "ndcg20_cred": "mean",

    "precision10_diff": "mean",
    "recall10_diff": "mean",
    "ndcg10_diff": "mean",
    "precision20_diff": "mean",
    "recall20_diff": "mean",
    "ndcg20_diff": "mean",

    "user_idx": "count",
}

summary = (
    df.groupby(["activity_bucket", "cred_group"], observed=False)
      .agg(agg_dict)
      .reset_index()
      .rename(columns={"user_idx": "user_count"})
)

print("\nGrouped comparison summary:")
print(summary)


# ===============================
# % USERS IMPROVED
# ===============================
improve_summary = (
    df.groupby(["activity_bucket", "cred_group"], observed=False)
      .agg(
          users=("user_idx", "count"),
          pct_precision10_improved=("precision10_diff", lambda x: (x > 0).mean() * 100),
          pct_recall10_improved=("recall10_diff", lambda x: (x > 0).mean() * 100),
          pct_ndcg10_improved=("ndcg10_diff", lambda x: (x > 0).mean() * 100),
          pct_precision20_improved=("precision20_diff", lambda x: (x > 0).mean() * 100),
          pct_recall20_improved=("recall20_diff", lambda x: (x > 0).mean() * 100),
          pct_ndcg20_improved=("ndcg20_diff", lambda x: (x > 0).mean() * 100),
      )
      .reset_index()
)

print("\n% Users improved summary:")
print(improve_summary)


# ===============================
# MERGE BOTH SUMMARIES
# ===============================
final_summary = summary.merge(
    improve_summary,
    on=["activity_bucket", "cred_group"],
    how="left"
)

print("\nFinal summary:")
print(final_summary)


# ===============================
# SAVE FILES
# ===============================
df.to_csv(OUTPUT_USER_LEVEL, index=False)
final_summary.to_csv(OUTPUT_SUMMARY, index=False)

print("\nSaved user-level comparison to:")
print(OUTPUT_USER_LEVEL)

print("\nSaved grouped summary to:")
print(OUTPUT_SUMMARY)


# ===============================
# EASY-TO-READ PIVOTS
# ===============================
pivot_ndcg10_diff = final_summary.pivot(
    index="activity_bucket",
    columns="cred_group",
    values="ndcg10_diff"
)

pivot_recall20_diff = final_summary.pivot(
    index="activity_bucket",
    columns="cred_group",
    values="recall20_diff"
)

print("\nMean NDCG@10 Improvement (Cred-aware - Baseline):")
print(pivot_ndcg10_diff)

print("\nMean Recall@20 Improvement (Cred-aware - Baseline):")
print(pivot_recall20_diff)

# ===============================
# CLEAN COMPARISON TABLE (THESIS READY)
# ===============================

comparison_table = final_summary[[
    "activity_bucket",
    "cred_group",

    # Baseline
    "ndcg10_base",
    "recall20_base",

    # Credibility-aware
    "ndcg10_cred",
    "recall20_cred",

    # Improvement
    "ndcg10_diff",
    "recall20_diff",

    "user_count"
]].copy()

# Rename columns for clarity (nice for thesis / slides)
comparison_table = comparison_table.rename(columns={
    "activity_bucket": "Activity",
    "cred_group": "Credibility",

    "ndcg10_base": "Baseline NDCG@10",
    "ndcg10_cred": "Cred-Aware NDCG@10",
    "ndcg10_diff": "Improvement NDCG@10",

    "recall20_base": "Baseline Recall@20",
    "recall20_cred": "Cred-Aware Recall@20",
    "recall20_diff": "Improvement Recall@20",

    "user_count": "Users"
})

# Optional: round values for cleaner display
comparison_table = comparison_table.round(4)

print("\n=== FINAL COMPARISON TABLE ===")
print(comparison_table)

# Save nicely
OUTPUT_COMPARISON = BASE_DIR / "dataset/final_comparison_table.csv"
comparison_table.to_csv(OUTPUT_COMPARISON, index=False)

print("\nSaved final comparison table to:")
print(OUTPUT_COMPARISON)