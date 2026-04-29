import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ===============================
# PATHS
# ===============================
BASE_DIR = Path("/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System")
INPUT_TABLE = BASE_DIR / "dataset/final_comparison_table.csv"
PLOT_DIR = BASE_DIR / "dataset/plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(INPUT_TABLE)

print("Loaded comparison table:")
print(df.head())

# make combined label for grouped bar charts
df["Group"] = df["Activity"] + "\n" + df["Credibility"]

# consistent ordering
activity_order = ["Low Activity", "Medium Activity", "High Activity"]
cred_order = ["Low Credibility", "Medium Credibility", "High Credibility"]

# ===============================
# PLOT 1: GROUPED BAR CHART - NDCG@10
# ===============================
x = range(len(df))
width = 0.35

plt.figure(figsize=(14, 6))
plt.bar([i - width / 2 for i in x], df["Baseline NDCG@10"], width=width, label="Baseline")
plt.bar([i + width / 2 for i in x], df["Cred-Aware NDCG@10"], width=width, label="Credibility-Aware")

plt.xticks(list(x), df["Group"], rotation=30, ha="right")
plt.ylabel("NDCG@10")
plt.title("Baseline vs Credibility-Aware LightGCN by User Group (NDCG@10)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "ndcg10_bar_chart.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# ===============================
# PLOT 2: GROUPED BAR CHART - RECALL@20
# ===============================
plt.figure(figsize=(14, 6))
plt.bar([i - width / 2 for i in x], df["Baseline Recall@20"], width=width, label="Baseline")
plt.bar([i + width / 2 for i in x], df["Cred-Aware Recall@20"], width=width, label="Credibility-Aware")

plt.xticks(list(x), df["Group"], rotation=30, ha="right")
plt.ylabel("Recall@20")
plt.title("Baseline vs Credibility-Aware LightGCN by User Group (Recall@20)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "recall20_bar_chart.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# ===============================
# PLOT 3: HEATMAP - NDCG@10 IMPROVEMENT
# ===============================
heatmap_ndcg = df.pivot(
    index="Activity",
    columns="Credibility",
    values="Improvement NDCG@10"
)

heatmap_ndcg = heatmap_ndcg.reindex(index=activity_order, columns=cred_order)

plt.figure(figsize=(8, 5))
plt.imshow(heatmap_ndcg, aspect="auto")
plt.colorbar(label="Improvement NDCG@10")
plt.xticks(range(len(heatmap_ndcg.columns)), heatmap_ndcg.columns)
plt.yticks(range(len(heatmap_ndcg.index)), heatmap_ndcg.index)
plt.title("Improvement Heatmap: Credibility-Aware - Baseline (NDCG@10)")

for i in range(len(heatmap_ndcg.index)):
    for j in range(len(heatmap_ndcg.columns)):
        val = heatmap_ndcg.iloc[i, j]
        if pd.notna(val):
            plt.text(j, i, f"{val:.3f}", ha="center", va="center")

plt.tight_layout()
plt.savefig(PLOT_DIR / "ndcg10_improvement_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# ===============================
# PLOT 4: HEATMAP - RECALL@20 IMPROVEMENT
# ===============================
heatmap_recall = df.pivot(
    index="Activity",
    columns="Credibility",
    values="Improvement Recall@20"
)

heatmap_recall = heatmap_recall.reindex(index=activity_order, columns=cred_order)

plt.figure(figsize=(8, 5))
plt.imshow(heatmap_recall, aspect="auto")
plt.colorbar(label="Improvement Recall@20")
plt.xticks(range(len(heatmap_recall.columns)), heatmap_recall.columns)
plt.yticks(range(len(heatmap_recall.index)), heatmap_recall.index)
plt.title("Improvement Heatmap: Credibility-Aware - Baseline (Recall@20)")

for i in range(len(heatmap_recall.index)):
    for j in range(len(heatmap_recall.columns)):
        val = heatmap_recall.iloc[i, j]
        if pd.notna(val):
            plt.text(j, i, f"{val:.3f}", ha="center", va="center")

plt.tight_layout()
plt.savefig(PLOT_DIR / "recall20_improvement_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# ===============================
# OPTIONAL: SORTED TABLE FOR CHECKING
# ===============================
sorted_df = df.sort_values(by="Improvement NDCG@10", ascending=False)
print("\nSorted by Improvement NDCG@10:")
print(sorted_df)

print("\nPlots saved in:")
print(PLOT_DIR)
print("\nSaved files:")
print(PLOT_DIR / "ndcg10_bar_chart.png")
print(PLOT_DIR / "recall20_bar_chart.png")
print(PLOT_DIR / "ndcg10_improvement_heatmap.png")
print(PLOT_DIR / "recall20_improvement_heatmap.png")