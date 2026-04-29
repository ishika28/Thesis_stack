import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LABEL_FILE = os.path.join(BASE_DIR, "dataset", "user_labels_new.csv")

FALLBACK_DATASET_DIR = "/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System/dataset"

if not os.path.exists(LABEL_FILE):
    LABEL_FILE = os.path.join(FALLBACK_DATASET_DIR, "user_labels_new.csv")

OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -------- load
df = pd.read_csv(LABEL_FILE)
df.columns = df.columns.str.strip()

# normalize label column
df["label"] = df["label"].astype(str).str.strip().str.lower()

# order for consistent thesis presentation
label_order = ["fake", "genuine", "unlabeled"]

# -------- plot
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="label",
    order=label_order
)

plt.title("Distribution of User Labels")
plt.xlabel("User Type")
plt.ylabel("Number of Users")
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_FOLDER, "label_distribution.png"), dpi=300)
plt.close()

print("✅ Label distribution plot saved in:", OUTPUT_FOLDER)
print(df["label"].value_counts())