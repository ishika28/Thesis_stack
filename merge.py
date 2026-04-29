import pickle, csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR  = BASE_DIR / "dataset" / "graph_pyg_parent_asin"

user2idx_path = OUT_DIR / "user2idx.pkl"
cred_idx_path = OUT_DIR / "credibility_scores_minmax.csv"
out_path      = OUT_DIR / "credibility_scores_minmax_with_user_id.csv"

user2idx = pickle.load(open(user2idx_path, "rb"))
idx2user = {v: k for k, v in user2idx.items()}

with open(cred_idx_path, "r", encoding="utf-8") as f, open(out_path, "w", encoding="utf-8", newline="") as g:
    r = csv.reader(f)
    next(r)  # header
    w = csv.writer(g)
    w.writerow(["user_id", "credibility"])
    for row in r:
        uidx = int(row[0])
        c = float(row[1])
        user_id = idx2user.get(uidx)
        if user_id is not None:
            w.writerow([user_id, c])

print("Saved:", out_path)
print("Used:", user2idx_path)
print("Read:", cred_idx_path)
