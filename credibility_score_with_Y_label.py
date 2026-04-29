import os
import csv
import json
import math
import random
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# PATHS / CONFIG
# =========================
BASE_DIR = Path("/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System")
DATASET_DIR = BASE_DIR / "dataset"
OUT_DIR = BASE_DIR / "graph_pyg_parent_asin_feature"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_JSONL = DATASET_DIR / "Clothing_Shoes_and_Jewelry.jsonl"
LABELS_CSV = OUT_DIR / "user_labels_optionB.csv"
LABELED_JSONL = OUT_DIR / "clothing_parent_labeled.jsonl"
FEATURES_CSV = OUT_DIR / "user_features_optionB.csv"
LABELED_FEATURED_JSONL = OUT_DIR / "clothing_parent_labeled_featured.jsonl"

PRINT_EVERY = 1_000_000
SKIP_IF_EXISTS = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Option B labeling params -----
HELPFUL_VOTE_THRESHOLD = 5
MIN_REVIEWS = 5
PERCENTILE_P = 0.30

# ----- Credibility model params -----
SEED = 42
TRAIN_FRAC = 0.80
BATCH_SIZE = 1024
EPOCHS = 12
LR = 1e-3
HIDDEN_DIM = 64
SLAS_K = 30
ITEM_SAMPLE_RATIO = 0.7
LAMBDA_SMOOTH = 0.10
LAMBDA_CONT = 0.10
TAU_TEMP = 0.20
TEMP_SPLIT = 0.50
SMOOTH_MIN_W = 0.05

EDGE_ATTR_KEYS = ["rating", "helpful_vote", "timestamp"]
LABEL_MAP = {"fake": 0, "genuine": 1}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =========================
# UTILITIES
# =========================
def ensure_outdir():
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def assert_exists(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"[{name}] Not found: {path}")


def safe_json_loads(line: str):
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except Exception:
        return None


def iter_jsonl_safe(path: Path):
    assert_exists(path, str(path))
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            r = safe_json_loads(line)
            if r is None:
                bad += 1
                if bad <= 5:
                    print(f"[WARN] Bad JSON at line {i}")
                continue
            yield r
    if bad > 0:
        print(f"[WARN] Total bad JSON lines skipped: {bad:,}")


def to_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default


def log_safe(x):
    return math.log(max(float(x), 1e-12))

# =========================
# STEP 1: Option B User Labels
# =========================
def step1_build_user_labels_option_b(raw_jsonl: Path, out_csv: Path):
    if SKIP_IF_EXISTS and out_csv.exists():
        print(f"[SKIP] labels CSV exists: {out_csv}")
        return

    assert_exists(raw_jsonl, "RAW_JSONL")

    print("\n[STEP 1] Building user labels (Option B: percentile-based on Ru)...")
    print(f"  HELPFUL_VOTE_THRESHOLD={HELPFUL_VOTE_THRESHOLD}")
    print(f"  MIN_REVIEWS={MIN_REVIEWS}")
    print(f"  PERCENTILE_P={PERCENTILE_P} (bottom={PERCENTILE_P*100:.0f}%, top={PERCENTILE_P*100:.0f}%)")

    total_reviews = defaultdict(int)
    helpful_reviews = defaultdict(int)

    for r in iter_jsonl_safe(raw_jsonl):
        user = r.get("user_id")
        if not user:
            continue
        total_reviews[user] += 1
        hv = r.get("helpful_vote", 0)
        try:
            hv = int(hv)
        except Exception:
            hv = 0
        if hv > HELPFUL_VOTE_THRESHOLD:
            helpful_reviews[user] += 1

    active_ru = []
    for user, total in total_reviews.items():
        if total >= MIN_REVIEWS:
            helpful = helpful_reviews[user]
            ru = helpful / total if total > 0 else 0.0
            active_ru.append(ru)

    if len(active_ru) == 0:
        raise RuntimeError("No active users found. Try lowering MIN_REVIEWS.")

    active_ru = np.array(active_ru, dtype=np.float64)
    low_q = np.quantile(active_ru, PERCENTILE_P)
    high_q = np.quantile(active_ru, 1.0 - PERCENTILE_P)

    print(f"[STEP 1] Active users (total_reviews >= {MIN_REVIEWS}): {len(active_ru):,}")
    print(f"[STEP 1] Ru percentile thresholds: low_q={low_q:.6f} | high_q={high_q:.6f}")

    label_counts = {"fake": 0, "genuine": 0, "unlabeled": 0}
    forced_unlabeled_due_to_min_reviews = 0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "total_reviews", "helpful_reviews", "Ru", "label"])
        for user, total in total_reviews.items():
            helpful = helpful_reviews[user]
            Ru = helpful / total if total > 0 else 0.0
            if total < MIN_REVIEWS:
                label = "unlabeled"
                forced_unlabeled_due_to_min_reviews += 1
            else:
                if Ru <= low_q:
                    label = "fake"
                elif Ru >= high_q:
                    label = "genuine"
                else:
                    label = "unlabeled"
            label_counts[label] += 1
            writer.writerow([user, total, helpful, f"{Ru:.6f}", label])

    print(f"[STEP 1] Labels saved → {out_csv}")
    print("[STEP 1] Label Distribution:")
    for k, v in label_counts.items():
        print(f"   {k}: {v:,}")
    print(f"[STEP 1] Forced to 'unlabeled' due to total_reviews < MIN_REVIEWS: {forced_unlabeled_due_to_min_reviews:,}")

# =========================
# STEP 2: Merge labels into JSONL
# =========================
def step2_merge_labels(raw_jsonl: Path, labels_csv: Path, out_jsonl: Path):
    if SKIP_IF_EXISTS and out_jsonl.exists():
        print(f"[SKIP] labeled JSONL exists: {out_jsonl}")
        return

    assert_exists(raw_jsonl, "RAW_JSONL")
    assert_exists(labels_csv, "LABELS_CSV")

    user2lab = {}
    with open(labels_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user2lab[row["user_id"]] = (float(row["Ru"]), row["label"])

    print(f"[LABEL-MERGE] Loaded users: {len(user2lab):,}")

    missing = 0
    written = 0
    bad_lines = 0
    with open(raw_jsonl, "r", encoding="utf-8", errors="replace") as fin, open(out_jsonl, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            r = safe_json_loads(line)
            if r is None:
                bad_lines += 1
                continue
            u = r.get("user_id")
            if u in user2lab:
                Ru, label = user2lab[u]
                r["Ru"] = Ru
                r["label"] = label
            else:
                r["Ru"] = None
                r["label"] = None
                missing += 1
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            written += 1
            if i % PRINT_EVERY == 0:
                print(f"[LABEL-MERGE] {i:,} lines | written={written:,} bad={bad_lines:,} missing_users={missing:,}")

    print(f"[LABEL-MERGE] Done. written={written:,} bad_lines={bad_lines:,} missing_users={missing:,}")
    print(f"[LABEL-MERGE] Saved → {out_jsonl}")

# =========================
# STEP 3: Compute User Features
# =========================
def step3_compute_user_features(labeled_jsonl: Path, out_csv: Path):
    if SKIP_IF_EXISTS and out_csv.exists():
        print(f"[SKIP] features CSV exists: {out_csv}")
        return

    assert_exists(labeled_jsonl, "LABELED_JSONL")
    print("\n[STEP 3] Computing user features...")

    user_rating_counts = defaultdict(lambda: Counter())
    user_rating_sum = defaultdict(float)
    user_rating_n = defaultdict(int)
    user_lengths = defaultdict(list)
    user_timestamps = defaultdict(list)

    item_rating_sum = defaultdict(float)
    item_rating_n = defaultdict(int)

    total = 0
    for r in iter_jsonl_safe(labeled_jsonl):
        total += 1
        u = r.get("user_id")
        item = r.get("parent_asin")
        rating = to_float(r.get("rating"), default=None)
        if not u or not item or rating is None:
            continue
        rating_int = int(round(rating))
        rating_int = min(5, max(1, rating_int))
        user_rating_counts[u][rating_int] += 1
        user_rating_sum[u] += rating
        user_rating_n[u] += 1
        text = (r.get("text") or "").strip()
        user_lengths[u].append(len(text.split()))
        ts = to_float(r.get("timestamp"), default=None)
        if ts is not None:
            user_timestamps[u].append(ts)
        item_rating_sum[item] += rating
        item_rating_n[item] += 1
        if total % PRINT_EVERY == 0:
            print(f"[FEAT] pass1 {total:,}")

    item_mean = {it: item_rating_sum[it] / max(item_rating_n[it], 1) for it in item_rating_sum}

    user_absdev_sum = defaultdict(float)
    user_absdev_n = defaultdict(int)
    total2 = 0
    for r in iter_jsonl_safe(labeled_jsonl):
        total2 += 1
        u = r.get("user_id")
        item = r.get("parent_asin")
        rating = to_float(r.get("rating"), default=None)
        if not u or not item or rating is None:
            continue
        mu_i = item_mean.get(item, rating)
        user_absdev_sum[u] += abs(rating - mu_i)
        user_absdev_n[u] += 1
        if total2 % PRINT_EVERY == 0:
            print(f"[FEAT] pass2 {total2:,}")

    def rating_entropy(counts: Counter):
        n = sum(counts.values())
        if n <= 0:
            return 0.0
        ent = 0.0
        for k in range(1, 6):
            c = counts.get(k, 0)
            if c > 0:
                p = c / n
                ent -= p * math.log(p, 2)
        return ent

    def extremity_ratio(counts: Counter):
        n = sum(counts.values())
        if n <= 0:
            return 0.0
        return (counts.get(1, 0) + counts.get(5, 0)) / n

    def lexical_diversity_from_lengths(lengths):
        if not lengths:
            return 0.0
        return float(np.mean([1.0 / max(1, l) for l in lengths]))

    def review_length_discrepancy(lengths):
        if not lengths:
            return 0.0
        arr = np.array(lengths, dtype=np.float32)
        mu = float(arr.mean())
        return float(np.mean(np.abs(np.log1p(arr) - np.log1p(mu))))

    def review_burst_count(timestamps):
        if not timestamps:
            return 0.0
        arr = np.array(sorted(timestamps), dtype=np.float64)
        day_ms = 24 * 60 * 60 * 1000.0
        bins = np.floor(arr / day_ms)
        cnt = Counter(bins.tolist())
        bursts = sum(1 for _, c in cnt.items() if c >= 3)
        return float(bursts)

    users = sorted(user_rating_n.keys())
    rows = []
    for idx, u in enumerate(users, 1):
        counts = user_rating_counts[u]
        n = user_rating_n[u]
        aad = user_absdev_sum[u] / max(user_absdev_n[u], 1)
        row = {
            "user_id": u,
            "num_reviews": n,
            "rating_entropy": rating_entropy(counts),
            "extremity_ratio": extremity_ratio(counts),
            "average_rating_deviation": aad,
            "review_burst_count": review_burst_count(user_timestamps[u]),
            "lexical_diversity": lexical_diversity_from_lengths(user_lengths[u]),
            "review_length_discrepancy": review_length_discrepancy(user_lengths[u]),
        }
        rows.append(row)
        if idx % PRINT_EVERY == 0:
            print(f"[FEAT] build rows {idx:,}/{len(users):,}")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[FEAT] Saved → {out_csv} | shape={df.shape}")

# =========================
# STEP 4: Merge features into JSONL
# =========================
def step4_merge_features(features_csv: Path, labeled_jsonl: Path, out_jsonl: Path):
    if SKIP_IF_EXISTS and out_jsonl.exists():
        print(f"[SKIP] labeled+featured JSONL exists: {out_jsonl}")
        return

    assert_exists(features_csv, "FEATURES_CSV")
    assert_exists(labeled_jsonl, "LABELED_JSONL")

    feat_df = pd.read_csv(features_csv)
    feat_cols = [c for c in feat_df.columns if c != "user_id"]
    feat_map = {}
    for _, row in feat_df.iterrows():
        feat_map[row["user_id"]] = {c: (None if pd.isna(row[c]) else float(row[c])) for c in feat_cols}

    print(f"[MERGE-FEAT] Loaded features for users: {len(feat_map):,}")

    written = 0
    missing = 0
    bad_lines = 0
    with open(labeled_jsonl, "r", encoding="utf-8", errors="replace") as fin, open(out_jsonl, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            r = safe_json_loads(line)
            if r is None:
                bad_lines += 1
                continue
            u = r.get("user_id")
            feats = feat_map.get(u)
            if feats is None:
                missing += 1
                for c in feat_cols:
                    r[c] = None
            else:
                for c, v in feats.items():
                    r[c] = v
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            written += 1
            if i % PRINT_EVERY == 0:
                print(f"[MERGE-FEAT] {i:,} lines | written={written:,} bad={bad_lines:,} missing_users={missing:,}")

    print(f"[MERGE-FEAT] Done. written={written:,} bad_lines={bad_lines:,} missing_users={missing:,}")
    print(f"[MERGE-FEAT] Saved → {out_jsonl}")

# =========================
# STEP 5: Build Heterogeneous Graph
# =========================
def pass1_build_maps_and_stats(labeled_featured_jsonl: Path):
    assert_exists(labeled_featured_jsonl, "LABELED_FEATURED_JSONL")
    print("\n[STEP 5 / Pass 1] Building user/item maps and item rating stats...")

    user2idx, item2idx = {}, {}
    item_rating_sum, item_rating_n = defaultdict(float), defaultdict(int)
    user_feats = {}
    user_labels = {}

    total = 0
    for r in iter_jsonl_safe(labeled_featured_jsonl):
        total += 1
        u = r.get("user_id")
        i = r.get("parent_asin")
        rating = to_float(r.get("rating"), default=None)
        if not u or not i or rating is None:
            continue
        if u not in user2idx:
            user2idx[u] = len(user2idx)
            feat = [
                to_float(r.get("rating_entropy"), 0.0),
                to_float(r.get("extremity_ratio"), 0.0),
                to_float(r.get("average_rating_deviation"), 0.0),
                to_float(r.get("review_burst_count"), 0.0),
                to_float(r.get("lexical_diversity"), 0.0),
                to_float(r.get("review_length_discrepancy"), 0.0),
                to_float(r.get("num_reviews"), 0.0),
            ]
            user_feats[u] = feat
            lab = r.get("label")
            user_labels[u] = LABEL_MAP.get(lab, -1)
        if i not in item2idx:
            item2idx[i] = len(item2idx)
        item_rating_sum[i] += rating
        item_rating_n[i] += 1
        if total % PRINT_EVERY == 0:
            print(f"[PASS1] {total:,} lines | users={len(user2idx):,} items={len(item2idx):,}")

    num_users = len(user2idx)
    num_items = len(item2idx)
    item_mean = {i: item_rating_sum[i] / max(item_rating_n[i], 1) for i in item2idx.keys()}

    user_x = np.zeros((num_users, 7), dtype=np.float32)
    user_y = np.full((num_users,), -1, dtype=np.int64)
    for u, idx in user2idx.items():
        user_x[idx] = np.asarray(user_feats[u], dtype=np.float32)
        user_y[idx] = int(user_labels.get(u, -1))

    item_x = np.zeros((num_items, 1), dtype=np.float32)
    for i, idx in item2idx.items():
        item_x[idx, 0] = float(item_mean.get(i, 0.0))

    stats = {
        "num_users": num_users,
        "num_items": num_items,
        "item_mean": item_mean,
    }
    print(f"[PASS1] Done | users={num_users:,} items={num_items:,}")
    return user2idx, item2idx, user_x, user_y, item_mean, item_x, stats


def pass2_write_edges(labeled_featured_jsonl: Path, user2idx: dict, item2idx: dict, item_mean: dict, stats: dict):
    print("\n[STEP 5 / Pass 2] Writing edges and edge attributes...")
    src_path = OUT_DIR / "edge_src.npy"
    dst_path = OUT_DIR / "edge_dst.npy"
    attr_path = OUT_DIR / "edge_attr.npy"

    srcs, dsts, attrs = [], [], []
    total = 0
    for r in iter_jsonl_safe(labeled_featured_jsonl):
        total += 1
        u = r.get("user_id")
        i = r.get("parent_asin")
        rating = to_float(r.get("rating"), default=None)
        if not u or not i or rating is None:
            continue
        if u not in user2idx or i not in item2idx:
            continue
        helpful = to_float(r.get("helpful_vote"), 0.0)
        ts = to_float(r.get("timestamp"), 0.0)
        srcs.append(user2idx[u])
        dsts.append(item2idx[i])
        attrs.append([float(rating), float(helpful), float(ts)])
        if total % PRINT_EVERY == 0:
            print(f"[PASS2] {total:,} lines | edges={len(srcs):,}")

    src = np.asarray(srcs, dtype=np.int64)
    dst = np.asarray(dsts, dtype=np.int64)
    ea = np.asarray(attrs, dtype=np.float32)

    np.save(src_path, src)
    np.save(dst_path, dst)
    np.save(attr_path, ea)

    print(f"[PASS2] Saved edges → {src_path}, {dst_path}, {attr_path} | E={len(src):,}")
    return src_path, dst_path, attr_path, len(src)


def save_mappings(user2idx: dict, item2idx: dict):
    import pickle
    with open(OUT_DIR / "user2idx.pkl", "wb") as f:
        pickle.dump(user2idx, f)
    with open(OUT_DIR / "item2idx.pkl", "wb") as f:
        pickle.dump(item2idx, f)
    print(f"[MAP] Saved user2idx/item2idx to {OUT_DIR}")


def export_pyg(user_x, user_y, item_x, src_path: Path, dst_path: Path, attr_path: Path, E_written: int):
    print("\n[STEP 5 / Export] Saving minimal PyG-like graph bundle (.pt)...")
    src = np.load(src_path)
    dst = np.load(dst_path)
    ea = np.load(attr_path)

    bundle = {
        "user_x": torch.tensor(user_x, dtype=torch.float32),
        "user_y": torch.tensor(user_y, dtype=torch.long),
        "item_x": torch.tensor(item_x, dtype=torch.float32),
        "edge_index_u2i": torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long),
        "edge_attr_u2i": torch.tensor(ea, dtype=torch.float32),
        "num_users": int(user_x.shape[0]),
        "num_items": int(item_x.shape[0]),
        "edge_attr_keys": EDGE_ATTR_KEYS,
    }

    out_pt = OUT_DIR / "graph_parent_asin_feature.pt"
    torch.save(bundle, out_pt)
    print(f"[EXPORT] Saved graph bundle → {out_pt}")
    return out_pt

# =========================
# STEP 6: Credibility Model
# =========================
class BiMessageBlock(nn.Module):
    def __init__(self, d_u: int, d_i: int, d_e: int, hidden: int):
        super().__init__()
        self.mlp_u2i = nn.Sequential(
            nn.Linear(d_u + d_e, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.mlp_i2u = nn.Sequential(
            nn.Linear(d_i + d_e, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.up_u = nn.Linear(d_u + hidden, hidden)
        self.up_i = nn.Linear(d_i + hidden, hidden)
        self.w_head = nn.Sequential(nn.Linear(d_u + d_e, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward_u2i(self, h_u, h_i, edge_u2i, ea_u2i):
        if edge_u2i.size(1) == 0:
            return h_i.new_zeros((h_i.size(0), self.up_i.out_features)), h_i.new_zeros((0,))
        src = edge_u2i[0]
        dst = edge_u2i[1]
        x = torch.cat([h_u[src], ea_u2i], dim=-1)
        m = self.mlp_u2i(x)
        w = torch.sigmoid(self.w_head(x)).squeeze(-1)
        m = m * w.unsqueeze(-1)
        agg = h_i.new_zeros((h_i.size(0), m.size(1)))
        agg.index_add_(0, dst, m)
        deg = torch.bincount(dst, minlength=h_i.size(0)).clamp(min=1).float().unsqueeze(-1)
        agg = agg / deg
        h_i_new = self.up_i(torch.cat([h_i, agg], dim=-1))
        return h_i_new, w

    def forward_i2u(self, h_i, h_u, edge_i2u, ea_i2u):
        if edge_i2u.size(1) == 0:
            return h_u.new_zeros((h_u.size(0), self.up_u.out_features))
        src = edge_i2u[0]
        dst = edge_i2u[1]
        x = torch.cat([h_i[src], ea_i2u], dim=-1)
        m = self.mlp_i2u(x)
        agg = h_u.new_zeros((h_u.size(0), m.size(1)))
        agg.index_add_(0, dst, m)
        deg = torch.bincount(dst, minlength=h_u.size(0)).clamp(min=1).float().unsqueeze(-1)
        agg = agg / deg
        h_u_new = self.up_u(torch.cat([h_u, agg], dim=-1))
        return h_u_new


class CredModel(nn.Module):
    def __init__(self, d_user: int, d_item: int, hidden: int, edge_attr_keys):
        super().__init__()
        d_e = len(edge_attr_keys)
        self.user_in = nn.Linear(d_user, hidden)
        self.item_in = nn.Linear(d_item, hidden)
        self.block1 = BiMessageBlock(hidden, hidden, d_e, hidden)
        self.block2 = BiMessageBlock(hidden, hidden, d_e, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward_subgraph(self, x_u, x_i, e_u2i, ea_u2i, e_i2u, ea_i2u):
        h_u0 = self.user_in(x_u)
        h_i0 = self.item_in(x_i)
        h_i1, w1 = self.block1.forward_u2i(h_u0, h_i0, e_u2i, ea_u2i)
        h_u2 = self.block2.forward_i2u(h_i1, h_u0, e_i2u, ea_i2u)
        logit = self.head(h_u2).squeeze(-1)
        pred = torch.sigmoid(logit)
        return pred, h_u2, h_i1, w1


def info_nce(z1, z2, tau=0.2):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, labels)


def train_and_export_credibility(graph_pt: Path, idx2user: list):
    print("\n[STEP 6] Training credibility model and exporting scores...")
    assert_exists(graph_pt, "GRAPH_PT")

    bundle = torch.load(graph_pt, map_location="cpu")
    user_x_all = bundle["user_x"]
    user_y_all = bundle["user_y"]
    item_x_all = bundle["item_x"]
    edge_u2i_all = bundle["edge_index_u2i"]
    ea_u2i_all = bundle["edge_attr_u2i"]
    num_users = int(bundle["num_users"])
    num_items = int(bundle["num_items"])

    device = DEVICE
    rng = np.random.default_rng(SEED)

    u_all = edge_u2i_all[0].numpy()
    i_all = edge_u2i_all[1].numpy()
    E = edge_u2i_all.size(1)

    user_to_items = [[] for _ in range(num_users)]
    user_to_eids = [[] for _ in range(num_users)]
    item_to_users = [[] for _ in range(num_items)]
    item_to_eids = [[] for _ in range(num_items)]
    for eid in range(E):
        u = int(u_all[eid])
        i = int(i_all[eid])
        user_to_items[u].append(i)
        user_to_eids[u].append(eid)
        item_to_users[i].append(u)
        item_to_eids[i].append(eid)

    u_ptr = np.zeros(num_users + 1, dtype=np.int64)
    u_nbr_items, u_eids = [], []
    for u in range(num_users):
        u_ptr[u + 1] = u_ptr[u] + len(user_to_items[u])
        u_nbr_items.extend(user_to_items[u])
        u_eids.extend(user_to_eids[u])
    u_nbr_items = np.asarray(u_nbr_items, dtype=np.int64)
    u_eids = np.asarray(u_eids, dtype=np.int64)

    i_ptr = np.zeros(num_items + 1, dtype=np.int64)
    i_nbr_users, i_eids = [], []
    for i in range(num_items):
        i_ptr[i + 1] = i_ptr[i] + len(item_to_users[i])
        i_nbr_users.extend(item_to_users[i])
        i_eids.extend(item_to_eids[i])
    i_nbr_users = np.asarray(i_nbr_users, dtype=np.int64)
    i_eids = np.asarray(i_eids, dtype=np.int64)

    ts_idx = EDGE_ATTR_KEYS.index("timestamp")
    ts_all = ea_u2i_all[:, ts_idx].numpy().astype(np.float64)
    if ts_all.max() > ts_all.min():
        ts_norm = (ts_all - ts_all.min()) / (ts_all.max() - ts_all.min())
    else:
        ts_norm = np.zeros_like(ts_all)
    ea_u2i_all[:, ts_idx] = torch.tensor(ts_norm, dtype=torch.float32)

    labeled_users = (user_y_all >= 0).nonzero(as_tuple=False).view(-1).numpy()
    if labeled_users.size == 0:
        raise RuntimeError("No labeled users found (y>=0). Check labeling output.")

    rng.shuffle(labeled_users)
    split = max(1, int(TRAIN_FRAC * labeled_users.size))
    split = min(split, labeled_users.size - 1) if labeled_users.size > 1 else 1
    train_users = labeled_users[:split]
    test_users = labeled_users[split:] if labeled_users.size > 1 else labeled_users.copy()

    train_labeled_mask = np.zeros(num_users, dtype=bool)
    train_labeled_mask[train_users] = True

    print(f"[CRED] labeled users={labeled_users.size:,} | train={train_users.size:,} | test={test_users.size:,}")

    def slas_sample_users_for_item(item_idx: int, k: int):
        start, end = i_ptr[item_idx], i_ptr[item_idx + 1]
        users = i_nbr_users[start:end]
        if len(users) == 0:
            return np.array([], dtype=np.int64)

        scores = np.ones(len(users), dtype=np.float64)
        if len(users) > 1:
            lbl_users = train_labeled_mask[users]
            if lbl_users.any():
                scores[lbl_users] *= 1.5
            scores = scores / scores.sum()
            take = min(k, len(users))
            picked = rng.choice(users, size=take, replace=False, p=scores)
        else:
            picked = users
        return np.asarray(picked, dtype=np.int64)

    def build_slas_subgraph(seed_users: np.ndarray, temporal_view: str = None):
        bs = len(seed_users)
        item_counter = Counter()
        for u in seed_users.tolist():
            ustart, uend = u_ptr[u], u_ptr[u + 1]
            items = u_nbr_items[ustart:uend]
            eids = u_eids[ustart:uend]
            if temporal_view is not None and len(eids) > 0:
                ts = ea_u2i_all[eids, ts_idx].numpy()
                if temporal_view == "early":
                    mask = ts < TEMP_SPLIT
                else:
                    mask = ts >= TEMP_SPLIT
                items = items[mask]
            item_counter.update(items.tolist())

        if len(item_counter) == 0:
            sampled_items = np.array([], dtype=np.int64)
        else:
            items_all = np.array(list(item_counter.keys()), dtype=np.int64)
            freqs = np.array([item_counter[i] for i in items_all], dtype=np.float64)
            probs = freqs / freqs.sum()
            take_items = max(1, int(math.ceil(len(items_all) * ITEM_SAMPLE_RATIO)))
            take_items = min(take_items, len(items_all))
            sampled_items = rng.choice(items_all, size=take_items, replace=False, p=probs)
            sampled_items = np.asarray(sampled_items, dtype=np.int64)

        extra_users = []
        for it in sampled_items.tolist():
            extra_users.extend(slas_sample_users_for_item(it, SLAS_K).tolist())
        extra_users = np.unique(np.asarray(extra_users, dtype=np.int64)) if len(extra_users) else np.array([], dtype=np.int64)

        seed_set = set(seed_users.tolist())
        extra_only = np.array([u for u in extra_users.tolist() if u not in seed_set], dtype=np.int64)
        users_global = np.concatenate([seed_users, extra_only], axis=0)

        user_gid2lid = {int(g): idx for idx, g in enumerate(users_global.tolist())}
        item_gid2lid = {int(g): idx for idx, g in enumerate(sampled_items.tolist())}

        src_l, dst_l, eid_l = [], [], []
        sampled_item_set = set(sampled_items.tolist())
        for ug in users_global:
            ug = int(ug)
            ustart, uend = u_ptr[ug], u_ptr[ug + 1]
            if uend <= ustart:
                continue
            items = u_nbr_items[ustart:uend]
            eids = u_eids[ustart:uend]
            if temporal_view is not None:
                ts = ea_u2i_all[eids, ts_idx].numpy()
                if temporal_view == "early":
                    mask = ts < TEMP_SPLIT
                else:
                    mask = ts >= TEMP_SPLIT
                items = items[mask]
                eids = eids[mask]
            for it, eid in zip(items.tolist(), eids.tolist()):
                if it in sampled_item_set:
                    src_l.append(user_gid2lid[ug])
                    dst_l.append(item_gid2lid[it])
                    eid_l.append(eid)

        if len(eid_l) == 0:
            e_u2i = torch.zeros((2, 0), dtype=torch.long)
            ea_u2i = torch.zeros((0, ea_u2i_all.size(1)), dtype=torch.float32)
        else:
            e_u2i = torch.tensor([src_l, dst_l], dtype=torch.long)
            ea_u2i = ea_u2i_all[torch.tensor(eid_l, dtype=torch.long)].clone()

        e_i2u = torch.stack([e_u2i[1], e_u2i[0]], dim=0)
        ea_i2u = ea_u2i
        x_u = user_x_all[torch.from_numpy(users_global)].clone()
        y_u = user_y_all[torch.from_numpy(users_global)].clone()
        x_i = item_x_all[torch.from_numpy(sampled_items)].clone()

        return {
            "bs": bs,
            "users_global": users_global,
            "items_global": sampled_items,
            "x_u": x_u,
            "y_u": y_u,
            "x_i": x_i,
            "e_u2i": e_u2i,
            "ea_u2i": ea_u2i,
            "e_i2u": e_i2u,
            "ea_i2u": ea_i2u,
        }

    model = CredModel(user_x_all.size(1), item_x_all.size(1), HIDDEN_DIM, EDGE_ATTR_KEYS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    def smoothness_loss(h_u2: torch.Tensor, h_i1: torch.Tensor, e_u2i: torch.Tensor, w_u2i_norm: torch.Tensor):
        if e_u2i.size(1) == 0:
            return torch.tensor(0.0, device=h_u2.device)
        src = e_u2i[0]
        dst = e_u2i[1]
        w = w_u2i_norm
        mask = w > SMOOTH_MIN_W
        if not mask.any():
            return torch.tensor(0.0, device=h_u2.device)
        diff = h_u2[src[mask]] - h_i1[dst[mask]]
        return (w[mask] * (diff.pow(2).sum(dim=-1))).mean()

    def batches(arr, bs):
        for j in range(0, len(arr), bs):
            yield arr[j:j + bs]

    for ep in range(1, EPOCHS + 1):
        rng.shuffle(train_users)
        model.train()
        total_loss = 0.0
        nsteps = 0

        for seed in batches(train_users, BATCH_SIZE):
            seed = np.asarray(seed, dtype=np.int64)
            g1 = build_slas_subgraph(seed, temporal_view="early")
            g2 = build_slas_subgraph(seed, temporal_view="late")

            for g in (g1, g2):
                g["x_u"] = g["x_u"].to(device)
                g["y_u"] = g["y_u"].to(device)
                g["x_i"] = g["x_i"].to(device)
                g["e_u2i"] = g["e_u2i"].to(device)
                g["ea_u2i"] = g["ea_u2i"].to(device)
                g["e_i2u"] = g["e_i2u"].to(device)
                g["ea_i2u"] = g["ea_i2u"].to(device)

            opt.zero_grad()
            pred1, h_u2_1, h_i1_1, w1t_1 = model.forward_subgraph(g1["x_u"], g1["x_i"], g1["e_u2i"], g1["ea_u2i"], g1["e_i2u"], g1["ea_i2u"])
            pred2, h_u2_2, h_i1_2, w1t_2 = model.forward_subgraph(g2["x_u"], g2["x_i"], g2["e_u2i"], g2["ea_u2i"], g2["e_i2u"], g2["ea_i2u"])

            bs = g1["bs"]
            y = g1["y_u"][:bs]
            keep = y >= 0
            loss_sup = F.binary_cross_entropy(pred1[:bs][keep], y[keep].float()) if keep.any() else torch.tensor(0.0, device=device)
            loss_smooth = smoothness_loss(h_u2_1, h_i1_1, g1["e_u2i"], w1t_1)
            loss_cont = info_nce(h_u2_1[:bs], h_u2_2[:bs], tau=TAU_TEMP)
            loss = loss_sup + LAMBDA_SMOOTH * loss_smooth + LAMBDA_CONT * loss_cont
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu())
            nsteps += 1

        print(f"[CRED] Epoch {ep:02d} | loss={total_loss/max(nsteps,1):.4f}")

    model.eval()
    cred_all = torch.empty((num_users,), dtype=torch.float32)
    chunk = 4096
    with torch.no_grad():
        all_users = np.arange(num_users, dtype=np.int64)
        for s in range(0, num_users, chunk):
            seed = all_users[s:s + chunk]
            g = build_slas_subgraph(seed, temporal_view=None)
            g["x_u"] = g["x_u"].to(device)
            g["x_i"] = g["x_i"].to(device)
            g["e_u2i"] = g["e_u2i"].to(device)
            g["ea_u2i"] = g["ea_u2i"].to(device)
            g["e_i2u"] = g["e_i2u"].to(device)
            g["ea_i2u"] = g["ea_i2u"].to(device)
            pred, _, _, _ = model.forward_subgraph(g["x_u"], g["x_i"], g["e_u2i"], g["ea_u2i"], g["e_i2u"], g["ea_i2u"])
            cred_all[torch.from_numpy(seed)] = pred[:len(seed)].detach().cpu()

    cred_np = cred_all.numpy().astype(np.float32)
    cmin, cmax = float(cred_np.min()), float(cred_np.max())
    if cmax > cmin:
        cred_norm = (cred_np - cmin) / (cmax - cmin)
    else:
        cred_norm = np.zeros_like(cred_np, dtype=np.float32)

    print(f"[CRED] Score range before minmax: min={cmin:.6f} max={cmax:.6f}")
    print(f"[CRED] Score range after  minmax: min={cred_norm.min():.6f} max={cred_norm.max():.6f}")

    out_npy = OUT_DIR / "credibility_scores_minmax_new_label.npy"
    out_csv = OUT_DIR / "credibility_scores_minmax_with_user_id_new_label.csv"
    out_pt = OUT_DIR / "cred_model.pt"

    np.save(out_npy, cred_norm)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "user_idx", "credibility"])
        for idx, score in enumerate(cred_norm):
            uid = idx2user[idx] if idx < len(idx2user) else None
            w.writerow([uid, idx, f"{float(score):.6f}"])
    torch.save(model.state_dict(), out_pt)

    print(f"[CRED] Saved: {out_npy}")
    print(f"[CRED] Saved: {out_csv}")
    print(f"[CRED] Saved: {out_pt}")

    # Save held-out labeled test predictions for evaluation
    eval_dir = OUT_DIR / "credibility_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    y_true_test = user_y_all[torch.from_numpy(test_users)].cpu().numpy().astype(int)
    y_score_test = cred_norm[test_users].astype(float)
    y_pred_test = (y_score_test >= 0.5).astype(int)
    user_id_test = np.asarray([idx2user[u] if u < len(idx2user) else None for u in test_users], dtype=object)
    user_idx_test = test_users.astype(int)

    pred_df = pd.DataFrame({
        "user_id": user_id_test,
        "user_idx": user_idx_test,
        "y_true": y_true_test,
        "y_score": y_score_test,
        "y_pred": y_pred_test,
        "split": "test",
    })
    pred_csv = eval_dir / "credibility_predictions_test.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"[SAVE] Test-set credibility prediction CSV saved to: {pred_csv}")
    print(pred_df.head())


def main():
    print("[START] Pipeline running...")
    ensure_outdir()

    step1_build_user_labels_option_b(RAW_JSONL, LABELS_CSV)
    step2_merge_labels(RAW_JSONL, LABELS_CSV, LABELED_JSONL)
    step3_compute_user_features(LABELED_JSONL, FEATURES_CSV)
    step4_merge_features(FEATURES_CSV, LABELED_JSONL, LABELED_FEATURED_JSONL)

    user2idx, item2idx, user_x, user_y, item_mean, item_x, stats = pass1_build_maps_and_stats(LABELED_FEATURED_JSONL)
    src_path, dst_path, attr_path, E_written = pass2_write_edges(LABELED_FEATURED_JSONL, user2idx, item2idx, item_mean, stats)
    save_mappings(user2idx, item2idx)
    graph_pt = export_pyg(user_x, user_y, item_x, src_path, dst_path, attr_path, E_written)

    idx2user = [None] * len(user2idx)
    for uid, idx in user2idx.items():
        idx2user[idx] = uid

    train_and_export_credibility(graph_pt, idx2user)
    print("[DONE] Pipeline finished successfully.")


if __name__ == "__main__":
    main()
