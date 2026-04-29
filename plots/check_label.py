#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

# =========================
# PATHS (EDIT THESE)
# =========================
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_JSONL  = str((SCRIPT_DIR / "dataset" / "Clothing_Shoes_and_Jewelry.jsonl").resolve())
LABELS_CSV = str((SCRIPT_DIR / "dataset" / "user_labels.csv").resolve())
PLOT_PATH  = str((SCRIPT_DIR / "dataset" / "label_distribution.png").resolve())

# =========================
# CONFIG
# =========================
HELPFUL_VOTE_THRESHOLD = 3

# Option B: percentile labeling among "active" users (total_reviews >= MIN_REVIEWS)
MIN_REVIEWS = 5

# Label bottom/top P% among active users
PERCENTILE_P = 0.10   # 0.10 = 10% bottom = fake, 10% top = genuine

PRINT_EVERY = 1_000_000

# =========================
# SAFE JSON PARSER
# =========================
_BAD_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

def safe_json_loads(line: str):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        cleaned = _BAD_CTRL_RE.sub("", line)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None

def iter_jsonl_safe(path: str):
    bad = 0
    total = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            obj = safe_json_loads(line)
            if obj is None:
                bad += 1
                continue
            total += 1
            if i % PRINT_EVERY == 0:
                print(f"[JSON] lines={i:,} ok={total:,} bad={bad:,}")
            yield obj
    print(f"[JSON] Finished reading | ok={total:,} bad={bad:,}")

# =========================
# PLOT
# =========================
def plot_label_distribution(label_counts, save_path=None):
    labels = list(label_counts.keys())
    values = [label_counts[k] for k in labels]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values)
    plt.title("Distribution of User Labels")
    plt.xlabel("User Label")
    plt.ylabel("Number of Users")

    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h, f"{int(h):,}",
                 ha="center", va="bottom")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"[PLOT] Saved → {save_path}")
    plt.show()

# =========================
# STEP 1: BUILD USER LABELS (Option B)
# =========================
def step1_build_user_labels_option_b():
    print("\n[STEP 1] Building user labels (Option B: percentile-based on Ru)...")
    print(f"  HELPFUL_VOTE_THRESHOLD={HELPFUL_VOTE_THRESHOLD}")
    print(f"  MIN_REVIEWS={MIN_REVIEWS}")
    print(f"  PERCENTILE_P={PERCENTILE_P} (bottom={PERCENTILE_P*100:.0f}%, top={PERCENTILE_P*100:.0f}%)")

    total_reviews = defaultdict(int)
    helpful_reviews = defaultdict(int)

    # Pass 1: count totals + helpfuls
    for r in iter_jsonl_safe(RAW_JSONL):
        user = r.get("user_id")
        if not user:
            continue

        total_reviews[user] += 1

        hv = r.get("helpful_vote", 0)
        try:
            hv = int(hv)
        except Exception:
            hv = 0

        # same rule as yours: hv > threshold counts as helpful review
        if hv > HELPFUL_VOTE_THRESHOLD:
            helpful_reviews[user] += 1

    # Build Ru list for "active" users only
    active_ru = []
    for user, total in total_reviews.items():
        if total >= MIN_REVIEWS:
            helpful = helpful_reviews[user]
            ru = helpful / total if total > 0 else 0.0
            active_ru.append(ru)

    if len(active_ru) == 0:
        raise RuntimeError("No active users found. Try lowering MIN_REVIEWS.")

    active_ru = np.array(active_ru, dtype=np.float64)

    # Percentile thresholds
    low_q = np.quantile(active_ru, PERCENTILE_P)
    high_q = np.quantile(active_ru, 1.0 - PERCENTILE_P)

    print(f"[STEP 1] Active users (total_reviews >= {MIN_REVIEWS}): {len(active_ru):,}")
    print(f"[STEP 1] Ru percentile thresholds: low_q={low_q:.6f} | high_q={high_q:.6f}")

    # Save CSV + label counts
    label_counts = {"fake": 0, "genuine": 0, "unlabeled": 0}
    forced_unlabeled_due_to_min_reviews = 0

    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "total_reviews", "helpful_reviews", "Ru", "label"])

        for user, total in total_reviews.items():
            helpful = helpful_reviews[user]
            Ru = helpful / total if total > 0 else 0.0

            if total < MIN_REVIEWS:
                label = "unlabeled"
                forced_unlabeled_due_to_min_reviews += 1
            else:
                # Option B labeling based on Ru percentiles
                # Note: ties are possible; this is okay.
                if Ru <= low_q:
                    label = "fake"
                elif Ru >= high_q:
                    label = "genuine"
                else:
                    label = "unlabeled"

            label_counts[label] += 1
            writer.writerow([user, total, helpful, f"{Ru:.6f}", label])

    print(f"[STEP 1] Labels saved → {LABELS_CSV}")
    print("[STEP 1] Label Distribution:")
    for k, v in label_counts.items():
        print(f"   {k}: {v:,}")
    print(f"[STEP 1] Forced to 'unlabeled' due to total_reviews < MIN_REVIEWS: {forced_unlabeled_due_to_min_reviews:,}")

    return label_counts

# =========================
# RUN
# =========================
if __name__ == "__main__":
    counts = step1_build_user_labels_option_b()
    plot_label_distribution(counts, save_path=PLOT_PATH)