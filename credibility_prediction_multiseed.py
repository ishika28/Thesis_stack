
import os
import csv
import math
import pickle
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# HARD-CODED PATHS
# =========================================================
BASE_DIR = Path("/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System")
GRAPH_DIR = BASE_DIR / "graph_pyg_parent_asin_feature"

GRAPH_PT = GRAPH_DIR / "graph_parent_asin_feature.pt"
USER2IDX_PKL = GRAPH_DIR / "user2idx.pkl"

OUT_DIR = GRAPH_DIR / "credibility_eval" / "multiseed_predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================
SEEDS = [42, 52, 62, 72, 82]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


# =========================================================
# MODEL
# =========================================================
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
        self.w_head = nn.Sequential(
            nn.Linear(d_u + d_e, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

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
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward_subgraph(self, x_u, x_i, e_u2i, ea_u2i, e_i2u, ea_i2u):
        h_u0 = self.user_in(x_u)
        h_i0 = self.item_in(x_i)
        h_i1, w1 = self.block1.forward_u2i(h_u0, h_i0, e_u2i, ea_u2i)
        h_u2 = self.block2.forward_i2u(h_i1, h_u0, e_i2u, ea_i2u)
        logit = self.head(h_u2).squeeze(-1)
        pred = torch.sigmoid(logit)
        return pred, h_u2, h_i1, w1


# =========================================================
# LOSSES / HELPERS
# =========================================================
def info_nce(z1, z2, tau=0.2):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, labels)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_idx2user():
    if not USER2IDX_PKL.exists():
        raise FileNotFoundError(f"user2idx.pkl not found: {USER2IDX_PKL}")
    with open(USER2IDX_PKL, "rb") as f:
        user2idx = pickle.load(f)
    idx2user = [None] * len(user2idx)
    for uid, idx in user2idx.items():
        idx2user[idx] = uid
    return idx2user


def build_global_structures(bundle):
    user_x_all = bundle["user_x"]
    user_y_all = bundle["user_y"]
    item_x_all = bundle["item_x"]
    edge_u2i_all = bundle["edge_index_u2i"]
    ea_u2i_all = bundle["edge_attr_u2i"].clone()

    num_users = int(bundle["num_users"])
    num_items = int(bundle["num_items"])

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

    return {
        "user_x_all": user_x_all,
        "user_y_all": user_y_all,
        "item_x_all": item_x_all,
        "edge_u2i_all": edge_u2i_all,
        "ea_u2i_all": ea_u2i_all,
        "num_users": num_users,
        "num_items": num_items,
        "u_ptr": u_ptr,
        "u_nbr_items": u_nbr_items,
        "u_eids": u_eids,
        "i_ptr": i_ptr,
        "i_nbr_users": i_nbr_users,
        "i_eids": i_eids,
        "ts_idx": ts_idx,
    }


def run_one_seed(seed, structs, idx2user):
    print(f"\n================ SEED {seed} ================")
    set_seed(seed)
    rng = np.random.default_rng(seed)

    user_x_all = structs["user_x_all"]
    user_y_all = structs["user_y_all"]
    item_x_all = structs["item_x_all"]
    ea_u2i_all = structs["ea_u2i_all"]
    num_users = structs["num_users"]
    num_items = structs["num_items"]
    u_ptr = structs["u_ptr"]
    u_nbr_items = structs["u_nbr_items"]
    u_eids = structs["u_eids"]
    i_ptr = structs["i_ptr"]
    i_nbr_users = structs["i_nbr_users"]
    ts_idx = structs["ts_idx"]

    labeled_users = (user_y_all >= 0).nonzero(as_tuple=False).view(-1).numpy()
    if labeled_users.size == 0:
        raise RuntimeError("No labeled users found (y >= 0).")

    rng.shuffle(labeled_users)
    split = max(1, int(TRAIN_FRAC * labeled_users.size))
    split = min(split, labeled_users.size - 1) if labeled_users.size > 1 else 1

    train_users = labeled_users[:split]
    test_users = labeled_users[split:] if labeled_users.size > 1 else labeled_users.copy()

    train_labeled_mask = np.zeros(num_users, dtype=bool)
    train_labeled_mask[train_users] = True

    print(f"[SEED {seed}] labeled={labeled_users.size:,} train={train_users.size:,} test={test_users.size:,}")

    def slas_sample_users_for_item(item_idx: int, k: int):
        start, end = i_ptr[item_idx], i_ptr[item_idx + 1]
        users = structs["i_nbr_users"][start:end]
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
            "x_u": x_u,
            "y_u": y_u,
            "x_i": x_i,
            "e_u2i": e_u2i,
            "ea_u2i": ea_u2i,
            "e_i2u": e_i2u,
            "ea_i2u": ea_i2u,
        }

    model = CredModel(
        d_user=user_x_all.size(1),
        d_item=item_x_all.size(1),
        hidden=HIDDEN_DIM,
        edge_attr_keys=EDGE_ATTR_KEYS,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    def smoothness_loss(h_u2, h_i1, e_u2i, w_u2i_norm):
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

        for seed_batch in batches(train_users, BATCH_SIZE):
            seed_batch = np.asarray(seed_batch, dtype=np.int64)
            g1 = build_slas_subgraph(seed_batch, temporal_view="early")
            g2 = build_slas_subgraph(seed_batch, temporal_view="late")

            for g in (g1, g2):
                g["x_u"] = g["x_u"].to(DEVICE)
                g["y_u"] = g["y_u"].to(DEVICE)
                g["x_i"] = g["x_i"].to(DEVICE)
                g["e_u2i"] = g["e_u2i"].to(DEVICE)
                g["ea_u2i"] = g["ea_u2i"].to(DEVICE)
                g["e_i2u"] = g["e_i2u"].to(DEVICE)
                g["ea_i2u"] = g["ea_i2u"].to(DEVICE)

            optimizer.zero_grad()

            pred1, h_u2_1, h_i1_1, w1t_1 = model.forward_subgraph(
                g1["x_u"], g1["x_i"], g1["e_u2i"], g1["ea_u2i"], g1["e_i2u"], g1["ea_i2u"]
            )
            pred2, h_u2_2, h_i1_2, w1t_2 = model.forward_subgraph(
                g2["x_u"], g2["x_i"], g2["e_u2i"], g2["ea_u2i"], g2["e_i2u"], g2["ea_i2u"]
            )

            bs = g1["bs"]
            y = g1["y_u"][:bs]
            keep = y >= 0

            loss_sup = F.binary_cross_entropy(pred1[:bs][keep], y[keep].float()) if keep.any() else torch.tensor(0.0, device=DEVICE)
            loss_smooth = smoothness_loss(h_u2_1, h_i1_1, g1["e_u2i"], w1t_1)
            loss_cont = info_nce(h_u2_1[:bs], h_u2_2[:bs], tau=TAU_TEMP)
            loss = loss_sup + LAMBDA_SMOOTH * loss_smooth + LAMBDA_CONT * loss_cont

            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            nsteps += 1

        print(f"[SEED {seed}] Epoch {ep:02d} | loss={total_loss / max(nsteps, 1):.4f}")

    model.eval()
    cred_all = torch.empty((num_users,), dtype=torch.float32)

    chunk = 4096
    with torch.no_grad():
        all_users = np.arange(num_users, dtype=np.int64)
        for s in range(0, num_users, chunk):
            seed_batch = all_users[s:s + chunk]
            g = build_slas_subgraph(seed_batch, temporal_view=None)

            g["x_u"] = g["x_u"].to(DEVICE)
            g["x_i"] = g["x_i"].to(DEVICE)
            g["e_u2i"] = g["e_u2i"].to(DEVICE)
            g["ea_u2i"] = g["ea_u2i"].to(DEVICE)
            g["e_i2u"] = g["e_i2u"].to(DEVICE)
            g["ea_i2u"] = g["ea_i2u"].to(DEVICE)

            pred, _, _, _ = model.forward_subgraph(
                g["x_u"], g["x_i"], g["e_u2i"], g["ea_u2i"], g["e_i2u"], g["ea_i2u"]
            )
            cred_all[torch.from_numpy(seed_batch)] = pred[:len(seed_batch)].detach().cpu()

    cred_np = cred_all.numpy().astype(np.float32)
    cmin, cmax = float(cred_np.min()), float(cred_np.max())
    if cmax > cmin:
        cred_norm = (cred_np - cmin) / (cmax - cmin)
    else:
        cred_norm = np.zeros_like(cred_np, dtype=np.float32)

    pred_df = pd.DataFrame({
        "user_id": [idx2user[u] if u < len(idx2user) else None for u in test_users],
        "user_idx": test_users.astype(int),
        "y_true": user_y_all[torch.from_numpy(test_users)].cpu().numpy().astype(int),
        "y_score": cred_norm[test_users].astype(float),
    })
    pred_df["y_pred"] = (pred_df["y_score"] >= 0.5).astype(int)
    pred_df["seed"] = seed
    pred_df["split"] = "test"

    out_csv = OUT_DIR / f"credibility_predictions_test_seed_{seed}.csv"
    pred_df.to_csv(out_csv, index=False)
    print(f"[SEED {seed}] Saved: {out_csv}")
    print(pred_df.head())

    return {
        "seed": seed,
        "n_test": len(pred_df),
        "score_min": float(pred_df["y_score"].min()),
        "score_max": float(pred_df["y_score"].max()),
        "out_csv": str(out_csv),
    }


def main():
    if not GRAPH_PT.exists():
        raise FileNotFoundError(f"Graph bundle not found: {GRAPH_PT}")

    print(f"Using device: {DEVICE}")
    print(f"Loading graph from: {GRAPH_PT}")

    bundle = torch.load(GRAPH_PT, map_location="cpu")
    idx2user = load_idx2user()
    structs = build_global_structures(bundle)

    summary_rows = []
    for seed in SEEDS:
        row = run_one_seed(seed, structs, idx2user)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = OUT_DIR / "multiseed_prediction_files_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n========== DONE ==========")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary: {summary_csv}")


if __name__ == "__main__":
    main()
