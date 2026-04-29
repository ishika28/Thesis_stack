# lightgcn_multiseed_cred_aware_per_seed_outputs.py
# Multi-seed credibility-aware LightGCN runner.
# Trains and evaluates the full model separately for each seed,
# saves a combined CSV, and also saves each seed's output separately.

import csv
import json
import math
import pickle
import hashlib
from pathlib import Path
from dataclasses import dataclass
from contextlib import redirect_stdout

import numpy as np
import torch
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class CFG:
    jsonl_path: str = str((SCRIPT_DIR / "dataset" / "Clothing_Shoes_and_Jewelry.jsonl").resolve())
    out_dir: str = str((SCRIPT_DIR / "dataset" / "lightgcn_pipeline_cu_message_feature_parent").resolve())

    user_key: str = "user_id"
    item_key: str = "parent_asin"
    rating_key: str = "rating"

    pos_rating_threshold: float = 4.0
    train_p: float = 0.80
    val_p: float = 0.10
    test_p: float = 0.10

    seed: int = 42
    seeds: tuple = (42, 52, 62, 72, 82)

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    emb_dim: int = 64
    num_layers: int = 2
    lr: float = 1e-3
    reg: float = 1e-4
    epochs: int = 400
    batch_size: int = 4096

    Ks: tuple = (10, 20)
    eval_every: int = 1
    eval_mode: str = "sampled"
    sampled_negatives: int = 99

    print_every: int = 1_000_000
    decode_errors: str = "replace"

    cred_csv_path: str = str((SCRIPT_DIR / "graph_pyg_parent_asin_feature" / "credibility_scores_minmax_with_user_id_new_label.csv").resolve())
    cred_alpha: float = 0.25

    model_name: str = "cred_aware"


cfg = CFG()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def is_positive_interaction(rec: dict) -> bool:
    uid = rec.get(cfg.user_key)
    iid = rec.get(cfg.item_key)
    if uid is None or iid is None:
        return False
    rating = to_float(rec.get(cfg.rating_key))
    if rating is None:
        return False
    return rating >= cfg.pos_rating_threshold


def split_bucket(uid: str, iid: str) -> str:
    s = f"{uid}|{iid}".encode("utf-8")
    h = hashlib.md5(s).hexdigest()
    x = int(h[:8], 16) / 0xFFFFFFFF
    if x < cfg.train_p:
        return "train"
    elif x < cfg.train_p + cfg.val_p:
        return "val"
    else:
        return "test"


def save_pickle(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def ensure_paths():
    jsonl = Path(cfg.jsonl_path)
    if not jsonl.exists():
        raise FileNotFoundError(
            f"JSONL not found:\n  {jsonl}\n\n"
            f"Current working dir: {Path.cwd()}\n"
            f"Put the file under: {SCRIPT_DIR / 'dataset'}\n"
            f"Or set cfg.jsonl_path to your absolute JSONL path.\n"
        )


def iter_jsonl_records(path: Path):
    bad_json = 0
    total = 0
    with open(path, "rb") as f:
        for raw in f:
            total += 1
            line = raw.decode("utf-8", errors=cfg.decode_errors).strip()
            if not line:
                continue
            try:
                yield total, json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                if bad_json <= 5:
                    print(f"[WARN] Skipping invalid JSON at line {total}")
                continue
    if bad_json > 0:
        print(f"[WARN] Total invalid JSON lines skipped: {bad_json:,}")


def load_credibility_vector(cred_csv_path: str, user2idx: dict) -> np.ndarray:
    num_users = len(user2idx)
    cred = np.ones((num_users,), dtype=np.float32)

    p = Path(cred_csv_path)
    if not p.exists():
        print(f"[CRED] Cred CSV not found: {p} -> using all ones.")
        return cred

    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        cols = set(headers)

        used, skipped = 0, 0

        if "user_id" in cols and "credibility" in cols:
            for row in reader:
                uid = row.get("user_id")
                if not uid:
                    continue
                uidx = user2idx.get(uid)
                if uidx is None:
                    skipped += 1
                    continue
                try:
                    cred[uidx] = float(row["credibility"])
                    used += 1
                except Exception:
                    continue
            print(f"[CRED] Loaded by user_id. used={used:,} skipped_not_in_lightgcn={skipped:,}")

        elif "user_idx" in cols and "credibility" in cols:
            for row in reader:
                try:
                    u = int(row["user_idx"])
                    if 0 <= u < num_users:
                        cred[u] = float(row["credibility"])
                        used += 1
                except Exception:
                    continue
            print(f"[CRED] Loaded by user_idx. used={used:,}")
        else:
            raise ValueError(
                f"[CRED] Unsupported cred CSV header: {headers}. "
                f"Expected (user_id,credibility) OR (user_idx,credibility)."
            )

    cred = np.clip(cred, 0.0, 1.0).astype(np.float32)
    p10, p50, p90, p99 = np.percentile(cred, [10, 50, 90, 99])
    print(f"[CRED] stats: min={cred.min():.4f} p10={p10:.4f} p50={p50:.4f} p90={p90:.4f} p99={p99:.4f} max={cred.max():.4f}")
    return cred


def build_graph_from_jsonl():
    ensure_paths()

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model").mkdir(parents=True, exist_ok=True)
    (out / "npy").mkdir(parents=True, exist_ok=True)
    (out / "multiseed").mkdir(parents=True, exist_ok=True)

    user2idx = {}
    item2idx = {}
    counts = {"train": 0, "val": 0, "test": 0}
    pos_edges = 0
    jsonl_path = Path(cfg.jsonl_path)

    for i, rec in iter_jsonl_records(jsonl_path):
        if not is_positive_interaction(rec):
            continue

        uid = rec[cfg.user_key]
        iid = rec[cfg.item_key]

        if uid not in user2idx:
            user2idx[uid] = len(user2idx)
        if iid not in item2idx:
            item2idx[iid] = len(item2idx)

        b = split_bucket(uid, iid)
        counts[b] += 1
        pos_edges += 1

        if i % cfg.print_every == 0:
            print(
                f"PASS1 {i:,} lines | users={len(user2idx):,} items={len(item2idx):,} "
                f"pos_edges={pos_edges:,} train={counts['train']:,} val={counts['val']:,} test={counts['test']:,}"
            )

    print("\nPASS1 done.")
    print("Users:", len(user2idx), "Items:", len(item2idx), "Positive edges:", pos_edges)
    print("Split counts:", counts)

    save_pickle(user2idx, out / "model" / "user2idx.pkl")
    save_pickle(item2idx, out / "model" / "item2idx.pkl")

    train = np.empty((2, counts["train"]), dtype=np.int32)
    val = np.empty((2, counts["val"]), dtype=np.int32)
    test = np.empty((2, counts["test"]), dtype=np.int32)
    ptr = {"train": 0, "val": 0, "test": 0}

    for _, rec in iter_jsonl_records(jsonl_path):
        if not is_positive_interaction(rec):
            continue

        uid = rec[cfg.user_key]
        iid = rec[cfg.item_key]
        u = user2idx[uid]
        it = item2idx[iid]

        b = split_bucket(uid, iid)
        p = ptr[b]
        if b == "train":
            train[0, p] = u
            train[1, p] = it
        elif b == "val":
            val[0, p] = u
            val[1, p] = it
        else:
            test[0, p] = u
            test[1, p] = it

        ptr[b] += 1

    np.save(out / "npy" / "train_edges.npy", train)
    np.save(out / "npy" / "val_edges.npy", val)
    np.save(out / "npy" / "test_edges.npy", test)

    print("\n✅ Saved graph files to:", out)


def edges_to_user_csr(edges_2xE: np.ndarray, num_users: int):
    u = edges_2xE[0].astype(np.int64)
    it = edges_2xE[1].astype(np.int64)

    order = np.argsort(u, kind="mergesort")
    u = u[order]
    it = it[order]

    counts = np.bincount(u, minlength=num_users)
    indptr = np.zeros(num_users + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)

    indices = it.copy()
    for user in range(num_users):
        start, end = indptr[user], indptr[user + 1]
        if end - start > 1:
            indices[start:end] = np.sort(indices[start:end])

    return indptr, indices


def user_has_item(indptr, indices, user: int, item: int) -> bool:
    start, end = indptr[user], indptr[user + 1]
    if start == end:
        return False
    arr = indices[start:end]
    j = np.searchsorted(arr, item)
    return j < (end - start) and arr[j] == item


def sample_pos_item(indptr, indices, user: int, rng: np.random.Generator):
    start, end = indptr[user], indptr[user + 1]
    if start == end:
        return None
    return int(indices[rng.integers(start, end)])


def sample_neg_item(indptr, indices, user: int, num_items: int, rng: np.random.Generator):
    while True:
        j = int(rng.integers(0, num_items))
        if not user_has_item(indptr, indices, user, j):
            return j


def build_message_passing_mats(train_edges_2xE: np.ndarray, num_users: int, num_items: int, cred_u: torch.Tensor, device: str, alpha: float = 0.25):
    u = train_edges_2xE[0].astype(np.int64)
    i = train_edges_2xE[1].astype(np.int64)

    deg_u = np.bincount(u, minlength=num_users).astype(np.float32)
    deg_i = np.bincount(i, minlength=num_items).astype(np.float32)

    inv_sqrt_u = 1.0 / np.sqrt(np.maximum(deg_u, 1.0))
    inv_sqrt_i = 1.0 / np.sqrt(np.maximum(deg_i, 1.0))
    w_base = inv_sqrt_u[u] * inv_sqrt_i[i]

    idx_ui = torch.tensor(np.vstack([u, i]), dtype=torch.long, device=device)
    val_ui = torch.tensor(w_base, dtype=torch.float32, device=device)
    M_ui = torch.sparse_coo_tensor(idx_ui, val_ui, size=(num_users, num_items)).coalesce()

    c_u_np = cred_u.detach().view(-1).cpu().numpy().astype(np.float32)
    alpha = float(alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"cred_alpha must be in [0,1], got {alpha}")

    w_cred = ((1.0 - alpha) + alpha * c_u_np[u]) * w_base
    idx_iu = torch.tensor(np.vstack([i, u]), dtype=torch.long, device=device)
    val_iu = torch.tensor(w_cred, dtype=torch.float32, device=device)
    M_iu = torch.sparse_coo_tensor(idx_iu, val_iu, size=(num_items, num_users)).coalesce()

    return M_ui, M_iu


class LightGCN(torch.nn.Module):
    def __init__(self, num_users, num_items, emb_dim, num_layers, M_ui: torch.Tensor, M_iu: torch.Tensor):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers
        self.M_ui = M_ui
        self.M_iu = M_iu

        self.user_emb = torch.nn.Embedding(num_users, emb_dim)
        self.item_emb = torch.nn.Embedding(num_items, emb_dim)
        torch.nn.init.xavier_uniform_(self.user_emb.weight)
        torch.nn.init.xavier_uniform_(self.item_emb.weight)

    def propagate(self):
        u0 = self.user_emb.weight
        i0 = self.item_emb.weight

        u_list = [u0]
        i_list = [i0]

        u = u0
        i = i0

        for _ in range(self.num_layers):
            i = torch.sparse.mm(self.M_iu, u)
            u = torch.sparse.mm(self.M_ui, i)
            u_list.append(u)
            i_list.append(i)

        u_final = torch.stack(u_list, dim=0).mean(dim=0)
        i_final = torch.stack(i_list, dim=0).mean(dim=0)
        return u_final, i_final

    def get_user_item_emb(self):
        return self.propagate()

    def bpr_loss(self, users, pos_items, neg_items, user_emb, item_emb, reg_weight: float):
        u = user_emb[users]
        p = item_emb[pos_items]
        n = item_emb[neg_items]
        pos_scores = (u * p).sum(dim=1)
        neg_scores = (u * n).sum(dim=1)
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-12).mean()

        reg = (
            self.user_emb.weight[users].norm(2, dim=1).pow(2)
            + self.item_emb.weight[pos_items].norm(2, dim=1).pow(2)
            + self.item_emb.weight[neg_items].norm(2, dim=1).pow(2)
        ).mean()
        return loss + reg_weight * reg


def metrics_at_k(ranked_items, gt_set, K):
    topk = ranked_items[:K]
    hits = [1 if x in gt_set else 0 for x in topk]
    hit_count = sum(hits)

    precision = hit_count / K
    recall = hit_count / max(len(gt_set), 1)

    dcg = 0.0
    for idx, h in enumerate(hits):
        if h:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(gt_set), K)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return precision, recall, ndcg


@torch.no_grad()
def evaluate_sampled(model: LightGCN, train_csr, test_csr, num_items: int, device: str, seed_for_eval: int, save_csv=None):
    indptr_tr, indices_tr = train_csr
    indptr_te, indices_te = test_csr

    user_emb, item_emb = model.get_user_item_emb()
    user_emb = user_emb.to(device)
    item_emb = item_emb.to(device)

    rng = np.random.default_rng(seed_for_eval + 999)
    users = np.where((indptr_te[1:] - indptr_te[:-1]) > 0)[0]
    if len(users) == 0:
        raise RuntimeError("No users with test interactions. Check your split or threshold.")

    sums = {K: {"p": 0.0, "r": 0.0, "n": 0.0} for K in cfg.Ks}
    n_users = 0
    per_user_rows = []

    for u in users:
        start, end = indptr_te[u], indptr_te[u + 1]
        gt_items = indices_te[start:end]
        gt_set = set(map(int, gt_items.tolist()))
        pos = int(gt_items[rng.integers(0, len(gt_items))])

        negs = []
        while len(negs) < cfg.sampled_negatives:
            j = int(rng.integers(0, num_items))
            if j in gt_set:
                continue
            if user_has_item(indptr_tr, indices_tr, int(u), j):
                continue
            negs.append(j)

        cand = np.array([pos] + negs, dtype=np.int64)
        uvec = user_emb[int(u)].unsqueeze(0)
        ivec = item_emb[cand]
        scores = (uvec * ivec).sum(dim=1).detach().cpu().numpy()
        ranked = cand[np.argsort(-scores)]

        row = {"user_idx": int(u)}
        for K in cfg.Ks:
            p, r, n = metrics_at_k(ranked, {pos}, K)
            sums[K]["p"] += p
            sums[K]["r"] += r
            sums[K]["n"] += n
            row[f"precision{K}"] = p
            row[f"recall{K}"] = r
            row[f"ndcg{K}"] = n

        per_user_rows.append(row)
        n_users += 1

    results = {}
    for K in cfg.Ks:
        results[K] = {
            "precision": sums[K]["p"] / n_users,
            "recall": sums[K]["r"] / n_users,
            "ndcg": sums[K]["n"] / n_users,
            "users_eval": n_users,
            "mode": "sampled(1pos+neg)",
            "negatives": cfg.sampled_negatives,
        }

    if save_csv is not None:
        pd.DataFrame(per_user_rows).to_csv(save_csv, index=False)
        print(f"Saved per-user metrics → {save_csv}")

    return results


@torch.no_grad()
def evaluate_full_ranking(model: LightGCN, train_csr, test_csr, num_items: int, device: str):
    indptr_tr, indices_tr = train_csr
    indptr_te, indices_te = test_csr

    user_emb, item_emb = model.get_user_item_emb()
    user_emb = user_emb.to(device)
    item_emb = item_emb.to(device)

    users = np.where((indptr_te[1:] - indptr_te[:-1]) > 0)[0]
    if len(users) == 0:
        raise RuntimeError("No users with test interactions. Check your split or threshold.")

    sums = {K: {"p": 0.0, "r": 0.0, "n": 0.0} for K in cfg.Ks}
    n_users = 0
    all_items = torch.arange(num_items, device=device)

    for u in users:
        start, end = indptr_te[u], indptr_te[u + 1]
        gt = indices_te[start:end]
        gt_set = set(map(int, gt.tolist()))

        uvec = user_emb[int(u)].unsqueeze(0)
        scores = (uvec * item_emb).sum(dim=1)

        tr_s, tr_e = indptr_tr[u], indptr_tr[u + 1]
        train_items = indices_tr[tr_s:tr_e]
        if len(train_items) > 0:
            scores[torch.tensor(train_items, device=device, dtype=torch.long)] = -1e9

        ranked = all_items[torch.argsort(scores, descending=True)].detach().cpu().numpy()

        for K in cfg.Ks:
            p, r, n = metrics_at_k(ranked, gt_set, K)
            sums[K]["p"] += p
            sums[K]["r"] += r
            sums[K]["n"] += n

        n_users += 1

    results = {}
    for K in cfg.Ks:
        results[K] = {
            "precision": sums[K]["p"] / n_users,
            "recall": sums[K]["r"] / n_users,
            "ndcg": sums[K]["n"] / n_users,
            "users_eval": n_users,
            "mode": "full",
        }
    return results


def train_lightgcn_for_seed(run_seed: int):
    set_seed(run_seed)

    out = Path(cfg.out_dir)
    multiseed_dir = out / "multiseed"
    per_seed_dir = multiseed_dir / "per_seed_outputs"
    per_seed_dir.mkdir(parents=True, exist_ok=True)

    train_edges = np.load(out / "npy" / "train_edges.npy")
    val_edges = np.load(out / "npy" / "val_edges.npy")
    test_edges = np.load(out / "npy" / "test_edges.npy")
    user2idx = load_pickle(out / "model" / "user2idx.pkl")
    item2idx = load_pickle(out / "model" / "item2idx.pkl")

    num_users = len(user2idx)
    num_items = len(item2idx)

    print(
        f"Loaded edges. Users={num_users:,} Items={num_items:,} "
        f"Train={train_edges.shape[1]:,} Val={val_edges.shape[1]:,} Test={test_edges.shape[1]:,}"
    )
    print(f"[RUN] Starting seed={run_seed}")

    train_csr = edges_to_user_csr(train_edges, num_users)
    val_csr = edges_to_user_csr(val_edges, num_users)
    test_csr = edges_to_user_csr(test_edges, num_users)

    device = cfg.device
    print("Using device:", device)

    cred_np = load_credibility_vector(cfg.cred_csv_path, user2idx)
    cred_t = torch.tensor(cred_np, dtype=torch.float32, device=device)

    print(f"[CRED] Using softened credibility weighting with alpha={cfg.cred_alpha:.2f} and num_layers={cfg.num_layers}")
    M_ui, M_iu = build_message_passing_mats(train_edges, num_users, num_items, cred_t, device=device, alpha=cfg.cred_alpha)

    model = LightGCN(num_users, num_items, cfg.emb_dim, cfg.num_layers, M_ui, M_iu).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    rng = np.random.default_rng(run_seed)
    indptr_tr, _ = train_csr
    train_users = np.where((indptr_tr[1:] - indptr_tr[:-1]) > 0)[0]
    if len(train_users) == 0:
        raise RuntimeError("No train users with interactions. Check your threshold/split.")

    best_val = -1.0
    best_epoch = -1
    best_path = per_seed_dir / f"cred_aware_best_model_seed_{run_seed}.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        rng.shuffle(train_users)

        total_loss = 0.0
        steps = 0

        for start in range(0, len(train_users), cfg.batch_size):
            batch_users = train_users[start : start + cfg.batch_size]

            pos_items = []
            neg_items = []
            used_users = []

            indptr, indices = train_csr

            for u in batch_users:
                p = sample_pos_item(indptr, indices, int(u), rng)
                if p is None:
                    continue
                n = sample_neg_item(indptr, indices, int(u), num_items, rng)
                used_users.append(int(u))
                pos_items.append(p)
                neg_items.append(n)

            if len(pos_items) == 0:
                continue

            users_t = torch.tensor(used_users, device=device, dtype=torch.long)
            pos_t = torch.tensor(pos_items, device=device, dtype=torch.long)
            neg_t = torch.tensor(neg_items, device=device, dtype=torch.long)

            user_emb, item_emb = model.get_user_item_emb()
            loss = model.bpr_loss(users_t, pos_t, neg_t, user_emb, item_emb, cfg.reg)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        print(f"Seed {run_seed} | Epoch {epoch:02d} | loss={avg_loss:.6f}")

        if epoch % cfg.eval_every == 0:
            model.eval()

            if cfg.eval_mode == "full":
                val_res = evaluate_full_ranking(model, train_csr, val_csr, num_items, device)
            else:
                val_res = evaluate_sampled(model, train_csr, val_csr, num_items, device, seed_for_eval=run_seed)

            selK = max(cfg.Ks)
            val_score = val_res[selK]["recall"]

            print("VAL metrics:")
            for K in cfg.Ks:
                r = val_res[K]
                print(f"  K={K}: P={r['precision']:.4f} R={r['recall']:.4f} NDCG={r['ndcg']:.4f} ({r['mode']})")

            if val_score > best_val:
                best_val = val_score
                best_epoch = epoch
                torch.save(model.state_dict(), best_path)
                print(f"  ✅ Saved best model to {best_path} (val Recall@{selK}={best_val:.4f})")

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        model.eval()

    per_user_csv = per_seed_dir / f"cred_aware_seed_{run_seed}_per_user_metrics.csv"

    if cfg.eval_mode == "full":
        test_res = evaluate_full_ranking(model, train_csr, test_csr, num_items, device)
    else:
        test_res = evaluate_sampled(
            model,
            train_csr,
            test_csr,
            num_items,
            device,
            seed_for_eval=run_seed,
            save_csv=per_user_csv,
        )

    print("\nTEST metrics:")
    for K in cfg.Ks:
        r = test_res[K]
        print(f"  K={K}: P={r['precision']:.4f} R={r['recall']:.4f} NDCG={r['ndcg']:.4f} ({r['mode']})")

    row = {
        "seed": run_seed,
        "model": cfg.model_name,
        "best_epoch": best_epoch,
        "val_recall_selectedK": best_val,
        "cred_alpha": cfg.cred_alpha,
        "num_layers": cfg.num_layers,
    }
    for K in cfg.Ks:
        row[f"precision{K}"] = test_res[K]["precision"]
        row[f"recall{K}"] = test_res[K]["recall"]
        row[f"ndcg{K}"] = test_res[K]["ndcg"]

    pd.DataFrame([row]).to_csv(per_seed_dir / f"cred_aware_seed_{run_seed}_results.csv", index=False)
    with open(per_seed_dir / f"cred_aware_seed_{run_seed}_results.json", "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)

    return row


def run_single_seed_with_log(run_seed: int):
    out = Path(cfg.out_dir)
    multiseed_dir = out / "multiseed"
    per_seed_dir = multiseed_dir / "per_seed_outputs"
    per_seed_dir.mkdir(parents=True, exist_ok=True)

    log_path = per_seed_dir / f"cred_aware_seed_{run_seed}_console_output.txt"
    with open(log_path, "w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):
            row = train_lightgcn_for_seed(run_seed)

    print(f"Finished seed {run_seed}")
    print(f"Saved log: {log_path}")
    print(f"Saved CSV: {per_seed_dir / f'cred_aware_seed_{run_seed}_results.csv'}")
    print(f"Saved JSON: {per_seed_dir / f'cred_aware_seed_{run_seed}_results.json'}")
    print(f"Saved per-user CSV: {per_seed_dir / f'cred_aware_seed_{run_seed}_per_user_metrics.csv'}")
    return row


def run_multiple_seeds():
    out = Path(cfg.out_dir)
    multiseed_dir = out / "multiseed"
    per_seed_dir = multiseed_dir / "per_seed_outputs"
    multiseed_dir.mkdir(parents=True, exist_ok=True)
    per_seed_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for run_seed in cfg.seeds:
        print("\n" + "=" * 80)
        print(f"Running credibility-aware LightGCN for seed={run_seed}")
        print("=" * 80)

        row = run_single_seed_with_log(run_seed)
        all_rows.append(row)

        pd.DataFrame(all_rows).to_csv(multiseed_dir / "cred_aware_multiseed_results_partial.csv", index=False)

    final_df = pd.DataFrame(all_rows).sort_values("seed")
    final_csv = multiseed_dir / "cred_aware_multiseed_results.csv"
    final_df.to_csv(final_csv, index=False)

    print("\n✅ Multi-seed credibility-aware results saved to:")
    print(final_csv)
    print("\nPer-seed outputs folder:")
    print(per_seed_dir)
    print("\nResults preview:")
    print(final_df.to_string(index=False))

    return final_df


def main():
    ensure_paths()

    out = Path(cfg.out_dir)
    train_edge_path = out / "npy" / "train_edges.npy"

    if not train_edge_path.exists():
        print("Graph files not found. Building graph first...")
        build_graph_from_jsonl()
    else:
        print("Graph files exist. Skipping construction.")

    run_multiple_seeds()


if __name__ == "__main__":
    main()
