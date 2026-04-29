
import math
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    brier_score_loss,
)

PRED_DIR = Path(
    "/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System/graph_pyg_parent_asin_feature/credibility_eval/multiseed_predictions"
)

OUT_DIR = Path(
    "/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System/graph_pyg_parent_asin_feature/credibility_eval/multiseed_results"
)

THRESHOLD = 0.5
N_BINS = 10
CONF_LEVEL_Z = 1.96


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)

    ece = 0.0
    n = len(y_true)

    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(y_prob[mask].mean())
        avg_acc = float(y_true[mask].mean())
        gap = abs(avg_conf - avg_acc)
        ece += (count / n) * gap

    return float(ece)


def parse_seed_from_name(path):
    stem = path.stem
    parts = stem.split("_")
    for i, p in enumerate(parts):
        if p == "seed" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except Exception:
                pass
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else -1


def evaluate_one_file(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = {"y_true", "y_score"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing columns: {sorted(missing)}. "
            f"Required columns are: y_true, y_score"
        )

    y_true = df["y_true"].astype(int).values
    y_score = df["y_score"].astype(float).values
    y_pred = (y_score >= THRESHOLD).astype(int)

    return {
        "seed": parse_seed_from_name(csv_path),
        "file": str(csv_path),
        "n_samples": len(df),
        "auc": roc_auc_score(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "brier_score": brier_score_loss(y_true, y_score),
        "ece": expected_calibration_error(y_true, y_score, n_bins=N_BINS),
    }


def summarize_metric(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    ci_low = mean - CONF_LEVEL_Z * sem
    ci_high = mean + CONF_LEVEL_Z * sem
    return mean, std, ci_low, ci_high


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PRED_DIR.exists():
        raise FileNotFoundError(f"Prediction directory not found: {PRED_DIR}")

    csv_files = sorted(PRED_DIR.glob("credibility_predictions_test_seed_*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No prediction CSV files found in: {PRED_DIR}\n"
            f"Expected files like: credibility_predictions_test_seed_42.csv"
        )

    rows = []
    for path in csv_files:
        rows.append(evaluate_one_file(path))

    per_seed_df = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)

    metrics = ["auc", "f1", "precision", "recall", "accuracy", "brier_score", "ece"]
    summary_rows = []
    for metric in metrics:
        mean, std, ci_low, ci_high = summarize_metric(per_seed_df[metric].values)
        summary_rows.append({
            "metric": metric,
            "n_seeds": len(per_seed_df),
            "mean": mean,
            "std": std,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "mean_pm_std": f"{mean:.6f} ± {std:.6f}",
        })

    summary_df = pd.DataFrame(summary_rows)

    per_seed_csv = OUT_DIR / "credibility_metrics_per_seed.csv"
    summary_csv = OUT_DIR / "credibility_metrics_summary.csv"
    report_txt = OUT_DIR / "credibility_metrics_report.txt"

    per_seed_df.to_csv(per_seed_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    lines = []
    lines.append("Credibility Prediction Evaluation (Multiple Seeds)")
    lines.append("================================================")
    lines.append(f"Input directory: {PRED_DIR}")
    lines.append(f"Number of seed files: {len(per_seed_df)}")
    lines.append("")
    lines.append("Per-seed results:")
    lines.append(per_seed_df.to_string(index=False))
    lines.append("")
    lines.append("Summary:")
    lines.append(summary_df.to_string(index=False))
    report_txt.write_text("\n".join(lines), encoding="utf-8")

    print("\n=== Per-seed credibility prediction metrics ===")
    print(per_seed_df.to_string(index=False))
    print("\n=== Summary (mean ± std, 95% CI) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {per_seed_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {report_txt}")


if __name__ == "__main__":
    main()
