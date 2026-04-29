
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    brier_score_loss,
)

PRED_CSV = Path(
    "/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System/graph_pyg_parent_asin_feature/credibility_eval/credibility_predictions_test.csv"
)

OUT_DIR = Path(
    "/home/dsai-st125024/project/Beyond-Binary-Fake-User-Detection-A-Credibility-Aware-Graph-based-Recommender-System/graph_pyg_parent_asin_feature/credibility_eval/results_single_seed"
)

THRESHOLD = 0.5
N_BINS = 10


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)

    ece = 0.0
    rows = []
    n = len(y_true)

    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())

        if count == 0:
            rows.append({
                "bin": b,
                "bin_left": bins[b],
                "bin_right": bins[b + 1],
                "count": 0,
                "avg_confidence": np.nan,
                "avg_accuracy": np.nan,
                "gap": np.nan,
            })
            continue

        avg_conf = float(y_prob[mask].mean())
        avg_acc = float(y_true[mask].mean())
        gap = abs(avg_conf - avg_acc)
        ece += (count / n) * gap

        rows.append({
            "bin": b,
            "bin_left": bins[b],
            "bin_right": bins[b + 1],
            "count": count,
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
            "gap": gap,
        })

    return float(ece), pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PRED_CSV.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {PRED_CSV}")

    df = pd.read_csv(PRED_CSV)

    required_cols = {"y_true", "y_score"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing columns: {sorted(missing)}. "
            f"Required columns are: y_true, y_score"
        )

    y_true = df["y_true"].astype(int).values
    y_score = df["y_score"].astype(float).values
    y_pred = (y_score >= THRESHOLD).astype(int)

    auc = roc_auc_score(y_true, y_score)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    brier = brier_score_loss(y_true, y_score)
    ece, reliability_df = expected_calibration_error(y_true, y_score, n_bins=N_BINS)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics_df = pd.DataFrame([{
        "n_samples": len(df),
        "threshold": THRESHOLD,
        "auc": auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "brier_score": brier,
        "ece": ece,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }])

    metrics_csv = OUT_DIR / "credibility_metrics_single_seed.csv"
    reliability_csv = OUT_DIR / "reliability_table_single_seed.csv"
    report_txt = OUT_DIR / "credibility_report_single_seed.txt"

    metrics_df.to_csv(metrics_csv, index=False)
    reliability_df.to_csv(reliability_csv, index=False)

    report_lines = [
        "Credibility Prediction Evaluation (Single Seed)",
        "=============================================",
        f"Input file: {PRED_CSV}",
        "",
        f"Samples:    {len(df)}",
        f"AUC:        {auc:.6f}",
        f"F1:         {f1:.6f}",
        f"Precision:  {precision:.6f}",
        f"Recall:     {recall:.6f}",
        f"Accuracy:   {accuracy:.6f}",
        f"Brier:      {brier:.6f}",
        f"ECE:        {ece:.6f}",
        "",
        f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}",
    ]
    report_txt.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n=== Credibility Prediction Evaluation (Single Seed) ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved: {metrics_csv}")
    print(f"Saved: {reliability_csv}")
    print(f"Saved: {report_txt}")


if __name__ == "__main__":
    main()
