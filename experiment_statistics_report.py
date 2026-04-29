import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)


def mean_std_ci(values, confidence=0.95):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n <= 1:
        return mean, std, mean, mean

    sem = stats.sem(arr, nan_policy="omit")
    ci_low, ci_high = stats.t.interval(confidence, df=n - 1, loc=mean, scale=sem)
    return mean, std, float(ci_low), float(ci_high)


def cohens_d_paired(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x - y
    diff_std = np.std(diff, ddof=1)
    if diff_std == 0:
        return 0.0
    return float(np.mean(diff) / diff_std)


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

        avg_conf = float(np.mean(y_prob[mask]))
        avg_acc = float(np.mean(y_true[mask]))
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


def load_or_build_combined_rec_df(rec_csv=None, baseline_rec_csv=None, cred_rec_csv=None, out_dir=None):
    if rec_csv:
        rec_df = pd.read_csv(rec_csv)
        return rec_df, Path(rec_csv)

    if baseline_rec_csv and cred_rec_csv:
        baseline_df = pd.read_csv(baseline_rec_csv)
        cred_df = pd.read_csv(cred_rec_csv)
        combined_df = pd.concat([baseline_df, cred_df], ignore_index=True)

        combined_path = out_dir / "combined_results.csv"
        combined_df.to_csv(combined_path, index=False)
        print(f"Saved combined recommendation CSV to: {combined_path}")
        return combined_df, combined_path

    raise ValueError(
        "Provide either --rec_csv OR both --baseline_rec_csv and --cred_rec_csv"
    )


def summarize_recommendation_results(rec_df, out_dir):
    required_cols = {
        "seed", "model",
        "precision10", "recall10", "ndcg10",
        "precision20", "recall20", "ndcg20"
    }
    missing = required_cols - set(rec_df.columns)
    if missing:
        raise ValueError(f"Recommendation CSV missing required columns: {sorted(missing)}")

    metrics = ["precision10", "recall10", "ndcg10", "precision20", "recall20", "ndcg20"]

    summary_rows = []
    for model_name, g in rec_df.groupby("model"):
        for metric in metrics:
            vals = g[metric].dropna().values
            mean, std, ci_low, ci_high = mean_std_ci(vals)
            summary_rows.append({
                "model": model_name,
                "metric": metric,
                "n_seeds": len(vals),
                "mean": mean,
                "std": std,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "mean_pm_std": f"{mean:.4f} ± {std:.4f}",
                "ci95": f"[{ci_low:.4f}, {ci_high:.4f}]",
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(["metric", "model"])
    summary_df.to_csv(out_dir / "recommendation_summary.csv", index=False)
    return summary_df


def paired_tests_recommendation(rec_df, out_dir, baseline_name="baseline", compare_name="cred_aware"):
    metrics = ["precision10", "recall10", "ndcg10", "precision20", "recall20", "ndcg20"]

    base = rec_df[rec_df["model"] == baseline_name].copy()
    comp = rec_df[rec_df["model"] == compare_name].copy()

    if base.empty:
        raise ValueError(f"No rows found for baseline model='{baseline_name}'")
    if comp.empty:
        raise ValueError(f"No rows found for comparison model='{compare_name}'")

    merged = pd.merge(
        base,
        comp,
        on="seed",
        suffixes=("_baseline", "_compare"),
        how="inner"
    )

    if merged.empty:
        raise ValueError("No overlapping seeds between baseline and comparison models.")

    rows = []
    for metric in metrics:
        x = merged[f"{metric}_compare"].astype(float).values
        y = merged[f"{metric}_baseline"].astype(float).values

        t_stat, p_value = stats.ttest_rel(x, y)
        effect_size = cohens_d_paired(x, y)
        diff = x - y
        diff_mean, diff_std, diff_ci_low, diff_ci_high = mean_std_ci(diff)

        rows.append({
            "metric": metric,
            "n_pairs": len(x),
            "baseline_mean": float(np.mean(y)),
            "compare_mean": float(np.mean(x)),
            "mean_difference": diff_mean,
            "std_difference": diff_std,
            "diff_ci95_low": diff_ci_low,
            "diff_ci95_high": diff_ci_high,
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "cohens_d_paired": effect_size,
            "significant_p_lt_0_05": bool(p_value < 0.05),
        })

    tests_df = pd.DataFrame(rows).sort_values("metric")
    tests_df.to_csv(out_dir / "recommendation_paired_tests.csv", index=False)
    return tests_df


def evaluate_credibility_predictions(cred_df, out_dir, threshold=0.5, n_bins=10):
    required_cols = {"y_true", "y_score"}
    missing = required_cols - set(cred_df.columns)
    if missing:
        raise ValueError(f"Credibility CSV missing required columns: {sorted(missing)}")

    y_true = cred_df["y_true"].astype(int).values
    y_score = cred_df["y_score"].astype(float).values

    if "y_pred" in cred_df.columns:
        y_pred = cred_df["y_pred"].astype(int).values
    else:
        y_pred = (y_score >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_score)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_score)
    ece, reliability_df = expected_calibration_error(y_true, y_score, n_bins=n_bins)

    reliability_df.to_csv(out_dir / "credibility_reliability_table.csv", index=False)

    report_lines = [
        "Credibility Prediction Metrics",
        "==============================",
        f"Samples           : {len(y_true)}",
        f"AUC               : {auc:.6f}",
        f"Precision         : {precision:.6f}",
        f"Recall            : {recall:.6f}",
        f"F1                : {f1:.6f}",
        f"Brier Score       : {brier:.6f}",
        f"ECE ({n_bins} bins)      : {ece:.6f}",
        f"Threshold used    : {threshold:.4f}",
        "",
        "Calibration note:",
        "- Lower Brier score is better.",
        "- Lower ECE is better.",
    ]
    report_text = "\n".join(report_lines)
    (out_dir / "credibility_metrics.txt").write_text(report_text, encoding="utf-8")

    return {
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier_score": brier,
        "ece": ece,
    }


def resolve_default_out_dir(rec_csv=None, cred_csv=None, baseline_rec_csv=None, cred_rec_csv=None):
    for p in [rec_csv, cred_csv, baseline_rec_csv, cred_rec_csv]:
        if p:
            return Path(p).resolve().parent / "stat_results"
    return Path.cwd() / "stat_results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rec_csv", type=str, default=None, help="Path to combined seed-wise recommendation results CSV")
    parser.add_argument("--baseline_rec_csv", type=str, default=None, help="Path to baseline multi-seed results CSV")
    parser.add_argument("--cred_rec_csv", type=str, default=None, help="Path to credibility-aware multi-seed results CSV")
    parser.add_argument("--cred_csv", type=str, default=None, help="Path to credibility prediction CSV")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (optional; defaults to a stat_results folder)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for y_score -> y_pred if y_pred absent")
    parser.add_argument("--n_bins", type=int, default=10, help="Number of bins for ECE")
    parser.add_argument("--baseline_name", type=str, default="baseline", help="Baseline model name")
    parser.add_argument("--compare_name", type=str, default="cred_aware", help="Comparison model name")

    args, unknown = parser.parse_known_args()

    if unknown:
        print("Ignoring extra arguments not used by this statistics script:")
        print(" ".join(unknown))

    if (args.rec_csv is None and (args.baseline_rec_csv is None or args.cred_rec_csv is None)
            and args.cred_csv is None):
        raise ValueError(
            "Provide at least one of: --rec_csv, both --baseline_rec_csv and --cred_rec_csv, or --cred_csv"
        )

    out_dir = Path(args.out_dir) if args.out_dir else resolve_default_out_dir(
        rec_csv=args.rec_csv,
        cred_csv=args.cred_csv,
        baseline_rec_csv=args.baseline_rec_csv,
        cred_rec_csv=args.cred_rec_csv,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using output directory: {out_dir}")

    if args.rec_csv is not None or (args.baseline_rec_csv is not None and args.cred_rec_csv is not None):
        rec_df, used_rec_path = load_or_build_combined_rec_df(
            rec_csv=args.rec_csv,
            baseline_rec_csv=args.baseline_rec_csv,
            cred_rec_csv=args.cred_rec_csv,
            out_dir=out_dir,
        )

        print(f"Using recommendation input: {used_rec_path}")

        summary_df = summarize_recommendation_results(rec_df, out_dir)
        tests_df = paired_tests_recommendation(
            rec_df,
            out_dir,
            baseline_name=args.baseline_name,
            compare_name=args.compare_name,
        )

        print("\nRecommendation summary saved to:")
        print(out_dir / "recommendation_summary.csv")
        print("\nRecommendation paired tests saved to:")
        print(out_dir / "recommendation_paired_tests.csv")
        print("\nRecommendation summary preview:")
        print(summary_df.head(12).to_string(index=False))
        print("\nPaired test results:")
        print(tests_df.to_string(index=False))

    if args.cred_csv is not None:
        cred_df = pd.read_csv(args.cred_csv)
        cred_res = evaluate_credibility_predictions(
            cred_df,
            out_dir,
            threshold=args.threshold,
            n_bins=args.n_bins,
        )

        print("\nCredibility metrics saved to:")
        print(out_dir / "credibility_metrics.txt")
        print("\nReliability table saved to:")
        print(out_dir / "credibility_reliability_table.csv")
        print("\nCredibility metric summary:")
        for k, v in cred_res.items():
            print(f"{k}: {v:.6f}")


if __name__ == "__main__":
    main()
