from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.explainability.explainer import DeliveryExplainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("evaluate_explanations")


def summarize_metric(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _top_k_dict(attributions: dict[str, float], k: int = 5) -> list[dict[str, float | str]]:
    ranked = sorted(attributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
    return [{"feature": feat, "attribution": round(float(val), 4)} for feat, val in ranked]


def run_evaluation(
    root_dir: Path | None = None,
    n_samples: int = 30,
    lime_num_samples: int = 2000,
    sample_seed: int = 42,
    stability_seeds: list[int] | None = None,
) -> dict:
    root = root_dir or Path(__file__).resolve().parent.parent.parent
    reports_dir = root / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)

    explainer = DeliveryExplainer(root)
    test_df = pd.read_csv(root / "data" / "interim" / "test.csv").dropna().reset_index(drop=True)

    sampled_df = test_df.sample(n=n_samples, random_state=sample_seed)
    logger.info(f"Evaluating SHAP and LIME on {n_samples} random held-out test observations...")

    records: list[dict] = []
    detailed_cases: list[dict] = []

    for seq_idx, (orig_idx, row) in enumerate(sampled_df.iterrows(), start=1):
        row_df = pd.DataFrame([row[explainer.raw_features]])
        actual_y = float(row["time_taken"])

        exp = explainer.explain(row_df, num_samples=lime_num_samples, random_state=sample_seed)

        rec = {
            "sample_num": seq_idx,
            "test_index": int(orig_idx),
            "actual_minutes": round(actual_y, 2),
            "black_box_pred": round(exp.shap.black_box_prediction, 4),
            "lime_surrogate_pred": round(exp.lime.local_surrogate_prediction, 4),
            "lime_fidelity_r2": round(exp.lime.local_fidelity_r2, 4),
            "shap_expected_value": round(exp.shap.expected_value, 4),
            "shap_reconstructed": round(exp.shap.reconstructed_output, 4),
            "shap_abs_error": exp.shap.abs_reconstruction_error,
            "shap_top3": ", ".join(exp.agreement.shap_top3),
            "lime_top3": ", ".join(exp.agreement.lime_top3),
            "shared_top3": ", ".join(exp.agreement.shared_top3),
            "shared_count": len(exp.agreement.shared_top3),
            "top3_agreement": round(exp.agreement.top3_agreement, 4),
            "same_direction_count": exp.agreement.same_direction_count,
            "directional_agreement": (
                round(exp.agreement.directional_agreement, 4)
                if exp.agreement.directional_agreement is not None
                else np.nan
            ),
        }
        records.append(rec)

        detailed_cases.append(
            {
                "sample_num": seq_idx,
                "test_index": int(orig_idx),
                "actual_minutes": actual_y,
                "inputs": {col: row[col].item() if hasattr(row[col], "item") else row[col] for col in explainer.raw_features},
                "black_box_pred": round(exp.shap.black_box_prediction, 4),
                "lime_surrogate_pred": round(exp.lime.local_surrogate_prediction, 4),
                "lime_fidelity_r2": round(exp.lime.local_fidelity_r2, 4),
                "shap_expected_value": round(exp.shap.expected_value, 4),
                "shap_reconstructed": round(exp.shap.reconstructed_output, 4),
                "shap_abs_error": exp.shap.abs_reconstruction_error,
                "shap_top3": exp.agreement.shap_top3,
                "lime_top3": exp.agreement.lime_top3,
                "shared_top3": exp.agreement.shared_top3,
                "top3_agreement": round(exp.agreement.top3_agreement, 4),
                "directional_agreement": exp.agreement.directional_agreement,
                "shap_top5": _top_k_dict(exp.shap.feature_attributions, 5),
                "lime_top5": _top_k_dict(exp.lime.feature_attributions, 5),
                "plain_language_summary": exp.plain_language_summary,
            }
        )

        if seq_idx % 5 == 0 or seq_idx == n_samples:
            logger.info(
                f"  [{seq_idx:02d}/{n_samples}] LIME R2={exp.lime.local_fidelity_r2:.3f}, "
                f"SHAP err={exp.shap.abs_reconstruction_error:.2e}, "
                f"Top-3 agree={exp.agreement.top3_agreement:.2f}"
            )

    results_df = pd.DataFrame(records)
    csv_path = reports_dir / "explainability_30_samples.csv"
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Saved 30-sample evaluation table to {csv_path}")

    dir_valid = results_df["directional_agreement"].dropna().tolist()
    summary_stats = {
        "n_test_observations": n_samples,
        "sample_seed": sample_seed,
        "lime_num_samples": lime_num_samples,
        "lime_fidelity_r2": summarize_metric(results_df["lime_fidelity_r2"].tolist()),
        "shap_abs_reconstruction_error": summarize_metric(results_df["shap_abs_error"].tolist()),
        "top3_feature_agreement": summarize_metric(results_df["top3_agreement"].tolist()),
        "directional_agreement_shared_top3": summarize_metric(dir_valid) if dir_valid else None,
    }

    # Select 3 representative cases per Section 3 of Project 2 PDF
    # Case 1: High LIME fidelity with strong LIME/SHAP agreement
    case_1 = max(
        detailed_cases,
        key=lambda c: (
            c["top3_agreement"],
            c["directional_agreement"] if c["directional_agreement"] is not None else -1.0,
            c["lime_fidelity_r2"],
        ),
    )

    # Case 2: Low LIME fidelity (distinct from Case 1)
    remaining_for_2 = [c for c in detailed_cases if c["test_index"] != case_1["test_index"]]
    case_2 = min(remaining_for_2, key=lambda c: c["lime_fidelity_r2"])

    # Case 3: Substantial disagreement between LIME and SHAP (distinct from Case 1 & Case 2)
    used_indices = {case_1["test_index"], case_2["test_index"]}
    remaining_for_3 = [c for c in detailed_cases if c["test_index"] not in used_indices]
    case_3 = min(
        remaining_for_3,
        key=lambda c: (
            c["top3_agreement"],
            c["directional_agreement"] if c["directional_agreement"] is not None else 0.0,
            -c["lime_fidelity_r2"],
        ),
    )

    # Seed stability check: 1 held-out test observation across 5 random seeds
    seeds = stability_seeds or [11, 22, 33, 44, 55]
    stability_target_idx = int(sampled_df.index[0])
    stability_row_df = pd.DataFrame([sampled_df.iloc[0][explainer.raw_features]])
    shap_ref = explainer.explain_shap(stability_row_df)

    logger.info(f"Running 5-seed LIME stability check on test index {stability_target_idx}...")
    seed_runs: list[dict] = []
    seed_weight_matrix: dict[str, list[float]] = {f: [] for f in explainer.raw_features}
    top3_sets: list[set[str]] = []
    top3_ordered: list[list[str]] = []

    for seed in seeds:
        lime_res = explainer.explain_lime(
            stability_row_df,
            num_samples=lime_num_samples,
            random_state=seed,
        )
        ranked = sorted(
            lime_res.feature_attributions.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
        top3 = [f for f, _ in ranked[:3]]
        top5 = [f for f, _ in ranked[:5]]
        top3_sets.append(set(top3))
        top3_ordered.append(top3)

        for f, w in lime_res.feature_attributions.items():
            seed_weight_matrix[f].append(w)

        seed_runs.append(
            {
                "seed": seed,
                "black_box_pred": round(lime_res.black_box_prediction, 4),
                "lime_surrogate_pred": round(lime_res.local_surrogate_prediction, 4),
                "lime_fidelity_r2": round(lime_res.local_fidelity_r2, 4),
                "top1": top3[0],
                "top2": top3[1],
                "top3": top3[2],
                "top5": ", ".join(top5),
                "top1_weight": round(lime_res.feature_attributions[top3[0]], 4),
                "top2_weight": round(lime_res.feature_attributions[top3[1]], 4),
                "top3_weight": round(lime_res.feature_attributions[top3[2]], 4),
            }
        )

    # Pairwise Top-3 overlap across all C(5,2)=10 seed pairs
    pairwise_overlaps: list[float] = []
    for i in range(len(top3_sets)):
        for j in range(i + 1, len(top3_sets)):
            pairwise_overlaps.append(len(top3_sets[i] & top3_sets[j]) / 3.0)

    exact_top3_order_matches = sum(1 for t in top3_ordered if t == top3_ordered[0])
    feature_top3_freq: dict[str, int] = {}
    for s in top3_sets:
        for f in s:
            feature_top3_freq[f] = feature_top3_freq.get(f, 0) + 1

    weight_stability = [
        {
            "feature": f,
            "mean_weight": round(float(np.mean(ws)), 4),
            "std_weight": round(float(np.std(ws)), 4),
            "top3_appearances_out_of_5": feature_top3_freq.get(f, 0),
        }
        for f, ws in sorted(
            seed_weight_matrix.items(),
            key=lambda kv: abs(float(np.mean(kv[1]))),
            reverse=True,
        )[:6]
    ]

    seed_df = pd.DataFrame(seed_runs)
    seed_csv_path = reports_dir / "lime_seed_stability.csv"
    seed_df.to_csv(seed_csv_path, index=False)
    logger.info(f"Saved 5-seed LIME stability table to {seed_csv_path}")

    full_summary = {
        "summary_statistics": summary_stats,
        "representative_cases": {
            "case_1_high_fidelity_strong_agreement": case_1,
            "case_2_low_lime_fidelity": case_2,
            "case_3_substantial_disagreement": case_3,
        },
        "seed_stability_check": {
            "test_index": stability_target_idx,
            "seeds": seeds,
            "black_box_pred": round(shap_ref.black_box_prediction, 4),
            "shap_top3_reference": [
                f for f, _ in sorted(shap_ref.feature_attributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
            ],
            "mean_pairwise_top3_overlap": round(float(np.mean(pairwise_overlaps)), 4),
            "min_pairwise_top3_overlap": round(float(np.min(pairwise_overlaps)), 4),
            "exact_top3_order_matches_with_first_seed": f"{exact_top3_order_matches}/{len(seeds)}",
            "top_features_weight_stability": weight_stability,
            "per_seed_runs": seed_runs,
        },
    }

    summary_json_path = reports_dir / "explainability_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    logger.info(f"Saved explainability evaluation summary to {summary_json_path}")

    return full_summary


if __name__ == "__main__":
    run_evaluation()
