import logging
from pathlib import Path

import pandas as pd

from src.explainability.explainer import DeliveryExplainer, build_and_save_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("build_explainer_artifacts")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    paths = build_and_save_artifacts(root)
    for name, path in paths.items():
        size_kb = path.stat().st_size / 1024.0
        logger.info(f"Saved {name} -> {path} ({size_kb:.1f} KB)")

    # Smoke-test reloading from saved artifacts on 1 held-out test row
    explainer = DeliveryExplainer(root)
    test_df = pd.read_csv(root / "data" / "interim" / "test.csv").dropna().reset_index(drop=True)
    sample_row = test_df[explainer.raw_features].iloc[[0]]

    result = explainer.explain(sample_row, num_samples=2000, random_state=42)
    logger.info(
        f"Smoke test | Pred: {result.shap.black_box_prediction:.3f} min | "
        f"SHAP baseline: {result.shap.expected_value:.3f} | "
        f"SHAP recon: {result.shap.reconstructed_output:.3f} | "
        f"SHAP abs err: {result.shap.abs_reconstruction_error:.2e}"
    )
    logger.info(
        f"Smoke test | LIME surrogate: {result.lime.local_surrogate_prediction:.3f} min | "
        f"LIME R2: {result.lime.local_fidelity_r2:.4f} | "
        f"Top-3 agreement: {result.agreement.top3_agreement:.2f} | "
        f"Shared: {result.agreement.shared_top3}"
    )
