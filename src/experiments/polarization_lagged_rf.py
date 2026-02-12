"""Lagged Random Forest experiment: language features predicting future polarization."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
from sklearn.metrics import mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "lagged_polarization_rf"

import sys
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graph_construction.dataloader import BrexitTemporalDataLoader  # type: ignore
from linguistic_analysis.scalar_claims import (  # type: ignore
    compute_scalar_window,
    scalar_lexicon,
)
from linguistic_analysis.toxicity import (  # type: ignore
    ToxicityModelNotAvailable,
    compute_toxicity_window,
)
from linguistic_analysis.perplexity import (  # type: ignore
    PerplexityModelNotAvailable,
    compute_perplexity_window,
)
from linguistic_analysis.run_analysis_with_models import (  # type: ignore
    compute_polarization_eigensign_normalized,
    compute_polarization_frustration,
)


@dataclass
class LaggedRFConfig:
    csv_path: Path = PROJECT_ROOT / "data" / "raw" / "brexit_with_text_fraction_1.csv"
    llama_config: Path = PROJECT_ROOT / "configs" / "llama_config.json"
    adapter_path: Path = PROJECT_ROOT / "models" / "pretrained_adapters" / "lora"
    text_features_path: Path = PROJECT_ROOT / "data" / "processed" / "precomputed_embeddings.pkl"
    output_dir: Path = DEFAULT_OUTPUT_DIR
    random_seed: int = 42
    train_fraction: float = 0.8
    polarization_metric: str = "eigensign"  # options: eigensign, frustration


def build_dataloader(cfg: LaggedRFConfig) -> BrexitTemporalDataLoader:
    with open(cfg.llama_config, "r") as fh:
        llama_cfg = json.load(fh)["lora"]

    loader = BrexitTemporalDataLoader(
        csv_path=str(cfg.csv_path),
        adapter_path=str(cfg.adapter_path),
        llama_prompt_template=llama_cfg["prompt_template"],
        llama_verbalizer_map=llama_cfg["label_to_word"],
        llama_device=None,
        text_features_path=str(cfg.text_features_path),
        train_window=1,
        val_window=0,
        test_window=0,
        use_features=False,
        embed_dim=32,
        random_state=cfg.random_seed,
        start_window=20,
    )
    loader.process()
    return loader


def _unique_texts(texts: Sequence[str]) -> List[str]:
    seen = set()
    deduped: List[str] = []
    for text in texts:
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        deduped.append(stripped)
    return deduped


def _select_edge_attributes(window: Dict[str, object], weight_type: str) -> torch.Tensor | None:
    if weight_type == "continuous":
        return window.get("train_labels")

    discrete_attr = window.get("train_discrete_labels")
    if discrete_attr is None:
        return None

    mapped = discrete_attr.clone().to(torch.float32)
    mapped = torch.where(discrete_attr == 0, torch.tensor(-1.0, dtype=torch.float32), mapped)
    mapped = torch.where(discrete_attr == 1, torch.tensor(0.0, dtype=torch.float32), mapped)
    mapped = torch.where(discrete_attr == 2, torch.tensor(1.0, dtype=torch.float32), mapped)
    return mapped


def compute_monthly_features(
    loader: BrexitTemporalDataLoader,
    cfg: LaggedRFConfig,
    weight_type: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    perplexity_cache_dir = cfg.output_dir / weight_type / "perplexity_cache"
    perplexity_cache_dir.mkdir(parents=True, exist_ok=True)

    for idx, window in enumerate(loader.windows):
        period = window.get("train_period", [])
        if not period:
            continue
        month_label = "-".join(str(p) for p in period)
        try:
            month_dt = pd.Period(month_label, freq="M").to_timestamp()
        except Exception:
            month_dt = pd.Timestamp(idx)

        graph = window.get("graph")
        edge_index = window.get("train_edges")
        edge_attr = _select_edge_attributes(window, weight_type)
        if graph is None or edge_index is None or edge_attr is None:
            continue
        num_nodes = int(getattr(graph, "num_nodes", 0))
        if num_nodes <= 1 or edge_index.numel() == 0:
            continue

        if cfg.polarization_metric == "eigensign":
            polarization = float(
                compute_polarization_eigensign_normalized(edge_index, edge_attr, num_nodes)
            )
        elif cfg.polarization_metric == "frustration":
            raw_frustration = float(
                compute_polarization_frustration(edge_index, edge_attr, num_nodes)
            )
            polarization = float(np.clip(1.0 - 2.0 * raw_frustration, 0.0, 1.0))
        else:
            raise ValueError(
                "Unsupported polarization metric: "
                f"{cfg.polarization_metric}. Choose 'eigensign' or 'frustration'."
            )

        texts = _unique_texts(window.get("train_text", []))

        try:
            toxicity_summary = compute_toxicity_window(
                texts,
                extreme_threshold=0.9,
                batch_size=32,
                show_progress=False,
            )
            toxicity_extreme = float(toxicity_summary.extreme_proportion)
        except ToxicityModelNotAvailable:
            toxicity_extreme = float("nan")

        scalar_stats = compute_scalar_window(texts, lexicon=scalar_lexicon)
        extreme_posts = float(scalar_stats.get("count_extreme_posts", 0.0) or 0.0)
        total_posts = float(len(texts)) if texts else 0.0
        scalar_extreme = extreme_posts / total_posts if total_posts > 0 else 0.0

        cache_path = perplexity_cache_dir / f"window_{idx:03d}.csv"
        try:
            perplexity_summary, df_scores = compute_perplexity_window(
                texts,
                extreme_percentile=90.0,
                cache_path=str(cache_path),
                force_recompute=False,
                return_scores=True,
            )
            if df_scores.empty:
                perplexity_mean = float("nan")
            else:
                perplexity_mean = float(df_scores["perplexity"].mean())
        except PerplexityModelNotAvailable:
            perplexity_mean = float("nan")

        rows.append(
            {
                "month": month_dt,
                "month_label": month_label,
                "polarization": polarization,
                "toxicity_extreme": toxicity_extreme,
                "scalar_extreme": scalar_extreme,
                "perplexity_mean": perplexity_mean,
            }
        )

    df = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
    return df


def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lag_polarization"] = df["polarization"].shift(1)
    df["toxicity_extreme_prev"] = df["toxicity_extreme"].shift(1)
    df["scalar_extreme_prev"] = df["scalar_extreme"].shift(1)
    df["perplexity_mean_prev"] = df["perplexity_mean"].shift(1)
    df = df.dropna().reset_index(drop=True)
    return df


def train_random_forest_models(df: pd.DataFrame, cfg: LaggedRFConfig) -> Dict[str, object]:
    feature_cols_aug = [
        "lag_polarization",
        "toxicity_extreme_prev",
        "scalar_extreme_prev",
        "perplexity_mean_prev",
    ]
    feature_cols_baseline = ["lag_polarization"]

    X_aug = df[feature_cols_aug].to_numpy(dtype=np.float32)
    X_base = df[feature_cols_baseline].to_numpy(dtype=np.float32)
    y = df["polarization"].to_numpy(dtype=np.float32)

    n_samples = len(df)
    if n_samples < 5:
        raise RuntimeError("Not enough samples for training. Need at least 5 months after lagging.")

    split_idx = int(n_samples * cfg.train_fraction)
    if split_idx <= 1 or split_idx >= n_samples:
        split_idx = max(n_samples - 2, 1)

    X_base_train, X_base_test = X_base[:split_idx], X_base[split_idx:]
    X_aug_train, X_aug_test = X_aug[:split_idx], X_aug[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    baseline_model = RandomForestRegressor(
        n_estimators=500,
        random_state=cfg.random_seed,
    )
    baseline_model.fit(X_base_train, y_train)
    y_pred_base = baseline_model.predict(X_base_test)
    mse_base = mean_squared_error(y_test, y_pred_base)

    augmented_model = RandomForestRegressor(
        n_estimators=500,
        random_state=cfg.random_seed,
    )
    augmented_model.fit(X_aug_train, y_train)
    y_pred_aug = augmented_model.predict(X_aug_test)
    mse_aug = mean_squared_error(y_test, y_pred_aug)

    improvement = (mse_base - mse_aug) / mse_base if mse_base > 0 else float("nan")

    feature_importances = pd.DataFrame(
        {
            "feature": feature_cols_aug,
            "importance": augmented_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    slope_rows = []
    for idx, feature in enumerate(feature_cols_aug):
        pd_result = partial_dependence(
            augmented_model,
            X_aug_train,
            features=[idx],
            grid_resolution=25,
        )

        if "values" in pd_result:
            grid = pd_result["values"][0]
        elif "grid_values" in pd_result:
            grid = pd_result["grid_values"][0]
        else:
            grid = np.array([])

        if "average" in pd_result:
            averages = pd_result["average"][0]
        elif "averages" in pd_result:
            averages = pd_result["averages"][0]
        else:
            averages = np.array([])

        if len(grid) > 1 and len(grid) == len(averages):
            slope = float(np.polyfit(grid, averages, 1)[0])
        else:
            slope = float("nan")

        slope_rows.append({"feature": feature, "slope": slope})
    slope_df = pd.DataFrame(slope_rows)

    results = {
        "baseline_model": baseline_model,
        "augmented_model": augmented_model,
        "mse_base": mse_base,
        "mse_aug": mse_aug,
        "improvement": improvement,
        "feature_importances": feature_importances,
        "partial_dependence_slopes": slope_df,
        "y_test": y_test,
        "y_pred_base": y_pred_base,
        "y_pred_aug": y_pred_aug,
        "test_months": df["month_label"].iloc[split_idx:].tolist(),
    }
    return results


def save_outputs(
    df_features: pd.DataFrame,
    df_supervised: pd.DataFrame,
    results: Dict[str, object],
    cfg: LaggedRFConfig,
    weight_type: str,
) -> None:
    output_dir = cfg.output_dir / weight_type
    output_dir.mkdir(parents=True, exist_ok=True)

    df_features.to_csv(output_dir / "monthly_features.csv", index=False)
    df_supervised.to_csv(output_dir / "supervised_dataset.csv", index=False)

    results_summary = {
        "mse_baseline": results["mse_base"],
        "mse_augmented": results["mse_aug"],
        "improvement_fraction": results["improvement"],
    }
    with open(output_dir / "summary.json", "w") as fh:
        json.dump(results_summary, fh, indent=2)

    results["feature_importances"].to_csv(output_dir / "feature_importances.csv", index=False)
    results["partial_dependence_slopes"].to_csv(output_dir / "partial_dependence_slopes.csv", index=False)

    comparison_df = pd.DataFrame(
        {
            "month": results["test_months"],
            "y_true": results["y_test"],
            "baseline_pred": results["y_pred_base"],
            "augmented_pred": results["y_pred_aug"],
        }
    )
    comparison_df.to_csv(output_dir / "test_predictions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lagged Random Forest: language leading indicators for polarization",
    )
    parser.add_argument(
        "--polarization_metric",
        type=str,
        default="eigensign",
        choices=["eigensign", "frustration"],
        help="Which polarization score to predict (default: eigensign).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to write experiment outputs (default: outputs/lagged_polarization_rf)",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR / args.polarization_metric
    else:
        output_dir = Path(args.output_dir)

    cfg = LaggedRFConfig(
        polarization_metric=args.polarization_metric,
        output_dir=output_dir,
    )
    loader = build_dataloader(cfg)

    leaderboard_rows: List[Dict[str, object]] = []

    for weight_type in ("continuous", "discrete"):
        df_features = compute_monthly_features(loader, cfg, weight_type)
        if df_features.empty:
            raise RuntimeError(
                f"No monthly features computed for weight type '{weight_type}'."
            )

        df_supervised = build_supervised_dataset(df_features)
        if df_supervised.empty:
            raise RuntimeError(
                f"Lagging removed all samples for weight type '{weight_type}'."
            )

        results = train_random_forest_models(df_supervised, cfg)
        save_outputs(df_features, df_supervised, results, cfg, weight_type)

        leaderboard_rows.extend(
            [
                {
                    "polarization_metric": cfg.polarization_metric,
                    "weight_type": weight_type,
                    "model": "baseline",
                    "features": "P_{t-1}",
                    "mse": results["mse_base"],
                    "improvement_vs_baseline": 0.0,
                },
                {
                    "polarization_metric": cfg.polarization_metric,
                    "weight_type": weight_type,
                    "model": "augmented",
                    "features": "P_{t-1} + language",
                    "mse": results["mse_aug"],
                    "improvement_vs_baseline": results["improvement"],
                },
            ]
        )

        print(f"=== Weight type: {weight_type} ===")
        print("Baseline MSE:", results["mse_base"])
        print("Augmented MSE:", results["mse_aug"])
        print("Improvement fraction:", results["improvement"])
        print("Feature importances:")
        print(results["feature_importances"])
        print("Partial dependence slopes:")
        print(results["partial_dependence_slopes"])

    leaderboard_df = pd.DataFrame(leaderboard_rows)
    leaderboard_path = cfg.output_dir / "leaderboard.csv"
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_df.to_csv(leaderboard_path, index=False)

    print("Saved leaderboard to", leaderboard_path)


if __name__ == "__main__":
    main()
