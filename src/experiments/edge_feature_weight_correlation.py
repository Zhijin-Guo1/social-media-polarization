"""Examine how continuous edge weights correlate with linguistic features."""

from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graph_construction.dataloader import BrexitTemporalDataLoader  # type: ignore
from linguistic_analysis.scalar_claims import (  # type: ignore
    compute_scalar_metrics,
    scalar_lexicon,
)
from linguistic_analysis.toxicity import (  # type: ignore
    ToxicityModelNotAvailable,
    score_texts,
)
from linguistic_analysis.perplexity import (  # type: ignore
    PerplexityModelNotAvailable,
    compute_perplexity_window,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "edge_weight_linguistic_correlation"


@dataclass
class ExperimentConfig:
    csv_path: Path = PROJECT_ROOT / "data" / "raw" / "brexit_with_text_fraction_1.csv"
    llama_config: Path = PROJECT_ROOT / "configs" / "llama_config.json"
    adapter_path: Path = PROJECT_ROOT / "models" / "pretrained_adapters" / "lora"
    text_features_path: Path = PROJECT_ROOT / "data" / "processed" / "precomputed_embeddings.pkl"
    output_dir: Path = DEFAULT_OUTPUT_DIR
    sample_size: int = 10000
    random_seed: int = 7


def build_dataloader(cfg: ExperimentConfig) -> BrexitTemporalDataLoader:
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


def collect_edge_rows(loader: BrexitTemporalDataLoader) -> List[dict]:
    rows: List[dict] = []
    for window_idx, window in enumerate(loader.windows):
        labels: torch.Tensor | None = window.get("train_labels")
        texts: Sequence[str] | None = window.get("train_text")
        period = window.get("train_period", [])
        if labels is None or texts is None or labels.numel() == 0:
            continue
        if len(texts) != labels.numel():
            raise RuntimeError(
                f"Mismatch between weights ({labels.numel()}) and texts ({len(texts)}) in window {window_idx}."
            )

        weights = labels.detach().cpu().float().numpy()
        label_str = "-".join(str(p) for p in period) if period else f"window_{window_idx:02d}"
        for weight, text in zip(weights, texts):
            if not isinstance(text, str):
                continue
            rows.append(
                {
                    "window_index": window_idx,
                    "window_label": label_str,
                    "weight": float(weight),
                    "text": text.strip(),
                }
            )
    return rows


def sample_edges(rows: Sequence[dict], sample_size: int, seed: int) -> List[dict]:
    if len(rows) <= sample_size:
        return list(rows)
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    selected = indices[:sample_size]
    return [rows[i] for i in selected]


def compute_toxicity(texts: Sequence[str]) -> np.ndarray:
    try:
        return score_texts(texts, batch_size=32, show_progress=True)
    except ToxicityModelNotAvailable as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "Toxicity model unavailable. Install transformers and ensure the Unitary toxic-bert model is accessible."
        ) from exc


def compute_scalar_intensity(texts: Sequence[str]) -> np.ndarray:
    intensities = np.zeros(len(texts), dtype=np.float32)
    for idx, text in enumerate(texts):
        metrics = compute_scalar_metrics(text, lexicon=scalar_lexicon)
        intensities[idx] = float(metrics.get("max_intensity", 0.0))
    return intensities


def compute_perplexity_scores(texts: Sequence[str], cache_dir: Path) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "perplexity_scores.csv"
    try:
        summary, df = compute_perplexity_window(
            texts,
            extreme_percentile=90.0,
            cache_path=str(cache_path),
            force_recompute=False,
            return_scores=True,
        )
    except PerplexityModelNotAvailable as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "Perplexity model unavailable. Install transformers and ensure GPT-2 weights are accessible."
        ) from exc

    scores = np.full(len(texts), np.nan, dtype=np.float32)
    if df.empty:
        return scores

    df = df.dropna(subset=["text", "perplexity"])
    mapping = {str(text): float(perp) for text, perp in zip(df["text"], df["perplexity"])}

    for idx, text in enumerate(texts):
        if isinstance(text, str):
            key = text.strip()
            if key in mapping:
                scores[idx] = mapping[key]
    return scores


def summarise_correlations(df: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    # Toxicity vs signed weight
    sub = df[["toxicity", "weight"]].dropna()
    if len(sub) > 2:
        pearson = sub.corr(method="pearson").iloc[0, 1]
        spearman = sub.corr(method="spearman").iloc[0, 1]
        summaries.append(
            {
                "feature": "toxicity",
                "target": "weight",
                "pearson_r": float(pearson),
                "spearman_r": float(spearman),
                "n": int(len(sub)),
            }
        )

    # Scalar intensity vs absolute weight
    sub = df[["scalar_intensity", "abs_weight"]].dropna()
    if len(sub) > 2:
        pearson = sub.corr(method="pearson").iloc[0, 1]
        spearman = sub.corr(method="spearman").iloc[0, 1]
        summaries.append(
            {
                "feature": "scalar_intensity",
                "target": "abs_weight",
                "pearson_r": float(pearson),
                "spearman_r": float(spearman),
                "n": int(len(sub)),
            }
        )

    # Perplexity vs absolute weight
    sub = df[["perplexity", "abs_weight"]].dropna()
    if len(sub) > 2:
        pearson = sub.corr(method="pearson").iloc[0, 1]
        spearman = sub.corr(method="spearman").iloc[0, 1]
        summaries.append(
            {
                "feature": "perplexity",
                "target": "abs_weight",
                "pearson_r": float(pearson),
                "spearman_r": float(spearman),
                "n": int(len(sub)),
            }
        )

    # Perplexity vs signed weight
    sub = df[["perplexity", "weight"]].dropna()
    if len(sub) > 2:
        pearson = sub.corr(method="pearson").iloc[0, 1]
        spearman = sub.corr(method="spearman").iloc[0, 1]
        summaries.append(
            {
                "feature": "perplexity",
                "target": "weight",
                "pearson_r": float(pearson),
                "spearman_r": float(spearman),
                "n": int(len(sub)),
            }
        )

    return pd.DataFrame(summaries)


def create_scatter_plots(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    tox_df = df.dropna(subset=["toxicity", "weight"])
    if not tox_df.empty:
        plt.figure(figsize=(7, 5))
        plt.scatter(tox_df["toxicity"], tox_df["weight"], alpha=0.4, edgecolor="none")
        plt.xlabel("Toxicity score")
        plt.ylabel("Edge weight")
        plt.title("Edge weight vs toxicity")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "toxicity_vs_weight.png", dpi=300)
        plt.close()

    scalar_df = df.dropna(subset=["scalar_intensity", "abs_weight"])
    if not scalar_df.empty:
        plt.figure(figsize=(7, 5))
        plt.scatter(scalar_df["scalar_intensity"], scalar_df["abs_weight"], alpha=0.4, edgecolor="none")
        plt.xlabel("Scalar intensity (max)")
        plt.ylabel("|Edge weight|")
        plt.title("Edge weight magnitude vs scalar intensity")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "scalar_intensity_vs_abs_weight.png", dpi=300)
        plt.close()

    perp_df = df.dropna(subset=["perplexity", "abs_weight"])
    if not perp_df.empty:
        plt.figure(figsize=(7, 5))
        plt.scatter(perp_df["perplexity"], perp_df["abs_weight"], alpha=0.4, edgecolor="none")
        plt.xlabel("Perplexity")
        plt.ylabel("|Edge weight|")
        plt.title("Edge weight magnitude vs perplexity")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "perplexity_vs_abs_weight.png", dpi=300)
        plt.close()

    perp_signed_df = df.dropna(subset=["perplexity", "weight"])
    if not perp_signed_df.empty:
        plt.figure(figsize=(7, 5))
        plt.scatter(perp_signed_df["perplexity"], perp_signed_df["weight"], alpha=0.4, edgecolor="none")
        plt.xlabel("Perplexity")
        plt.ylabel("Edge weight")
        plt.title("Edge weight vs perplexity")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "perplexity_vs_weight.png", dpi=300)
        plt.close()


def run(cfg: ExperimentConfig) -> pd.DataFrame:
    loader = build_dataloader(cfg)
    all_rows = collect_edge_rows(loader)
    sampled = sample_edges(all_rows, cfg.sample_size, cfg.random_seed)

    texts = [row["text"] for row in sampled]
    toxicity_scores = compute_toxicity(texts)
    scalar_scores = compute_scalar_intensity(texts)
    perplexity_scores = compute_perplexity_scores(texts, cfg.output_dir / "perplexity_cache")

    df = pd.DataFrame(sampled)
    df["toxicity"] = toxicity_scores
    df["scalar_intensity"] = scalar_scores
    df["abs_weight"] = df["weight"].abs()
    df["perplexity"] = perplexity_scores

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.output_dir / "edge_feature_sample.csv", index=False)

    summary = summarise_correlations(df)
    summary.to_csv(cfg.output_dir / "correlation_summary.csv", index=False)

    create_scatter_plots(df, cfg.output_dir)
    return summary


def main() -> None:
    cfg = ExperimentConfig()
    summary = run(cfg)
    if summary.empty:
        print("No valid samples for correlation analysis.")
    else:
        print(summary)


if __name__ == "__main__":
    main()
