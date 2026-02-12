# !/usr/bin/env python3
"""
Compare Eigen-Sign and Frustration polarization on the real Reddit windows.
The script saves a CSV and a line plot (window vs. polarization) for both metrics.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# ------------------------------------------------------------------------------
# Import setup
# ------------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from graph_construction.dataloader import BrexitTemporalDataLoader  # type: ignore
from utils.graph_utils import find_largest_connected_component  # type: ignore

from linguistic_analysis.run_analysis_with_models import (  # type: ignore
    compute_polarization_eigensign_normalized,
    compute_polarization_frustration,
)


@dataclass
class PolarizationComparisonConfig:
    csv_path: str = os.path.join(PROJECT_ROOT, "data", "raw", "brexit_with_text_fraction_1.csv")
    llama_config: str = os.path.join(PROJECT_ROOT, "configs", "llama_config.json")
    adapter_path: str = os.path.join(PROJECT_ROOT, "models", "pretrained_adapters", "lora")
    text_features_path: str = os.path.join(PROJECT_ROOT, "data", "processed", "precomputed_embeddings.pkl")
    train_window: int = 1
    start_window: int = 20
    output_dir: str = os.path.join(PROJECT_ROOT, "outputs", "polarization_compare")


def _build_signed_adjacency(edge_index: torch.Tensor, edge_attr: torch.Tensor, size: int) -> np.ndarray:
    """Aggregate signed weights into a symmetric adjacency matrix."""
    accum: dict[Tuple[int, int], float] = {}
    num_edges = edge_index.size(1)
    for idx in range(num_edges):
        u = int(edge_index[0, idx])
        v = int(edge_index[1, idx])
        if u == v:
            continue
        w = float(edge_attr[idx].item())
        key = (u, v) if u < v else (v, u)
        accum[key] = accum.get(key, 0.0) + w

    adj = np.zeros((size, size), dtype=np.float64)
    for (u, v), w in accum.items():
        adj[u, v] = w
        adj[v, u] = w
    return adj


def compute_metric_values(edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int) -> Tuple[float, float]:
    """
    Return normalized (eigensign_polarization, frustration_polarization) for the
    largest connected component following the theoretical 0–1 scaling.
    """
    comp_ei, comp_attr, _, comp_size = find_largest_connected_component(edge_index, edge_attr, num_nodes)
    if comp_size < 2 or comp_ei is None or comp_ei.numel() == 0:
        return 0.0, 0.0

    eig_polar = compute_polarization_eigensign_normalized(comp_ei, comp_attr, comp_size)
    fr_raw = compute_polarization_frustration(comp_ei, comp_attr, comp_size)
    fr_polar = float(np.clip(1.0 - 2.0 * fr_raw, 0.0, 1.0))

    return eig_polar, fr_polar


def run_polarization_compare(cfg: PolarizationComparisonConfig) -> pd.DataFrame:
    with open(cfg.llama_config, "r") as fh:
        llama_cfg = json.load(fh)["lora"]

    loader = BrexitTemporalDataLoader(
        csv_path=cfg.csv_path,
        adapter_path=cfg.adapter_path,
        llama_prompt_template=llama_cfg["prompt_template"],
        llama_verbalizer_map=llama_cfg["label_to_word"],
        llama_device=None,
        text_features_path=cfg.text_features_path,
        train_window=cfg.train_window,
        val_window=0,
        test_window=0,
        use_features=False,
        embed_dim=32,
        random_state=42,
        start_window=cfg.start_window,
    )
    loader.process()

    rows: List[dict] = []
    for idx, window in enumerate(loader.windows):
        edge_index = window.get("train_edges")
        edge_attr = window.get("train_labels")
        graph = window.get("graph")
        num_nodes = int(getattr(graph, "num_nodes", 0)) if graph is not None else 0

        if edge_index is None or edge_attr is None or edge_index.numel() == 0 or num_nodes < 2:
            continue

        eig_value, fr_value = compute_metric_values(edge_index, edge_attr, num_nodes)
        rows.append(
            {
                "window_index": idx,
                "window_label": "-".join(str(p) for p in window.get("train_period", [])),
                # Already normalized to [0,1], higher = more polarized
                "polarization_eigensign": eig_value,
                "polarization_frustration": fr_value,
            }
        )

    df = pd.DataFrame(rows).sort_values("window_index")
    os.makedirs(cfg.output_dir, exist_ok=True)
    df.to_csv(os.path.join(cfg.output_dir, "polarization_compare.csv"), index=False)

    if not df.empty:
        plot_df = df.copy()
        try:
            plot_df["window_time"] = pd.to_datetime(plot_df["window_label"], format="%Y-%m")
        except ValueError:
            plot_df["window_time"] = plot_df["window_label"]

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(plot_df["window_time"], plot_df["polarization_eigensign"], marker="o", label="Eigen-Sign (normalized)")
        ax.plot(plot_df["window_time"], plot_df["polarization_frustration"], marker="s", label="Frustration (normalized)")
        ax.set_xlabel("Window (time)")
        ax.set_ylabel("Polarization score (0–1, higher = more polarized)")
        ax.set_title("Eigen-Sign vs Frustration polarization over time")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(os.path.join(cfg.output_dir, "polarization_compare.png"), dpi=300)
        plt.close(fig)

    return df


def main() -> None:
    cfg = PolarizationComparisonConfig()
    df = run_polarization_compare(cfg)
    print(df.head())
    print(df[["window_label", "polarization_eigensign"]])

    print(f"\nSaved {len(df)} windows to {cfg.output_dir}/polarization_compare.csv")


if __name__ == "__main__":
    main()
