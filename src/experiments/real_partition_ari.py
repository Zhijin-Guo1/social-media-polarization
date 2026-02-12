"""Compute pairwise ARI between Eigen-Sign, Frustration, and SPONGE on real windows."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

# ---------------------------------------------------------------------------
# Repo imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from graph_construction.dataloader import BrexitTemporalDataLoader  # type: ignore
from utils.graph_utils import (  # type: ignore
    compute_eigensign,
    compute_frustration_index,
    find_largest_connected_component,
    get_largest_component_signed_laplacian_partition,
)


@dataclass
class RealPartitionARIConfig:
    csv_path: str = os.path.join(PROJECT_ROOT, "data", "raw", "brexit_with_text_fraction_1.csv")
    llama_config: str = os.path.join(PROJECT_ROOT, "configs", "llama_config.json")
    adapter_path: str = os.path.join(PROJECT_ROOT, "models", "pretrained_adapters", "lora")
    text_features_path: str = os.path.join(PROJECT_ROOT, "data", "processed", "precomputed_embeddings.pkl")
    train_window: int = 1
    start_window: int = 20
    output_dir: str = os.path.join(PROJECT_ROOT, "outputs", "real_partition_ari")


def compute_partitions(edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int):
    comp_ei, comp_attr, _, comp_size = find_largest_connected_component(edge_index, edge_attr, num_nodes)
    if comp_size < 2:
        empty = torch.zeros(comp_size)
        return empty, empty, empty, comp_size

    _, eig_partition = compute_eigensign(comp_ei, comp_attr, comp_size)
    fr_full, lcc_ids, *_ = compute_frustration_index(comp_ei, comp_attr, comp_size)
    sponge_full, *_ = get_largest_component_signed_laplacian_partition(comp_ei, comp_attr, comp_size)
    fr_partition = fr_full[lcc_ids]
    return eig_partition, fr_partition, sponge_full, comp_size


def run_real_partition_ari(cfg: RealPartitionARIConfig) -> pd.DataFrame:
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
        if edge_index is None or edge_attr is None or num_nodes < 2:
            continue

        eig, fr, sponge, comp_size = compute_partitions(edge_index, edge_attr, num_nodes)
        if comp_size < 2:
            continue

        rows.append(
            {
                "window_index": idx,
                "window_label": "-".join(str(p) for p in window.get("train_period", [])),
                "ari_eigen_frustration": adjusted_rand_score(eig.cpu().numpy(), fr.cpu().numpy()),
                "ari_eigen_sponge": adjusted_rand_score(eig.cpu().numpy(), sponge.cpu().numpy()),
                "ari_frustration_sponge": adjusted_rand_score(fr.cpu().numpy(), sponge.cpu().numpy()),
            }
        )

    df = pd.DataFrame(rows)
    os.makedirs(cfg.output_dir, exist_ok=True)
    csv_path = os.path.join(cfg.output_dir, "real_partition_ari.csv")
    df.to_csv(csv_path, index=False)

    if not df.empty:
        plot_df = df.copy()
        try:
            plot_df["window_time"] = pd.to_datetime(plot_df["window_label"], format="%Y-%m")
        except ValueError:
            plot_df["window_time"] = plot_df["window_label"]

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(plot_df["window_time"], plot_df["ari_eigen_frustration"], marker="o", label="Eigen vs Frustration")
        ax.plot(plot_df["window_time"], plot_df["ari_eigen_sponge"], marker="s", label="Eigen vs SPONGE")
        ax.plot(plot_df["window_time"], plot_df["ari_frustration_sponge"], marker="^", label="Frustration vs SPONGE")
        ax.set_xlabel("Window (time)")
        ax.set_ylabel("Adjusted Rand Index")
        ax.set_title("Partition agreement over time (real data)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(os.path.join(cfg.output_dir, "real_partition_ari.png"), dpi=300)
        plt.close(fig)

    return df


def main() -> None:
    cfg = RealPartitionARIConfig()
    df = run_real_partition_ari(cfg)
    print(df.head())
    print(f"\nSaved {len(df)} windows to {cfg.output_dir}/real_partition_ari.csv")


if __name__ == "__main__":
    main()
