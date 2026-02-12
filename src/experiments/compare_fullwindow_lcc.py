"""Compare monthly interaction graphs with their largest connected component sizes."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Iterable, List

import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Repository paths and imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from utils.graph_utils import find_largest_connected_component  # type: ignore


@dataclass
class FullWindowVsLCCConfig:
    """Configuration payload for the monthly full-vs-LCC comparison."""

    csv_path: str = os.path.join(PROJECT_ROOT, "data", "raw", "brexit_with_text_fraction_1.csv")
    output_dir: str = os.path.join(PROJECT_ROOT, "outputs", "full_vs_lcc")
    timestamp_col: str = "timestamp"
    source_col: str = "user_id"
    target_col: str = "item_id"
    min_interactions: int = 1
    drop_self_loops: bool = True
    deduplicate_edges: bool = True


@dataclass
class WindowConnectivityStats:
    period: pd.Period
    interaction_count: int
    total_nodes: int
    total_edges: int
    lcc_nodes: int
    lcc_edges: int

    def as_dict(self) -> dict[str, float | int | str]:
        node_coverage = float(self.lcc_nodes / self.total_nodes) if self.total_nodes else 0.0
        edge_coverage = float(self.lcc_edges / self.total_edges) if self.total_edges else 0.0
        interactions_per_edge = (
            float(self.interaction_count / self.total_edges) if self.total_edges else 0.0
        )
        isolated_nodes = self.total_nodes - self.lcc_nodes
        return {
            "window_label": self.period.strftime("%Y-%m"),
            "window_start": self.period.to_timestamp(),
            "interaction_count": self.interaction_count,
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "lcc_nodes": self.lcc_nodes,
            "lcc_edges": self.lcc_edges,
            "node_coverage": node_coverage,
            "edge_coverage": edge_coverage,
            "isolated_nodes": isolated_nodes,
            "interactions_per_edge": interactions_per_edge,
        }


def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")


def _load_interactions(cfg: FullWindowVsLCCConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.csv_path)
    _validate_columns(df, [cfg.timestamp_col, cfg.source_col, cfg.target_col])

    df = df.dropna(subset=[cfg.timestamp_col, cfg.source_col, cfg.target_col])
    df[cfg.timestamp_col] = pd.to_numeric(df[cfg.timestamp_col], errors="coerce")
    df = df.dropna(subset=[cfg.timestamp_col])

    df[cfg.source_col] = df[cfg.source_col].astype(int)
    df[cfg.target_col] = df[cfg.target_col].astype(int)
    df[cfg.timestamp_col] = df[cfg.timestamp_col].astype(int)

    df["timestamp_dt"] = pd.to_datetime(df[cfg.timestamp_col], unit="s", utc=True).dt.tz_localize(None)
    df["month"] = df["timestamp_dt"].dt.to_period("M")
    df = df.sort_values("timestamp_dt")
    return df


def _prepare_edge_index(
    month_df: pd.DataFrame, cfg: FullWindowVsLCCConfig
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    if month_df.empty:
        empty_edges = torch.empty((2, 0), dtype=torch.long)
        empty_attr = torch.empty((0,), dtype=torch.float32)
        return empty_edges, empty_attr, 0, 0, 0

    src_values = month_df[cfg.source_col].astype(int).to_numpy()
    dst_values = month_df[cfg.target_col].astype(int).to_numpy()
    node_ids = sorted(set(src_values.tolist()) | set(dst_values.tolist()))
    node_mapping = {node_id: idx for idx, node_id in enumerate(node_ids)}

    if not node_ids:
        empty_edges = torch.empty((2, 0), dtype=torch.long)
        empty_attr = torch.empty((0,), dtype=torch.float32)
        return empty_edges, empty_attr, 0, 0, 0

    dedup_edges: List[tuple[int, int]] = []
    unique_edges = set()

    for raw_u, raw_v in zip(src_values, dst_values):
        u = node_mapping[raw_u]
        v = node_mapping[raw_v]
        if cfg.drop_self_loops and u == v:
            continue
        if u > v:
            u, v = v, u
        if cfg.deduplicate_edges:
            if (u, v) in unique_edges:
                continue
            unique_edges.add((u, v))
        dedup_edges.append((u, v))

    if not dedup_edges:
        empty_edges = torch.empty((2, 0), dtype=torch.long)
        empty_attr = torch.empty((0,), dtype=torch.float32)
        num_nodes = len(node_ids)
        return empty_edges, empty_attr, num_nodes, len(node_ids), 0

    edge_index = torch.tensor(dedup_edges, dtype=torch.long).t().contiguous()
    edge_attr = torch.ones(edge_index.size(1), dtype=torch.float32)
    num_nodes = len(node_ids)
    total_nodes = len(node_ids)
    total_edges = edge_index.size(1)
    return edge_index, edge_attr, num_nodes, total_nodes, total_edges


def _compute_window_stats(
    period: pd.Period, month_df: pd.DataFrame, cfg: FullWindowVsLCCConfig
) -> WindowConnectivityStats:
    interaction_count = int(month_df.shape[0])
    edge_index, edge_attr, num_nodes, total_nodes, total_edges = _prepare_edge_index(month_df, cfg)

    if total_nodes == 0 or total_edges == 0:
        return WindowConnectivityStats(period, interaction_count, total_nodes, total_edges, 0, 0)

    comp_edge_index, _, _, comp_size = find_largest_connected_component(edge_index, edge_attr, num_nodes)
    lcc_edges = int(comp_edge_index.size(1)) if comp_edge_index.numel() else 0
    return WindowConnectivityStats(period, interaction_count, total_nodes, total_edges, comp_size, lcc_edges)


def _plot_counts(df: pd.DataFrame, cfg: FullWindowVsLCCConfig) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not available; skipping plot generation.")
        return

    if df.empty:
        return

    x_values = pd.to_datetime(df["window_label"], format="%Y-%m", errors="coerce")
    if x_values.isna().any():
        x_values = pd.to_datetime(df["window_start"], errors="coerce")

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

    axes[0].plot(x_values, df["total_nodes"], marker="o", label="Full window")
    axes[0].plot(x_values, df["lcc_nodes"], marker="s", label="Largest component")
    axes[0].set_ylabel("Nodes")
    axes[0].set_title("Monthly node coverage")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend()

    axes[1].plot(x_values, df["total_edges"], marker="o", label="Full window")
    axes[1].plot(x_values, df["lcc_edges"], marker="s", label="Largest component")
    axes[1].set_ylabel("Edges")
    axes[1].set_xlabel("Window")
    axes[1].set_title("Monthly edge coverage")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    os.makedirs(cfg.output_dir, exist_ok=True)
    plot_path = os.path.join(cfg.output_dir, "full_vs_lcc_counts.png")
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)


def run_full_vs_lcc(cfg: FullWindowVsLCCConfig) -> pd.DataFrame:
    df = _load_interactions(cfg)
    stats: List[WindowConnectivityStats] = []

    for period, month_df in df.groupby("month"):
        if len(month_df) < cfg.min_interactions:
            continue
        stats.append(_compute_window_stats(period, month_df, cfg))

    result_df = pd.DataFrame([stat.as_dict() for stat in stats])
    result_df = result_df.sort_values("window_start") if not result_df.empty else result_df

    if not result_df.empty:
        os.makedirs(cfg.output_dir, exist_ok=True)
        csv_path = os.path.join(cfg.output_dir, "full_vs_lcc_counts.csv")
        result_df.to_csv(csv_path, index=False)
        _plot_counts(result_df, cfg)

    return result_df


def main() -> None:
    cfg = FullWindowVsLCCConfig()
    result_df = run_full_vs_lcc(cfg)
    if result_df.empty:
        print("No windows processed; check configuration and input data.")
        return

    print(result_df.head())
    print(
        f"\nProcessed {len(result_df)} monthly windows. "
        f"Results saved to {cfg.output_dir}."
    )


if __name__ == "__main__":
    main()
