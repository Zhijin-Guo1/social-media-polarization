"""Analyze partition agreement vs theoretical polarization on signed SBMs or BA graphs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from graph_construction.sbm_comparison import generate_ssbm
from graph_construction.signed_ba_grid import generate_signed_ba
from utils.graph_utils import (
    compute_eigensign,
    compute_frustration_index,
    find_largest_connected_component,
)


@dataclass
class ARIExperimentConfig:
    """Configuration for ARI sweeps on synthetic signed networks."""

    model: str = "sbm"
    num_nodes: int = 110
    edge_probability: float = 0.03  # SBM density
    m_attach: int = 2  # BA attachment parameter (legacy)
    m_attach_list: List[int] | None = None
    eta_values: List[float] = None
    noise_values: List[float] = None
    seeds: List[int] = None
    output_dir: str = os.path.join("outputs", "ari_experiments")

    def __post_init__(self) -> None:
        if self.seeds is None:
            self.seeds = [42]
        if self.model == "sbm":
            if self.eta_values is None:
                self.eta_values = np.linspace(0.0, 0.45, 10).tolist()
        else:
            if self.noise_values is None:
                self.noise_values = np.linspace(0.0, 0.45, 10).tolist()
            if self.m_attach_list is None:
                self.m_attach_list = [self.m_attach]


class PartitionARIExperiment:
    """Simulate SBMs and record ARI between polarization partitions."""

    def __init__(self, config: ARIExperimentConfig) -> None:
        self.config = config
        if self.config.model == "sbm":
            suffix = f"sbm_density_{self.config.edge_probability:.3f}".replace(".", "p")
        else:
            m_suffix = "_".join(str(m) for m in self.config.m_attach_list)
            suffix = f"ba_m{m_suffix}".replace(".", "p")
        self.output_dir = os.path.join(self.config.output_dir, suffix)
        os.makedirs(self.output_dir, exist_ok=True)

    def _compute_partitions(
        self, edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        comp_ei, comp_eattr, lcc_nodes, comp_size = find_largest_connected_component(
            edge_index, edge_attr, num_nodes
        )
        if comp_size < 2:
            empty = torch.zeros(comp_size)
            return empty, empty

        eig_score, eig_partition = compute_eigensign(comp_ei, comp_eattr, comp_size)
        fr_full, lcc_ids, *_ = compute_frustration_index(
            comp_ei,
            comp_eattr,
            comp_size,
            n_restarts=20,
            max_iters=500,
        )
        fr_partition = fr_full[lcc_ids]
        return eig_partition, fr_partition

    def run(self) -> pd.DataFrame:
        rows = []
        if self.config.model == "sbm":
            for eta in self.config.eta_values:
                theoretical = 1 - 2 * eta
                for seed in self.config.seeds:
                    edge_index, edge_attr, _ = generate_ssbm(
                        num_nodes=self.config.num_nodes,
                        p=self.config.edge_probability,
                        eta=eta,
                        seed=seed,
                    )
                    eig, fr = self._compute_partitions(
                        edge_index, edge_attr, self.config.num_nodes
                    )

                    eig_np = eig.cpu().numpy()
                    fr_np = fr.cpu().numpy()

                    rows.append(
                        {
                            "model": "sbm",
                            "noise_level": eta,
                            "polarization_theoretical": theoretical,
                            "seed": seed,
                            "ari_eigen_frustration": adjusted_rand_score(eig_np, fr_np),
                        }
                    )
        else:
            for m_attach in self.config.m_attach_list:
                for noise in self.config.noise_values:
                    theoretical = 1 - 2 * noise
                    for seed in self.config.seeds:
                        edge_index, edge_attr, _ = generate_signed_ba(
                            num_nodes=self.config.num_nodes,
                            m_attach=m_attach,
                            frac_positive=0.5,
                            mu_pos=1.0,
                            sigma_pos=0.3,
                            mu_neg=-1.0,
                            sigma_neg=0.3,
                            noise_flip=noise,
                            seed=seed,
                        )
                        eig, fr = self._compute_partitions(
                            edge_index, edge_attr, self.config.num_nodes
                        )

                        eig_np = eig.cpu().numpy()
                        fr_np = fr.cpu().numpy()

                        rows.append(
                            {
                                "model": "ba",
                                "m_attach": m_attach,
                                "noise_level": noise,
                                "polarization_theoretical": theoretical,
                                "seed": seed,
                                "ari_eigen_frustration": adjusted_rand_score(eig_np, fr_np),
                            }
                        )

        df = pd.DataFrame(rows)
        csv_path = os.path.join(self.output_dir, "ari_results.csv")
        df.to_csv(csv_path, index=False)
        return df

    def plot_sbm(self, df: pd.DataFrame) -> None:
        grouped = df.groupby("polarization_theoretical").mean(numeric_only=True).reset_index()

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            grouped["polarization_theoretical"],
            grouped["ari_eigen_frustration"],
            marker="o",
            label="Eigen vs Frustration",
        )
        ax.set_xlabel("Theoretical polarization level (1 - 2η)")
        ax.set_ylabel("Adjusted Rand Index")
        ax.set_title("SBM: Eigen vs Frustration")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(self.output_dir, "ari_vs_polarization_sbm.png"),
            dpi=300,
        )
        plt.close(fig)

    def plot_ba(self, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for m_attach, group in df.groupby("m_attach"):
            grouped = (
                group.groupby("polarization_theoretical")
                .mean(numeric_only=True)
                .reset_index()
            )
            ax.plot(
                grouped["polarization_theoretical"],
                grouped["ari_eigen_frustration"],
                marker="o",
                label=f"m_attach={m_attach}",
            )

        ax.set_xlabel("Theoretical polarization level (1 - 2 noise)")
        ax.set_ylabel("Adjusted Rand Index")
        ax.set_title("Signed BA: Eigen vs Frustration")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(self.output_dir, "ari_vs_polarization_ba.png"),
            dpi=300,
        )
        plt.close(fig)


def parse_args() -> Tuple[ARIExperimentConfig, ARIExperimentConfig]:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute ARI curves for Eigen vs Frustration on signed SBM and BA graphs"
    )
    parser.add_argument(
        "--num_nodes",
        type=int,
        default=110,
        help="Number of nodes in the SBM (default: 110)",
    )
    parser.add_argument(
        "--sbm_edge_probability",
        type=float,
        default=0.2,
        help="Edge probability for the SBM experiment (default: 0.2)",
    )
    parser.add_argument(
        "--sbm_eta_points",
        type=int,
        default=10,
        help="Number of eta samples between 0 and 0.45 for SBM (default: 10)",
    )
    parser.add_argument(
        "--ba_m_attach",
        type=str,
        default="2,4,6",
        help="Comma-separated BA attachment values (default: 2,4,6)",
    )
    parser.add_argument(
        "--ba_noise_points",
        type=int,
        default=10,
        help="Number of noise samples between 0 and 0.45 for BA (default: 10)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=None,
        help="Random seeds to use (default: [42])",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join("outputs", "ari_experiments"),
        help="Base directory for outputs",
    )
    args = parser.parse_args()

    eta_values = np.linspace(0.0, 0.45, args.sbm_eta_points).tolist()
    noise_values = np.linspace(0.0, 0.45, args.ba_noise_points).tolist()
    m_attach_list = [int(x.strip()) for x in args.ba_m_attach.split(",") if x.strip()]

    sbm_config = ARIExperimentConfig(
        model="sbm",
        num_nodes=args.num_nodes,
        edge_probability=args.sbm_edge_probability,
        eta_values=eta_values,
        seeds=args.seeds,
        output_dir=args.output_dir,
    )

    ba_config = ARIExperimentConfig(
        model="ba",
        num_nodes=args.num_nodes,
        m_attach_list=m_attach_list,
        noise_values=noise_values,
        seeds=args.seeds,
        output_dir=args.output_dir,
    )

    return sbm_config, ba_config


def main() -> None:
    sbm_config, ba_config = parse_args()

    sbm_experiment = PartitionARIExperiment(sbm_config)
    sbm_df = sbm_experiment.run()
    sbm_experiment.plot_sbm(sbm_df)

    ba_experiment = PartitionARIExperiment(ba_config)
    ba_df = ba_experiment.run()
    ba_experiment.plot_ba(ba_df)


if __name__ == "__main__":
    main()
