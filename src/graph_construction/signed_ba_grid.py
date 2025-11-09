import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to Python path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    # Try relative import first (for PyCharm)
    from ..shared_utils.utils import (
        visualize_signed_graph,
        compute_eigensign,
        compute_frustration_index,
        compute_edge_agreement_for_lcc,
        compute_signed_modularity_for_lcc,
        compute_signed_assortativity_for_lcc,
        compute_weighted_triadic_degree_of_balance,
        find_largest_connected_component,
        compute_graph_polarity_unsigned_alignment_p_n_separation,
        get_largest_component_signed_laplacian_partition, compare_partitions
    )
except ImportError:
    # Fallback to absolute import (for direct script execution)
    from src.utils.graph_utils import (
        visualize_signed_graph,
        compute_eigensign,
        compute_frustration_index,
        compute_edge_agreement_for_lcc,
        compute_signed_modularity_for_lcc,
        compute_signed_assortativity_for_lcc,
        compute_weighted_triadic_degree_of_balance,
        find_largest_connected_component,
        compute_graph_polarity_unsigned_alignment_p_n_separation,
        get_largest_component_signed_laplacian_partition, compare_partitions
    )

def generate_signed_ba(
    num_nodes,
    m_attach=3,
    frac_positive=0.5,
    mu_pos=1.0, sigma_pos=0.3,
    mu_neg=-1.0, sigma_neg=0.3,
    noise_flip=0.05,
    seed=42
):
    """
    Generate a signed Barabási–Albert (BA) graph with continuous weights.

    1) Create an undirected BA backbone: each new node attaches to m_attach existing nodes.
    2) Assign each node label +1 or -1 (frac_positive fraction are +1, rest are -1).
    3) For each BA edge (u,v):
         if comm(u)==comm(v): w ~ N(mu_pos, sigma_pos^2)
         else:              w ~ N(mu_neg, sigma_neg^2)
       Then randomly flip the sign of 'noise_flip' fraction of edges.
    4) Return edge_index (2×2|E|), edge_weight (2|E|), and communities (length=num_nodes).
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1) Build BA backbone
    G_ba = nx.barabasi_albert_graph(num_nodes, m_attach, seed=seed)
    edges = list(G_ba.edges())  # each (u,v), u < v

    # 2) Assign community labels
    #   We choose frac_positive fraction to be +1, rest -1, at random
    communities = torch.full((num_nodes,), -1, dtype=torch.long)
    num_pos = int(frac_positive * num_nodes)
    perm = np.random.permutation(num_nodes)
    communities[perm[:num_pos]] = 1

    # 3) For each edge, draw continuous weight based on community agreement
    edge_src = []
    edge_dst = []
    edge_w  = []

    for (u, v) in edges:
        cu = communities[u].item()
        cv = communities[v].item()
        if cu == cv:
            w = np.random.normal(mu_pos, sigma_pos)
        else:
            w = np.random.normal(mu_neg, sigma_neg)
        edge_src.append(u)
        edge_dst.append(v)
        edge_w.append(w)

    E = len(edges)
    edge_src = np.array(edge_src, dtype=np.int64)
    edge_dst = np.array(edge_dst, dtype=np.int64)
    edge_w   = np.array(edge_w, dtype=np.float32)

    # 4) Flip sign of a fraction of edges
    num_to_flip = int(noise_flip * E)
    flip_idx = np.random.choice(E, size=num_to_flip, replace=False)
    edge_w[flip_idx] = -edge_w[flip_idx]

    # 5) Build symmetric (undirected) edge_index and weights
    src = np.concatenate([edge_src, edge_dst])
    dst = np.concatenate([edge_dst, edge_src])
    wts = np.concatenate([edge_w, edge_w])

    edge_index = torch.from_numpy(np.vstack([src, dst]).astype(np.int64))
    edge_weight = torch.from_numpy(wts.astype(np.float32))

    return edge_index, edge_weight, communities

# -----------------------------------------------------------------------------
# Main grid‐sweep function
# -----------------------------------------------------------------------------
def run_polarization_analysis_ba(
    num_nodes=300,
    m_attach_values=None,
    noise_flip_values=None,
    mu_pos=1.0, sigma_pos=0.3,
    mu_neg=-1.0, sigma_neg=0.3,
    frac_positive=0.5,
    save_dir='polarization_results_ba',
):
    """
    Sweep over m_attach (BA parameter) and noise_flip, generate signed‐BA graphs,
    extract LCC, compute polarization metrics, and save results & plots.

    Args:
      num_nodes         : must be even
      m_attach_values   : list of BA attachment numbers (e.g. [2, 4])
      noise_flip_values : list of noise fractions (e.g. [0.0, 0.1, 0.2])
      mu_pos, sigma_pos : parameters for intra‐community weight normal
      mu_neg, sigma_neg : parameters for inter‐community weight normal
      frac_positive     : fraction of nodes assigned label +1
      save_dir          : output directory
    """
    os.makedirs(save_dir, exist_ok=True)

    # Default parameter grid
    if m_attach_values is None:
        m_attach_values = [2, 4]
    if noise_flip_values is None:
        noise_flip_values = [0.0, 0.1, 0.2]

    columns = [
        'm_attach', 'noise_flip', 'polarization_level',
        'num_nodes', 'num_edges', 'lcc_size', 'lcc_edges',
        'largest_polarity_score',
        'frustration_index',
        'edge_agreement',
        'signed_modularity',
        'srw_strong_polarity',
        'triadic_degree_of_balance',
        'signed_network_assortativity'
    ]
    results = []

    for m_attach in m_attach_values:
        for idx, noise_flip in enumerate(noise_flip_values):
            pol_level = 1.0 - 2.0 * noise_flip
            seed = 1000 + idx

            print(f"\n=== Generating signed‐BA: N={num_nodes}, m={m_attach}, noise={noise_flip:.2f} (pol={pol_level:.2f})")

            # 1) Generate signed‐BA
            edge_index, edge_attr, communities = generate_signed_ba(
                num_nodes=num_nodes,
                m_attach=m_attach,
                frac_positive=frac_positive,
                mu_pos=mu_pos,
                sigma_pos=sigma_pos,
                mu_neg=mu_neg,
                sigma_neg=sigma_neg,
                noise_flip=noise_flip,
                seed=seed
            )

            total_edges = edge_index.size(1) // 2


            # 2) Extract LCC via SPONGE wrapper
            component_edge_index, component_edge_attr, component_nodes_original_ids, component_size = find_largest_connected_component(
                edge_index, edge_attr, num_nodes
            )
            signed_labels_float = edge_attr.float()
            full_partition, lcc_nodes_ids, lcc_ei_remap, lcc_labels_signed, lcc_size, meta = \
                compute_frustration_index(
                    component_edge_index, component_edge_attr, component_size
                )

            lcc_edges = lcc_ei_remap.size(1)



            # 3a) Largest‐polarity (spectral) on full graph
            lp_score, eigensign_partition = compute_eigensign(
                component_edge_index, component_edge_attr, component_size
            )

            # 3b) Frustration index on full graph
            fi_score = meta['frustration_index']

            # 3c) LCC partition values
            lcc_partition_values = full_partition[lcc_nodes_ids]

            # 3d) Edge agreement on LCC (SPONGE partition)
            ea_score = compute_edge_agreement_for_lcc(
                lcc_ei_remap,
                lcc_labels_signed,
                lcc_partition_values
            )

            # 3e) Signed modularity on LCC (SPONGE partition)
            sm_score = compute_signed_modularity_for_lcc(
                lcc_ei_remap,
                lcc_labels_signed,
                lcc_partition_values,
                lcc_size
            )


            # 3g) SRW strong polarity on full graph
            srw_strong = compute_graph_polarity_unsigned_alignment_p_n_separation(
                edge_index, edge_attr, num_nodes
            )

            # 3h) Triadic degree of balance (weighted) on full graph
            tdb_score = compute_weighted_triadic_degree_of_balance(
                edge_index.cpu(), edge_attr.cpu(), num_nodes
            )

            # 3i) Signed assortativity on LCC (SPONGE partition)
            node_snh, snh_score = compute_signed_assortativity_for_lcc(
                lcc_ei_remap,
                lcc_labels_signed,
                lcc_size,
                lcc_partition_values,
                lcc_nodes_ids
            )

            sponge_partition, *_ = \
                get_largest_component_signed_laplacian_partition(component_edge_index, component_edge_attr,
                                                                 component_size)

            partition_save_path = os.path.join(
                save_dir,
                f"ba_partitions_m{m_attach}_eta{noise_flip:.2f}.png"
            )

            metrics = compare_partitions(
                lcc_ei_remap, component_size,
                partitions=[eigensign_partition, lcc_partition_values, sponge_partition],
                names=["Eigensign", "Greedy Frustration", "Signed Laplacian"],
                draw=True,  # Ensure drawing is enabled
                save_path=partition_save_path # Pass the unique path here
            )
            print(metrics)

            # 4) Record all metrics
            results.append({
                'm_attach': m_attach,
                'noise_flip': noise_flip,
                'polarization_level': pol_level,
                'num_nodes': num_nodes,
                'num_edges': total_edges,
                'lcc_size': lcc_size,
                'lcc_edges': lcc_edges,
                'largest_polarity_score': lp_score,
                'frustration_index': fi_score,
                'edge_agreement': ea_score,
                'signed_modularity': sm_score,
                'srw_strong_polarity': srw_strong,
                'triadic_degree_of_balance': tdb_score,
                'signed_network_assortativity': snh_score
            })

            # 5) (Optional) visualize a few graphs
            if noise_flip == noise_flip_values[0] or noise_flip == noise_flip_values[len(noise_flip_values)//2] or noise_flip == noise_flip_values[-1]:
                fig = visualize_signed_graph(
                    edge_index, edge_attr, communities,
                    num_nodes,
                    title=f"Signed‐BA (m={m_attach}, η={noise_flip:.2f})"
                )
                fig.savefig(
                    os.path.join(save_dir, f"ba_m{m_attach}_eta{noise_flip:.2f}.png"),
                    dpi=300, bbox_inches='tight'
                )
                plt.close(fig)

            print(f"  → LP={lp_score:.4f}, FI={fi_score:.4f}, EA={ea_score:.4f}, SM={sm_score:.4f}, "
                  f"SRW_s={srw_strong:.4f}, TDB={tdb_score:.4f}, SNH={snh_score:.4f}")

    # 6) Build DataFrame & save CSV
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(save_dir, 'polarization_metrics_signed_ba.csv'), index=False)

    # 7) Plot combined metrics vs. polarization_level
    plt.figure(figsize=(12, 8))
    x = df['polarization_level']

    plt.plot(x, df['largest_polarity_score'], marker='o', label='Largest Polarity Score', linewidth=2)
    plt.plot(x, df['frustration_index'], marker='s', label='Frustration Index', linewidth=2)
    plt.plot(x, df['edge_agreement'], marker='^', label='Edge Agreement', linewidth=2)
    plt.plot(x, df['srw_strong_polarity'], marker='D', label='SRW Strong', linewidth=2)
    plt.plot(x, df['triadic_degree_of_balance'], marker='P', label='Triadic DoB', linewidth=2)
    plt.plot(x, df['signed_network_assortativity'], marker='H', label='Signed Assortativity', linewidth=2)
    plt.plot(x, x, 'k--', alpha=0.3, label='Reference (y=x)')
    plt.xlabel('Theoretical Polarization (1 − 2η)')
    plt.ylabel('Metric Value')
    plt.title(f'Polarization Metrics vs. 1−2η (BA, N={num_nodes})')
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(save_dir, 'metrics_combined_vs_pollevel_ba.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 8) Plot each metric individually vs. polarization, without connecting across m_attach blocks
    metrics_to_plot = [
        'largest_polarity_score',
        'edge_agreement',
        'srw_strong_polarity',
        'signed_network_assortativity'
    ]
    titles = [
        'Largest Polarity Score',
        'Edge Agreement',
        'Signed Random Walk',
        'Signed Assortativity'
    ]

    num_cols = 4
    num_rows = (len(metrics_to_plot) + num_cols - 1) // num_cols
    plt.figure(figsize=(5 * num_cols, 4 * num_rows))

    # Loop over each metric/subplot
    for i, (metric_key, title) in enumerate(zip(metrics_to_plot, titles)):
        ax = plt.subplot(num_rows, num_cols, i + 1)

        # For each m_attach value, plot its own (1-2η) vs metric curve
        for m in m_attach_values:
            df_m = df[df['m_attach'] == m]
            x_m = df_m['polarization_level']
            y_m = df_m[metric_key]
            ax.plot(
                x_m,
                y_m,
                marker='o',
                linewidth=2,
                label=f"m_attach={m}"
            )

        # Now plot the reference diagonal y = x over the entire range of 1-2η
        # We can take the unique sorted polarization levels from df (they're the same for both blocks)
        unique_x = np.sort(df['polarization_level'].unique())
        ax.plot(unique_x, unique_x, 'k--', alpha=0.3, label='y=x')

        # Axis labels, title, grid, and legend
        ax.set_xlabel('1 − 2η')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize='small')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_individual_vs_pollevel_ba.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 9) Correlation heatmap among metrics
    corr_cols = ['polarization_level'] + metrics_to_plot
    corr_df = df[corr_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlation Matrix of Polarization Metrics (BA)')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_correlation_heatmap_ba.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 10) Scatter matrix: frustration_index vs. others
    base_key = 'frustration_index'
    compare_keys = [k for k in metrics_to_plot if k != base_key]
    num_plots = len(compare_keys)
    cols_sc = 2
    rows_sc = (num_plots + cols_sc - 1) // cols_sc
    plt.figure(figsize=(6 * cols_sc, 4 * rows_sc))
    plt.suptitle(f'Scatter: {base_key} vs. Other Metrics (BA)', fontsize=16)

    plot_idx = 1
    for cmp_key in compare_keys:
        ax = plt.subplot(rows_sc, cols_sc, plot_idx)
        valid = df[[base_key, cmp_key]].dropna()
        x_data = valid[base_key]
        y_data = valid[cmp_key]
        corr = x_data.corr(y_data)

        ax.scatter(x_data, y_data, c='tab:blue', edgecolors='w', s=50, alpha=0.7)
        if len(x_data) >= 2:
            z = np.polyfit(x_data, y_data, 1)
            p = np.poly1d(z)
            xs = np.linspace(x_data.min(), x_data.max(), 100)
            ax.plot(xs, p(xs), 'r--', alpha=0.7)
        ax.set_xlabel(base_key)
        ax.set_ylabel(cmp_key)
        ax.set_title(f"{cmp_key} (r={corr:.2f})")
        ax.grid(True, linestyle='--', alpha=0.4)
        plot_idx += 1

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(save_dir, 'scatter_fi_vs_others_ba.png'), dpi=300, bbox_inches='tight')
    plt.close()

    return pd.DataFrame(results)

# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    NUM_NODES = 200         # Must be even
    M_ATTACH_VALUES = [2, 4, 6]  # BA parameter (degree heterogeneity)
    NOISE_VALUES = np.linspace(0, 0.499, 20)

    print(f"Running synthetic signed‐BA grid: N={NUM_NODES}, m_attach={M_ATTACH_VALUES}, noise_flip={NOISE_VALUES}")
    df_results = run_polarization_analysis_ba(
        num_nodes=NUM_NODES,
        m_attach_values=M_ATTACH_VALUES,
        noise_flip_values=NOISE_VALUES,
        mu_pos=1.0,
        sigma_pos=0.3,
        mu_neg=-1.0,
        sigma_neg=0.3,
        frac_positive=0.5,
        save_dir='polarization_results_ba'
    )
    print("\nDone. Results saved under 'polarization_results_ba' directory.")
