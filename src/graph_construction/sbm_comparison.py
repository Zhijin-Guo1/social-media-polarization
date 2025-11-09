import torch
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns
import os
import sys
import time
from itertools import combinations  # Keep for triadic_degree_of_balance if it's in this file

# Add parent directory to Python path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
project_root = os.path.dirname(parent_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    # Try relative import first (for PyCharm)
    from ..shared_utils.utils import (
        compute_eigensign,
        compute_frustration_index,
        compute_edge_agreement,
        compute_signed_random_walk_polarization,
    compute_triadic_degree_of_balance,
    get_largest_component_signed_laplacian_partition,
    compute_edge_agreement_for_lcc, compute_signed_modularity_for_lcc,
    compute_signed_network_homophily_for_lcc,
    compute_weighted_triadic_degree_of_balance,
    compute_graph_polarity_strong_walk,
    compute_graph_polarity_unsigned_alignment_p_n_separation, compute_signed_assortativity_for_lcc,
    compare_partitions, find_largest_connected_component  # Added new import
    )
except ImportError:
    # Fallback to absolute import (for direct script execution)
    from src.utils.graph_utils import (
        compute_eigensign,
        compute_frustration_index,
        compute_edge_agreement,
        compute_signed_random_walk_polarization,
        compute_triadic_degree_of_balance,
        get_largest_component_signed_laplacian_partition,
        compute_edge_agreement_for_lcc, compute_signed_modularity_for_lcc,
        compute_signed_network_homophily_for_lcc,
        compute_weighted_triadic_degree_of_balance,
        compute_graph_polarity_strong_walk,
        compute_graph_polarity_unsigned_alignment_p_n_separation, compute_signed_assortativity_for_lcc,
        compare_partitions, find_largest_connected_component
    )


# Function to generate signed stochastic block model (no changes from your provided code)
def generate_ssbm(num_nodes, p=0.3, eta=0.1, seed=8):
    if num_nodes % 2 != 0:
        raise ValueError("Number of nodes must be even for this SSBM implementation")
    if not (0 <= eta < 0.5):
        raise ValueError("Eta (noise parameter) must be between 0 and 0.5")
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_per_cluster = num_nodes // 2
    ground_truth_communities = torch.zeros(num_nodes, dtype=torch.long)
    ground_truth_communities[n_per_cluster:] = 1
    edge_src = []
    edge_dst = []
    edge_type = []

    def sign_to_attr(sign):
        return sign

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if np.random.random() < p:
                same_cluster = ground_truth_communities[i] == ground_truth_communities[j]
                if same_cluster:
                    if np.random.random() < 1 - eta:
                        edge_src.append(i);
                        edge_dst.append(j);
                        edge_type.append(sign_to_attr(1))
                    else:
                        edge_src.append(i);
                        edge_dst.append(j);
                        edge_type.append(sign_to_attr(-1))
                else:
                    if np.random.random() < eta:
                        edge_src.append(i);
                        edge_dst.append(j);
                        edge_type.append(sign_to_attr(1))
                    else:
                        edge_src.append(i);
                        edge_dst.append(j);
                        edge_type.append(sign_to_attr(-1))
    edge_index = torch.tensor([edge_src + edge_dst, edge_dst + edge_src], dtype=torch.long)
    edge_attr = torch.tensor(edge_type + edge_type, dtype=torch.long)
    return edge_index, edge_attr, ground_truth_communities


# Function to visualize the signed graph (no changes from your provided code)
def visualize_signed_graph(edge_index, edge_attr, communities, num_nodes, title="Signed Graph", eta=None):
    from matplotlib.lines import Line2D
    G = nx.Graph()
    for i in range(num_nodes):
        G.add_node(i, community=communities[i].item())
    added_edges_viz = set()
    for i in range(edge_index.size(1)):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        edge_pair = tuple(sorted((u, v)))
        if edge_pair not in added_edges_viz:
            sign = edge_attr[i].item() - 1
            G.add_edge(u, v, sign=sign)
            added_edges_viz.add(edge_pair)

    plt.figure(figsize=(12, 10))
    unique_communities = np.unique([G.nodes[n]['community'] for n in G.nodes])
    community_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                        '#bcbd22', '#17becf']
    if len(unique_communities) > len(community_colors):
        community_colors = community_colors * (len(unique_communities) // len(community_colors) + 1)
    color_map = {comm: community_colors[i % len(community_colors)]
                 for i, comm in enumerate(unique_communities)}
    k = 1.0
    if eta is not None and eta == 0:
        k = 2.0
    pos = nx.spring_layout(G, k=k, seed=42, iterations=50)
    for comm in unique_communities:
        nodelist = [n for n in G.nodes if G.nodes[n]['community'] == comm]
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodelist, node_color=color_map[comm],
            node_size=150, alpha=0.9, label=f"Community {comm}")
    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] == 1]
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] == -1]
    neu_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] == 0]
    nx.draw_networkx_edges(G, pos, edgelist=pos_edges, edge_color='green', width=1.5, alpha=0.8)
    nx.draw_networkx_edges(G, pos, edgelist=neg_edges, edge_color='red', width=1.5, style='dashed', alpha=0.8)
    if neu_edges:
        nx.draw_networkx_edges(G, pos, edgelist=neu_edges, edge_color='gray', width=0.7, alpha=0.5)
    if num_nodes <= 50:
        nx.draw_networkx_labels(G, pos, font_size=10, font_color='black', font_weight='bold')
    edge_legends = [
        Line2D([0], [0], color='green', lw=2, label='Positive Edge'),
        Line2D([0], [0], color='red', lw=2, linestyle='--', label='Negative Edge')]
    if neu_edges:
        edge_legends.append(Line2D([0], [0], color='gray', lw=1, alpha=0.5, label='Neutral Edge'))
    comm_legends = [Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=color_map[comm], markersize=10,
                           label=f'Community {comm}') for comm in unique_communities]
    all_legends = edge_legends + comm_legends
    plt.legend(handles=all_legends, loc='upper right', bbox_to_anchor=(1.15, 1.0))
    if eta is not None:
        full_title = f"{title} (η={eta:.3f})"
    else:
        full_title = title
    plt.title(full_title, fontsize=16)
    plt.axis('off');
    plt.tight_layout();
    return plt.gcf()


def run_polarization_analysis(num_nodes=50, p=0.3, eta_values=None, save_dir='polarization_results'):
    os.makedirs(save_dir, exist_ok=True)
    if eta_values is None:
        eta_values = np.linspace(0, 0.499, 10)
    polarization_levels = 1 - 2 * np.array(eta_values)

    results = {
        'eta': [],
        'polarization_level': [],
        'largest_polarity_score': [],
        'frustration_index': [],
        'edge_agreement': [],
        'signed_modularity': [],
        'srw_polarization': [],
        'triadic_degree_of_balance': [],
        'signed_network_assortativity': []  # Added new metric
    }

    for idx, eta in enumerate(eta_values):
        pol_level = polarization_levels[idx]
        print(f"\nAnalyzing graph with eta = {eta:.3f} (polarization level: {pol_level:.3f})")
        edge_index, edge_attr, ground_truth_communities = generate_ssbm(
            num_nodes=num_nodes, p=p, eta=eta, seed=42 + idx)

        if idx == 0 or idx == len(eta_values) // 2 or idx == len(eta_values) - 1:
            fig = visualize_signed_graph(
                edge_index, edge_attr, ground_truth_communities, num_nodes,
                title=f"Signed Graph", eta=eta
            )
            plt.savefig(os.path.join(save_dir, f"graph_eta_{eta:.3f}_pol_{pol_level:.3f}.png"), dpi=300,
                        bbox_inches='tight')
            plt.close(fig)

        # Calculate metrics
        component_edge_index, component_edge_attr, component_nodes_original_ids, component_size = find_largest_connected_component(
            edge_index, edge_attr, num_nodes
        )
        lp_score, eigensign_partition = compute_eigensign(component_edge_index, component_edge_attr, component_size)
        signed_labels_ea = edge_attr.clone().float()
        full_partition, lcc_nodes_ids, lcc_ei_remap, lcc_labels_signed, lcc_size, lcc_meta \
            = compute_frustration_index(component_edge_index, component_edge_attr, component_size)

        fi_score = lcc_meta['frustration_index']

        srw_score = compute_graph_polarity_unsigned_alignment_p_n_separation(edge_index, edge_attr, num_nodes)

        start_time_tdb = time.time()
        tdb_score = compute_weighted_triadic_degree_of_balance(edge_index.cpu(), edge_attr.cpu(), num_nodes)
        print(f"Triadic Degree of Balance: {tdb_score:.4f} (computed in {time.time() - start_time_tdb:.2f}s)")


        # The partition for LCC nodes is needed for metric functions
        # lcc_nodes_ids contains original indices of LCC nodes
        # full_partition contains partition values for original indices
        # So, full_partition[lcc_nodes_ids] gives partition values for LCC nodes,
        # ordered according to remapped LCC indices (0 to lcc_size-1).
        lcc_node_partition_values = full_partition[lcc_nodes_ids]

        # 2. Compute metrics for the LCC
        ea_score = compute_edge_agreement_for_lcc(
            lcc_ei_remap,
            lcc_labels_signed,
            lcc_node_partition_values
        )
        print(f"Edge Agreement for LCC: {ea_score:.4f}")

        sm_score = compute_signed_modularity_for_lcc(
            lcc_ei_remap,
            lcc_labels_signed,
            lcc_node_partition_values,
            lcc_size
        )
        print(f"Signed Modularity for LCC: {sm_score:.4f}")  # Interpretation depends on exact formula used

        # node_snh_score, snh_score = compute_signed_network_assortativity_for_lcc(
        #     lcc_ei_remap,
        #     lcc_labels_signed,
        #     lcc_size,
        #     lcc_node_partition_values,
        #     lcc_nodes_ids
        # )
        node_snh_score, snh_score = compute_signed_assortativity_for_lcc(
            lcc_ei_remap,
            lcc_labels_signed,
            lcc_size,
            lcc_node_partition_values,
            lcc_nodes_ids
        )
        print(f"Signed Network Assortativity for LCC: {snh_score:.4f}")

        sponge_partition, *_ = \
            get_largest_component_signed_laplacian_partition(component_edge_index, component_edge_attr, component_size)

        # 1. Define a unique path for the partition comparison figure for this eta value.
        partition_save_path = os.path.join(save_dir, f"partition_comparison_eta_{eta:.3f}.png")

        # 2. Call `compare_partitions` with the new `save_path` argument.
        metrics = compare_partitions(
            lcc_ei_remap, component_size,
            partitions=[eigensign_partition, lcc_node_partition_values, sponge_partition],
            names=["Eigensign", "Greedy Frustration", "Signed Laplacian"],
            draw=True,  # Ensure drawing is enabled
            save_path=partition_save_path # Pass the unique path here
        )
        print(metrics)

        # Store results
        results['eta'].append(eta)
        results['polarization_level'].append(pol_level)
        results['largest_polarity_score'].append(lp_score)
        results['frustration_index'].append(fi_score)
        results['edge_agreement'].append(ea_score)
        results['signed_modularity'].append(sm_score)
        results['srw_polarization'].append(srw_score)
        results['triadic_degree_of_balance'].append(tdb_score)
        results['signed_network_assortativity'].append(snh_score)

        print(f"EigenSign: {lp_score:.4f}")
        print(f"Frustration Index: {fi_score:.4f}")
        print(f"Edge Agreement: {ea_score:.4f}")
        print(f"Signed Modularity: {sm_score:.4f}")
        print(f"SRW Polarization: {srw_score:.4f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(save_dir, 'polarization_metrics.csv'), index=False)

    # Plot metrics vs polarization level
    plt.figure(figsize=(12, 8))
    x = results_df['polarization_level']

    plt.plot(x, results_df['largest_polarity_score'], marker='o', label='Largest Polarity Score', linewidth=2)
    plt.plot(x, results_df['frustration_index'], marker='s', label='Frustration Index', linewidth=2)
    plt.plot(x, results_df['edge_agreement'], marker='^', label='Edge Agreement', linewidth=2)
    # plt.plot(x, results_df['signed_modularity'], marker='D', label='Signed Modularity', linewidth=2)
    plt.plot(x, results_df['srw_polarization'], marker='X', label='SRW Polarization', linewidth=2)
    plt.plot(x, results_df['triadic_degree_of_balance'], marker='P', label='Triadic DoB', linewidth=2)
    plt.plot(x, results_df['signed_network_assortativity'], marker='H', label='Signed assortativity', linewidth=2)  # Added

    plt.plot(x, x, 'k--', alpha=0.3, label='Theoretical Ref. (y=x)')
    plt.xlabel('Theoretical Polarization Level (1 - 2η)')
    plt.ylabel('Metric Value')
    plt.title(f'Comparison of Polarization Metrics (N={num_nodes}, p={p})')
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(save_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot individual metrics in separate subplots
    metrics_to_plot = ['largest_polarity_score', 'edge_agreement',
                     'srw_polarization', 'signed_network_assortativity']
    titles = ['Largest Polarity Score', 'Edge Agreement',
              'SRW Polarization', 'Signed assortativity']
    #
    # plt.figure(figsize=(5, 12))  # Adjusted for 3x3 layout
    # for i, (metric_key, title) in enumerate(zip(metrics_to_plot, titles)):
    #     # Calculate rows and columns for subplot grid (e.g., 3x3)
    #     num_cols = 4
    #     num_rows = (len(metrics_to_plot) + num_cols - 1) // num_cols
    #     plt.subplot(num_rows, num_cols, i + 1)
    #
    #     plt.plot(x, results_df[metric_key], marker='o', linewidth=2)
    #     metric_data = results_df[metric_key].dropna()  # drop NaNs if any
    #     if not metric_data.empty:
    #         min_val = metric_data.min()
    #         max_val = metric_data.max()
    #         padding = (max_val - min_val) * 0.1  # Add 10% padding
    #         plt.ylim(min_val - padding, max_val + padding)
    #     if metric_key == 'frustration_index':
    #         plt.plot(x, x, 'k--', alpha=0.3, label='Ref. (y=x)')
    #     elif metric_key == 'srw_polarization' and not results_df[metric_key].empty and results_df[metric_key].iloc[-1] > \
    #             results_df[metric_key].iloc[0]:
    #         pass
    #     else:
    #         plt.plot(x, x, 'k--', alpha=0.3, label='Ref. (y=x)')
    #
    #     plt.xlabel('Theoretical Polarization Level (1 - 2η)')
    #     plt.ylabel('Metric Value')
    #     plt.title(title)
    #     plt.grid(True, linestyle='--', alpha=0.7)
    #     # plt.gca().invert_xaxis() # Optional: uncomment for eta increasing L-R
    #
    # plt.tight_layout()
    # plt.savefig(os.path.join(save_dir, 'individual_metrics.png'), dpi=300, bbox_inches='tight')
    # plt.close()
    # --- BLOCK 1: Normalized plot for consistency ---
    print("Generating normalized plot to show metric consistency...")
    plt.figure(figsize=(10, 7))

    # Define a color palette
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', '^', 's', 'D']
    x = results_df['polarization_level']

    for i, metric_key in enumerate(metrics_to_plot):
        metric_values = results_df[metric_key]

        # Normalize each metric to a 0-1 scale
        normalized_values = (metric_values - metric_values.min()) / (metric_values.max() - metric_values.min())

        plt.plot(x, normalized_values, marker=markers[i], color=colors[i],
                 linestyle='-', linewidth=2, alpha=0.8, label=titles[i])

    plt.xlabel('Theoretical Polarization Level (1 - 2η)', fontsize=12)
    plt.ylabel('Normalized Metric Value', fontsize=12)
    plt.title('Consistency of Polarization Metrics (Normalized)', fontsize=16)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'normalized_metrics_consistency.png'), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

    # Plot correlation heatmap
    cols_for_corr = ['polarization_level'] + [m for m in metrics_to_plot if
                                              m in results_df.columns and not results_df[m].isnull().all()]
    if len(cols_for_corr) > 1 and not results_df[cols_for_corr].empty:
        corr_metrics = results_df[cols_for_corr].corr()
        plt.figure(figsize=(12, 10))  # Adjusted size
        sns.heatmap(corr_metrics, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
        plt.title('Correlation Between Polarization Metrics')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'metric_correlations.png'), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("Skipping correlation heatmap due to insufficient data or all NaN columns.")

    scatter_metrics_base = 'frustration_index'
    scatter_metrics_compare = [
        'largest_polarity_score', 'triadic_degree_of_balance', 'edge_agreement', 'srw_polarization',
        'signed_network_assortativity'
    ]

    # Check if base metric exists and is valid
    if scatter_metrics_base not in results_df.columns or results_df[scatter_metrics_base].isnull().all():
        print(f"Base metric {scatter_metrics_base} for scatter plots is missing or all NaN. Skipping.")
    else:
        num_compare = len(scatter_metrics_compare)
        num_cols_scatter = 3
        num_rows_scatter = (num_compare + num_cols_scatter - 1) // num_cols_scatter

        plt.figure(figsize=(5 * num_cols_scatter, 4 * num_rows_scatter))
        plt.suptitle(f'Pairwise Scatter Plots: {scatter_metrics_base} vs. Other Metrics', fontsize=16)

        plot_idx = 1
        for y_metric_key in scatter_metrics_compare:
            if y_metric_key not in results_df.columns or results_df[y_metric_key].isnull().all():
                print(f"Skipping scatter plot for {y_metric_key} as it's missing or all NaN.")
                continue

            ax = plt.subplot(num_rows_scatter, num_cols_scatter, plot_idx)

            x_data = results_df[scatter_metrics_base].dropna()
            y_data = results_df[y_metric_key].dropna()

            # Align data if NaNs caused different lengths
            common_idx = x_data.index.intersection(y_data.index)
            x_data_aligned = x_data.loc[common_idx]
            y_data_aligned = y_data.loc[common_idx]

            if len(x_data_aligned) < 2:  # Need at least 2 points for correlation/fit
                print(f"Not enough data points for scatter plot between {scatter_metrics_base} and {y_metric_key}")
                ax.text(0.5, 0.5, 'Not enough data', ha='center', va='center')
                ax.set_title(f'{scatter_metrics_base} vs {y_metric_key}')
                ax.set_xlabel(scatter_metrics_base)
                ax.set_ylabel(y_metric_key)
                plot_idx += 1
                continue

            corr = np.corrcoef(x_data_aligned, y_data_aligned)[0, 1]
            ax.scatter(x_data_aligned, y_data_aligned, c=range(len(x_data_aligned)), cmap='viridis', s=50, alpha=0.7)

            # Optional: Add labels for each point if not too cluttered
            # for j, label_text in enumerate(current_time_labels):
            #     ax.annotate(label_text, (x_data_aligned.iloc[j], y_data_aligned.iloc[j]),
            #                 xytext=(3,3), textcoords='offset points', fontsize=7, alpha=0.6)

            if len(x_data_aligned) >= 2:  # Check for polyfit
                z = np.polyfit(x_data_aligned, y_data_aligned, 1)
                p = np.poly1d(z)
                x_range = np.linspace(x_data_aligned.min(), x_data_aligned.max(), 100)
                ax.plot(x_range, p(x_range), "r--", alpha=0.8)

            ax.set_title(f'{y_metric_key}\n(vs {scatter_metrics_base}, r={corr:.2f})', fontsize=10)
            ax.set_xlabel(scatter_metrics_base, fontsize=9)
            ax.set_ylabel(y_metric_key, fontsize=9)
            ax.grid(True, linestyle='--', alpha=0.7)
            plot_idx += 1

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(save_dir,'fi_vs_other_metrics_scatter.png'), dpi=300, bbox_inches='tight')
        plt.show()

    return results_df


if __name__ == "__main__":
    NUM_NODES = 200  # Start with smaller N for faster testing with new metrics
    EDGE_DENSITY = 0.2

    print(f"Running analysis with N={NUM_NODES}, P={EDGE_DENSITY}")
    print("WARNING: Triadic Degree of Balance and Signed Network assortativity can add to computation time.")

    eta_values = np.linspace(0, 0.499, 20)

    results = run_polarization_analysis(
        num_nodes=NUM_NODES,
        p=EDGE_DENSITY,
        eta_values=eta_values,
        save_dir=os.path.join('outputs', 'sbm')
    )
    print("\nAnalysis complete. Results saved to 'outputs/sbm' directory.")
