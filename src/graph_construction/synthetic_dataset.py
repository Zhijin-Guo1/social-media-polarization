import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import math

from polarization_analysis import compute_eigensign, signed_laplacian_agreement, compute_matrix_inv_sqrt

np.random.seed(13)
torch.manual_seed(13)


def create_synthetic_signed_graph(n, community_size):
    """
    Constructs a complete graph with n nodes partitioned into two communities,
    where nodes 0..community_size-1 are in community 1 and nodes community_size..n-1 are in community 2.
    Within each community, edges are positive (label 2 → becomes +1 after conversion);
    between communities, edges are negative (label 0 → becomes -1).
    """
    edge_list = []
    edge_labels = []
    for i in range(n):
        for j in range(i + 1, n):
            if i < community_size and j < community_size:
                edge_list.append([i, j])
                edge_labels.append(2)  # positive
            elif i >= community_size and j >= community_size:
                edge_list.append([i, j])
                edge_labels.append(2)  # positive
            else:
                edge_list.append([i, j])
                edge_labels.append(0)  # negative
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()  # shape [2, num_edges]
    edge_attr = torch.tensor(edge_labels, dtype=torch.long)
    return edge_index, edge_attr


def create_random_signed_graph(n, neutral_ratio=0.0, agree_ratio=0.5):
    """
    Constructs a complete graph with n nodes, where for each edge a label is assigned randomly from {0, 1, 2}.
    Mapping:
      - 0 -> -1 (negative)
      - 1 -> 0  (neutral)
      - 2 -> +1 (positive)

    Parameters:
      neutral_ratio: Fraction of total edges that will be neutral.
      agree_ratio: Among non-neutral edges, the fraction that will be positive.
    """
    edge_list = []
    edge_labels = []
    non_neutral_frac = 1 - neutral_ratio
    for i in range(n):
        for j in range(i + 1, n):
            edge_list.append([i, j])
            r = np.random.rand()
            if r < non_neutral_frac * agree_ratio:
                edge_labels.append(2)  # positive
            elif r < non_neutral_frac:
                edge_labels.append(0)  # negative
            else:
                edge_labels.append(1)  # neutral
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    edge_attr = torch.tensor(edge_labels, dtype=torch.long)
    return edge_index, edge_attr


def create_noisy_polarized_graph(n, community_size, flip_ratio=0.3):
    """
    Starts with a perfectly polarized graph (two communities) and flips a fraction of the edges (flip_ratio)
    to create a mid-level polarized graph.

    For each edge in the perfectly polarized graph:
      - If the edge is positive (label 2 → +1), then with probability flip_ratio, flip it to negative (label 0 → -1).
      - If the edge is negative (label 0 → -1), then with probability flip_ratio, flip it to positive (label 2 → +1).
    """
    edge_index, edge_attr = create_synthetic_signed_graph(n, community_size)
    edge_attr = edge_attr.clone().tolist()
    for i in range(len(edge_attr)):
        if np.random.rand() < flip_ratio:
            if edge_attr[i] == 2:
                edge_attr[i] = 0
            elif edge_attr[i] == 0:
                edge_attr[i] = 2
    edge_attr = torch.tensor(edge_attr, dtype=torch.long)
    return edge_index, edge_attr


def visualize_graph(edge_index, edge_attr, partition, num_nodes, title="Synthetic Graph"):
    """
    Visualize the graph with a layout that groups nodes by their partition.
    Node colors are determined by the partition:
       +1 (blue), -1 (red), 0 (gray).
    Edge colors are determined by converting edge_attr from {0,1,2} to {-1,0,+1}:
       +1 (blue), -1 (red), 0 (gray).
    This function assigns positions to nodes based on their cluster so that nodes in the same cluster are grouped together.
    """
    # Convert edge labels: 0->-1, 1->0, 2->+1
    signed_labels = edge_attr.float() - 1

    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    for i in range(edge_index.size(1)):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()
        sign_val = signed_labels[i].item()
        if sign_val > 0:
            edge_color = "blue"
        elif sign_val < 0:
            edge_color = "red"
        else:
            edge_color = "gray"
        G.add_edge(u, v, color=edge_color)

    # Group nodes by partition.
    unique_clusters = sorted(list(set(partition.tolist())))
    k = len(unique_clusters)

    # Define radii for cluster centers and node positions.
    R = 3.0  # radius for cluster centers
    r = 1.0  # radius for node positions within each cluster

    # Compute cluster centers evenly around a circle.
    cluster_centers = {}
    for idx, cl in enumerate(unique_clusters):
        theta = 2 * math.pi * idx / k
        cluster_centers[cl] = (R * math.cos(theta), R * math.sin(theta))

    # Group nodes by cluster.
    cluster_nodes = {cl: [] for cl in unique_clusters}
    for u in range(num_nodes):
        cl = partition[u].item()
        cluster_nodes[cl].append(u)

    # Assign positions: for each cluster, distribute nodes on a small circle around its center.
    pos = {}
    for cl, nodes in cluster_nodes.items():
        center = cluster_centers[cl]
        num_in_cluster = len(nodes)
        for i, u in enumerate(nodes):
            theta = 2 * math.pi * i / num_in_cluster
            pos[u] = (center[0] + r * math.cos(theta), center[1] + r * math.sin(theta))

    # Node colors: +1 -> blue, -1 -> red, 0 -> gray.
    node_colors = []
    for u in range(num_nodes):
        pval = partition[u].item()
        if pval > 0:
            node_colors.append("blue")
        elif pval < 0:
            node_colors.append("red")
        else:
            node_colors.append("gray")

    edge_colors = [d["color"] for _, _, d in G.edges(data=True)]

    plt.figure(figsize=(7, 5))
    nx.draw_networkx(G, pos, node_color=node_colors, edge_color=edge_colors, with_labels=True)
    plt.title(title)
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    n = 20
    community_size = 10

    # --- Case 1: Perfectly Polarized Graph ---
    edge_index_p, edge_attr_p = create_synthetic_signed_graph(n, community_size)

    # Partition using "largest_polarity"
    score_lp_p, partition_lp_p = compute_eigensign(edge_index_p, edge_attr_p, n)
    print("Perfectly Polarized Graph - Largest Polarity Score:", score_lp_p)

    # Partition using signed_laplacian_agreement (updated to return partition)
    score_sl_p, partition_sl_p = signed_laplacian_agreement(edge_index_p, edge_attr_p, n)
    print("Perfectly Polarized Graph - Signed Laplacian Agreement Score:", score_sl_p)

    # Visualize both partitions
    visualize_graph(edge_index_p, edge_attr_p, partition_lp_p, n, title="Perfectly Polarized (Largest Polarity)")
    visualize_graph(edge_index_p, edge_attr_p, partition_sl_p, n,
                    title="Perfectly Polarized (Signed Laplacian Agreement)")

    # --- Case 2: Random Graph ---
    neutral_ratio = 0.3
    agree_ratio = 0.4
    edge_index_r, edge_attr_r = create_random_signed_graph(n, neutral_ratio, agree_ratio)

    score_lp_r, partition_lp_r = compute_eigensign(edge_index_r, edge_attr_r, n)
    print("Random Graph - Largest Polarity Score:", score_lp_r)

    score_sl_r, partition_sl_r = signed_laplacian_agreement(edge_index_r, edge_attr_r, n)
    print("Random Graph - Signed Laplacian Agreement Score:", score_sl_r)

    visualize_graph(edge_index_r, edge_attr_r, partition_lp_r, n, title="Random Graph (Largest Polarity)")
    visualize_graph(edge_index_r, edge_attr_r, partition_sl_r, n, title="Random Graph (Signed Laplacian Agreement)")

    # --- Case 3: Mid-Level Polarized Graph ---
    flip_ratio = 0.2
    edge_index_m, edge_attr_m = create_noisy_polarized_graph(n, community_size, flip_ratio)

    score_lp_m, partition_lp_m = compute_eigensign(edge_index_m, edge_attr_m, n)
    print("Mid-Level Polarized Graph - Largest Polarity Score:", score_lp_m)

    score_sl_m, partition_sl_m = signed_laplacian_agreement(edge_index_m, edge_attr_m, n)
    print("Mid-Level Polarized Graph - Signed Laplacian Agreement Score:", score_sl_m)

    visualize_graph(edge_index_m, edge_attr_m, partition_lp_m, n, title="Mid-Level Polarized (Largest Polarity)")
    visualize_graph(edge_index_m, edge_attr_m, partition_sl_m, n,
                    title="Mid-Level Polarized (Signed Laplacian Agreement)")
