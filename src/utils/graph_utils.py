from collections import defaultdict, Counter

from scipy.spatial.distance import jensenshannon
import os
from scipy import linalg
from itertools import combinations

def find_largest_connected_component(edge_index, edge_attr, num_nodes):
    """
    Find the largest connected component in the graph using NetworkX's deterministic algorithm.

    Args:
        edge_index: Tensor of shape [2, num_edges] with edge indices.
        edge_attr: Tensor of shape [num_edges] with edge labels.
        num_nodes: Number of nodes in the graph.

    Returns:
        component_edge_index: Edge indices for the largest connected component.
        component_edge_attr: Edge attributes for the largest connected component.
        component_nodes: Tensor containing the original node IDs in the largest component.
        component_size: Number of nodes in the largest component.
    """
    # Convert edge_index and edge_attr to numpy arrays.
    # (Make sure the tensors are on CPU; if not, call .cpu() before .numpy())
    edges = edge_index.cpu().numpy().T  # shape: (num_edges, 2)
    edge_attrs = edge_attr.cpu().numpy()  # shape: (num_edges,)


    # Create an undirected graph.
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    # Add edges with their attributes.
    for i, (u, v) in enumerate(edges):
        # If multiple edges exist between two nodes, NetworkX will ignore duplicates.
        if abs(edge_attrs[i].item()) < 0.001:
            continue
        G.add_edge(u, v, label=edge_attrs[i])

    # Compute connected components deterministically.
    components = list(nx.connected_components(G))
    largest_component = max(components, key=len)
    # Sort the nodes in the largest component for consistency.
    largest_component = sorted(largest_component)
    largest_set = set(largest_component)

    # Filter the original edges: keep only those where both endpoints are in the largest component.
    comp_edges = []
    comp_edge_attrs = []
    for i, (u, v) in enumerate(edges):
        if u in largest_set and v in largest_set:
            if abs(edge_attrs[i].item()) < 0.001:
                continue
            comp_edges.append((u, v))
            comp_edge_attrs.append(edge_attrs[i])

    # Create a mapping from the original node IDs to new indices (0, 1, ..., component_size-1).
    node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(largest_component)}
    mapped_edges = [(node_mapping[u], node_mapping[v]) for u, v in comp_edges]

    # Convert the mapped edges and their attributes back to PyTorch tensors.
    if mapped_edges:
        component_edge_index = torch.tensor(mapped_edges, dtype=torch.long).t()  # shape [2, num_edges]
        component_edge_attr = torch.tensor(comp_edge_attrs, dtype=edge_attr.dtype)
    else:
        component_edge_index = torch.empty((2, 0), dtype=torch.long)
        component_edge_attr = torch.empty((0,), dtype=edge_attr.dtype)

    component_nodes = torch.tensor(largest_component, dtype=torch.long)
    component_size = len(largest_component)

    print(f"Original graph: {num_nodes} nodes, {edge_index.size(1)} edges")
    print(f"Largest component: {component_size} nodes, {component_edge_index.size(1)} edges")

    return component_edge_index, component_edge_attr, component_nodes, component_size

def get_plot_dir(use_features, feature_type=None):
    """
    Create and return the appropriate plot directory path.

    Args:
        use_features (bool): Whether text features are being used
        feature_type (str): Type of features ('pretrained' or 'finetuned') when use_features is True

    Returns:
        str: Path to the plot directory
    """
    base_dir = 'plt'
    if use_features:
        if feature_type not in ['pretrained', 'finetuned', 'siamese']:
            raise ValueError("feature_type must be 'pretrained' or 'finetuned' when use_features is True")
        plot_dir = os.path.join(base_dir, 'with_text', feature_type)
    else:
        plot_dir = os.path.join(base_dir, 'no_text')

    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir

def plot_training_curves(train_losses, val_losses, window_period, mode, params, use_features, feature_type=None):
    """
    Plot training and validation losses for a single window.

    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        window_period: String indicating the test period for this window
        mode: Either 'edge_classification' or 'polarization'
        params: Dictionary of best parameters for this window
        use_features: Boolean indicating if text features are being used
        feature_type: Type of features ('pretrained' or 'finetuned') when use_features is True
    """
    # Get the appropriate plot directory
    plot_dir = get_plot_dir(use_features, feature_type)

    plt.figure(figsize=(10, 6))
    epochs = range(0, len(train_losses))

    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    # Plot validation loss at every 2th epoch
    val_epochs = range(0, len(val_losses) * 2, 2)
    plt.plot(val_epochs, val_losses, 'r-', label='Validation Loss')

    # Format parameters for title
    params_str = ', '.join(f'{k}={v}' for k, v in params.items())
    feature_text = f'with {feature_type} Text Features' if use_features else 'without Text Features'
    plt.title(f'Training and Validation Losses ({feature_text})\nWindow: {window_period}\nParams: {params_str}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Extract and format the period string
    period_str = str(window_period)
    start_date = period_str.split('[')[1].split(',')[0]
    end_date = period_str.split(',')[1].split(']')[0].strip()

    # Create clean filename in the appropriate directory
    filename = os.path.join(plot_dir, f'loss_curves_{mode}_{start_date}_to_{end_date}.png')

    plt.savefig(filename)
    plt.close()

def plot_temporal_performance(metrics, predict_polarization=False, pooling_method=None, use_features=False,
                              feature_type=None):
    """
    Visualize model performance across different time periods.
    Creates different plots based on the prediction mode.

    Args:
        metrics: List of metric dictionaries
        predict_polarization: Boolean indicating if this is polarization prediction
        pooling_method: String indicating the pooling method used (only for polarization mode)
        use_features: Boolean indicating if text features are being used
        feature_type: Type of features ('pretrained' or 'finetuned') when use_features is True
    """
    # Get the appropriate plot directory
    plot_dir = get_plot_dir(use_features, feature_type)

    periods = [str(m['test_period']).split("'")[1] for m in metrics]

    plt.figure(figsize=(12, 6))

    if predict_polarization:
        # Plot MSE and MAE for polarization prediction
        # plt.plot(periods, [m['test_mse'] for m in metrics], marker='o', label='Test MSE')
        plt.plot(periods, [m['test_mae'] for m in metrics], marker='s', label='Test MAE')
        plt.ylabel('Error')
        feature_text = f'with {feature_type} Text Features' if use_features else 'without Text Features'
        plt.title(f'R-GCN Polarization Prediction Performance over Time\n(Pooling: {pooling_method}, {feature_text})')
    else:
        # Plot accuracy and F1 scores for edge classification
        # plt.plot(periods, [m['test_loss'] for m in metrics], marker='o', label='Test Accuracy')
        plt.plot(periods, [m['test_f1'] for m in metrics], marker='s', label='Test F1')
        plt.plot(periods, [m['validation_f1'] for m in metrics], marker='^', label='Validation F1')
        plt.ylabel('Score')
        feature_text = f'with {feature_type} Text Features' if use_features else 'without Text Features'
        plt.title(f'R-GCN Edge Classification Performance over Time\n({feature_text})')

    plt.xlabel('Test Period')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Create filename based on mode and pooling method
    if predict_polarization:
        filename = os.path.join(plot_dir, f'rgcn_polarization_{pooling_method}_performance.png')
    else:
        filename = os.path.join(plot_dir, f'rgcn_edge_classification_performance.png')

    plt.savefig(filename)
    plt.close()


def compute_eigensign(
    edge_index,
    edge_attr,
    num_nodes,
    epsilon=1e-8
):
    """
    Compute polarization using the eigensign method (largest Rayleigh quotient on the LCC).
    1) Extract the largest connected component.
    2) Build its signed adjacency matrix.
    3) Compute the leading eigenvector, threshold it, and map back to full graph.

    Args:
        edge_index: Tensor [2, E_full]
        edge_attr:  Tensor [E_full] with values in {-1, 0, +1}
        num_nodes:  Total nodes in the full graph
        variant:    Currently only "largest_polarity"
        epsilon:    Small value for numerical stability on diagonals

    Returns:
        best_obj:       Best Rayleigh quotient (float)
        full_partition: Tensor [num_nodes] with values in {-1, 0, +1}
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move inputs to device
    edge_index = edge_index.to(device)
    edge_attr = edge_attr.to(device).float()

    # 1) Extract the largest connected component (LCC)

    (lcc_edge_index,
     lcc_edge_attr_original,
     lcc_original_node_ids,
     component_size) = find_largest_connected_component(
        edge_index, edge_attr, num_nodes
    )

    # Remap for LCC
    lcc_edge_index = lcc_edge_index.to(device)
    signed_labels = lcc_edge_attr_original.float().to(device)

    # 2) Build adjacency A_lcc
    A = torch.zeros((component_size, component_size), device=device)
    edge_dict = {}
    for i in range(lcc_edge_index.size(1)):
        u = int(lcc_edge_index[0, i])
        v = int(lcc_edge_index[1, i])
        pair = (min(u, v), max(u, v))
        # accumulate parallel edges
        edge_dict[pair] = edge_dict.get(pair, 0.0) + float(signed_labels[i])
    for (u, v), val in sorted(edge_dict.items()):
        A[u, v] = val
        A[v, u] = val
    # stability
    A.diagonal().add_(epsilon)

    # 3) Spectral split on A
    eigenvalues, eigenvectors = torch.linalg.eigh(A)
    v = eigenvectors[:, -1]

    # threshold search
    thresholds = sorted({round(abs(x).item() * 1000) / 1000.0 for x in v})
    best_obj = float('-inf')
    best_part_lcc = None
    best_tau = None

    # for tau in thresholds:
    #     x = torch.zeros_like(v)
    #     x[v >= tau] = 1.0
    #     x[v <= -tau] = -1.0
    #     if torch.count_nonzero(x) == 0:
    #         continue
    #     num_val = x @ (A @ x)
    #     den_val = x @ x
    #     obj = (num_val / den_val).item() if den_val > 0 else float('-inf')
    #     if obj > best_obj:
    #         best_obj = obj
    #         best_part_lcc = x.clone()
    #         best_tau = tau

    if best_part_lcc is None:
        best_part_lcc = torch.sign(v)
        best_part_lcc[torch.abs(v) < epsilon] = 1
        num_val = best_part_lcc @ (A @ best_part_lcc)
        den_val = best_part_lcc @ best_part_lcc
        best_obj = (num_val / den_val).item() if den_val > 0 else float('-inf')
        best_tau = 0.0

    print(f"Best threshold for largest polarity on LCC: {best_tau}")
    pos = int((best_part_lcc == 1).sum().item())
    neg = int((best_part_lcc == -1).sum().item())
    neu = int((best_part_lcc == 0).sum().item())
    print(f"Eigensign LCC partition: +1={pos}, -1={neg}, 0={neu}")

    # 4) Map back to full graph
    full_partition = torch.zeros(num_nodes, device=device)
    full_partition[lcc_original_node_ids] = best_part_lcc
    # non-LCC remain 0

    return best_obj, full_partition



def compute_edge_agreement(edge_index, signed_labels, partition):
    """
    Compute edge agreement ratio for candidate partition.
    For each edge, if both endpoints are nonzero then check if
    edge_sign * (partition[u]*partition[v]) > 0.
    """
    total_edges = 0
    consistent_edges = 0
    for i in range(edge_index.shape[1]):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()
        # Skip neutral edges (edge label equals 0)
        if signed_labels[i].item() == 0:
            continue
        # Only consider edges where both endpoints are nonneutral
        if partition[u] == 0 or partition[v] == 0:
            continue
        total_edges += 1
        if signed_labels[i].item() * (partition[u].item() * partition[v].item()) > 0:
            consistent_edges += 1
    return consistent_edges / total_edges if total_edges > 0 else 0.0




import torch
import numpy as np

def compute_frustration_index(
    edge_index,
    edge_attr,
    num_nodes,
    seed: int = 12,
    n_restarts: int = 100,
    max_iters: int = 1500,
    init: str = "all_plus"  # "random" (default) or "all_plus"
):
    """
    1) Finds the largest connected component (LCC) of the full graph.
    2) Runs a greedy‐approximation frustration minimization on that LCC,
       with multiple restarts. Each restart can start from random ±1 spins.
    3) Returns the partition with the lowest normalized frustration.

    Args:
        edge_index: Tensor [2, E_full]
        edge_attr:  Tensor [E_full] with signed labels (-1, 0, +1)
        num_nodes:  Total number of nodes in the full graph
        seed:       Base random seed
        n_restarts: Number of restarts
        max_iters:  Max passes over all LCC nodes per restart
        init:       "random" for random ±1 start (default), or "all_plus" for all +1

    Returns:
        (full_graph_partition,
         lcc_original_node_ids,
         remapped_lcc_edge_index,
         signed_lcc_edge_labels,
         component_size,
         meta_info)
    """
    import torch
    import numpy as np
    from collections import defaultdict, Counter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move to device
    if edge_index.device != device:
        edge_index = edge_index.to(device)
    if edge_attr.device != device:
        edge_attr = edge_attr.to(device)

    # 1) Extract the LCC subgraph
    (remapped_lcc_edge_index,
     lcc_edge_attr_original,
     lcc_original_node_ids,
     component_size) = find_largest_connected_component(edge_index, edge_attr, num_nodes)

    remapped_lcc_edge_index = remapped_lcc_edge_index.to(device)
    lcc_edge_attr_original = lcc_edge_attr_original.to(device)
    lcc_original_node_ids = lcc_original_node_ids.to(device)

    # Prepare the full-graph partition placeholder
    full_graph_partition = torch.zeros(num_nodes, dtype=torch.float, device=device)

    # Trivial cases
    if component_size <= 1:
        signed_lcc_edge_labels = torch.tensor([], dtype=torch.float, device=device)
        if component_size == 1 and lcc_original_node_ids.numel() > 0:
            full_graph_partition[lcc_original_node_ids[0]] = 1.0
        meta_info = {
            'status': 'LCC too small for frustration',
            'frustration_index': 0.0,
            'iterations': 0,
            'restart_used': -1
        }
        return (
            full_graph_partition,
            lcc_original_node_ids,
            remapped_lcc_edge_index,
            signed_lcc_edge_labels,
            component_size,
            meta_info
        )

    # 2) Build majority-consolidated adjacency A_lcc for flipping
    signed_lcc_edge_labels = lcc_edge_attr_original.float()
    A_lcc = torch.zeros((component_size, component_size), device=device)

    # Collect all parallel interactions
    edge_interactions = defaultdict(list)
    for i in range(remapped_lcc_edge_index.size(1)):
        u = remapped_lcc_edge_index[0, i].item()
        v = remapped_lcc_edge_index[1, i].item()
        w = signed_lcc_edge_labels[i].item()
        pair = (min(u, v), max(u, v))
        edge_interactions[pair].append(w)

    # Majority vote with your tie rules
    for (u, v), weights in edge_interactions.items():
        counts = Counter(weights)
        max_count = max(counts.values())
        majority_signs = [s for s, c in counts.items() if c == max_count]
        final_weight = 0.0
        if len(majority_signs) == 1:
            final_weight = majority_signs[0]
        else:
            if 1.0 in majority_signs and -1.0 in majority_signs:
                final_weight = 0.0
            elif 1.0 in majority_signs:
                final_weight = 1.0
            elif -1.0 in majority_signs:
                final_weight = -1.0
        A_lcc[u, v] = final_weight
        A_lcc[v, u] = final_weight

    # Degree ordering baseline (we shuffle each sweep anyway)
    node_indices = list(range(component_size))

    # Best-so-far across restarts
    best_frust_norm = float('inf')
    best_partition_lcc = torch.ones(component_size, device=device)
    best_iterations = 0
    best_restart_idx = -1

    # 3) Restarts with RANDOM initialization if requested
    for restart_idx in range(n_restarts):
        this_seed = seed + restart_idx
        torch.manual_seed(this_seed)
        np.random.seed(this_seed)

        if init == "random":
            # Random ±1 with equal probability (seeded)
            # torch.randint generates 0/1 -> map to -1/+1
            rnd01 = torch.randint(0, 2, (component_size,), device=device)
            partition_lcc = torch.where(rnd01 == 1, torch.ones_like(rnd01, dtype=torch.float),
                                        -torch.ones_like(rnd01, dtype=torch.float))
        elif init == "all_plus":
            partition_lcc = torch.ones(component_size, device=device)
        else:
            raise ValueError(f'Unknown init="{init}". Use "random" or "all_plus".')

        improved = True
        iteration_count = 0

        while improved and iteration_count < max_iters:
            improved = False
            iteration_count += 1

            # Shuffle node order every sweep
            np.random.shuffle(node_indices)
            for node in node_indices:
                nbr_mask = (A_lcc[node] != 0)
                nbrs = torch.where(nbr_mask)[0]
                if nbrs.numel() == 0:
                    continue

                nbr_parts = partition_lcc[nbrs]
                edge_pos = (A_lcc[node, nbrs] > 0)

                # Current local frustration at node
                same_now = (partition_lcc[node] == nbr_parts)
                curr_frust = int(((same_now & (~edge_pos)) | ((~same_now) & (edge_pos))).sum().item())

                # Try flip
                partition_lcc[node] *= -1
                same_after = (partition_lcc[node] == nbr_parts)
                new_frust = int(((same_after & (~edge_pos)) | ((~same_after) & (edge_pos))).sum().item())

                if new_frust < curr_frust:
                    improved = True
                else:
                    # revert flip
                    partition_lcc[node] *= -1

        # 4) Evaluate normalized frustration on original non-zero edges (multiplicity counts)
        edge_list = []
        for i in range(remapped_lcc_edge_index.size(1)):
            u = remapped_lcc_edge_index[0, i].item()
            v = remapped_lcc_edge_index[1, i].item()
            w = signed_lcc_edge_labels[i].item()
            edge_list.append((min(u, v), max(u, v), w))
        edge_list.sort()

        all_u, all_v, all_lbl = [], [], []
        for (u, v, w) in edge_list:
            if w == 0:
                continue
            all_u.append(u)
            all_v.append(v)
            all_lbl.append(w)

        total_non_neutral = len(all_u)
        frustrated_edges = 0
        if total_non_neutral > 0:
            all_u_t = torch.tensor(all_u, device=device)
            all_v_t = torch.tensor(all_v, device=device)
            all_lbl_t = torch.tensor(all_lbl, device=device)
            is_pos = (all_lbl_t > 0)
            same_p = (partition_lcc[all_u_t] == partition_lcc[all_v_t])
            frustrated = (same_p & (~is_pos)) | ((~same_p) & (is_pos))
            frustrated_edges = int(frustrated.sum().item())

        fr_index_norm = float(frustrated_edges) / float(total_non_neutral) if total_non_neutral > 0 else 0.0

        if fr_index_norm < best_frust_norm - 1e-12:
            best_frust_norm = fr_index_norm
            best_partition_lcc = partition_lcc.clone()
            best_iterations = iteration_count
            best_restart_idx = restart_idx

    # 5) Map best LCC partition back to the full graph
    full_graph_partition[lcc_original_node_ids] = best_partition_lcc.to(device).float()

    meta_info = {
        'status': 'used_frustration',
        'frustration_index': best_frust_norm,
        'iterations': best_iterations,
        'restart_used': best_restart_idx,
        'init': init,
        'seed': seed,
        'n_restarts': n_restarts
    }

    return (
        full_graph_partition,
        lcc_original_node_ids,
        remapped_lcc_edge_index,
        signed_lcc_edge_labels,
        component_size,
        meta_info
    )



def compute_matrix_inv_sqrt(matrix, epsilon=1e-6):
    """
    Compute the inverse square root of a matrix more robustly.

    Args:
        matrix: Input matrix (should be positive definite)
        epsilon: Small value for numerical stability

    Returns:
        inv_sqrt: The inverse square root of the matrix
    """
    eigenvals, eigenvecs = torch.linalg.eigh(matrix)



    # Threshold eigenvalues for stability
    eigenvals = torch.clamp(eigenvals, min=epsilon)

    # Compute inverse square root
    inv_sqrt = eigenvecs @ torch.diag(1.0 / torch.sqrt(eigenvals)) @ eigenvecs.T

    # Check for NaN or Inf values
    if torch.isnan(inv_sqrt).any() or torch.isinf(inv_sqrt).any():
        print("WARNING: NaN or Inf values in matrix_inv_sqrt")

    return inv_sqrt



def compute_signed_random_walk_polarization(edge_index, edge_attr, num_nodes, markov_time=3.0, seed=22):
    """
    Compute polarization score based on signed random walk as described in the POLE paper.

    Args:
        edge_index: Tensor of shape [2, num_edges] with edge indices
        edge_attr: Tensor of shape [num_edges] with edge labels (-1, 0, 1)
        num_nodes: Number of nodes in the graph
        markov_time: Markov time parameter for random walk (default: 3.0)
        seed: Random seed for reproducibility (default: 22)

    Returns:
        polarization_score: Graph-level polarization score between 0 and 1
    """


    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move tensors to device if they're not already there
    if edge_index.device != device:
        edge_index = edge_index.to(device)
    if edge_attr.device != device:
        edge_attr = edge_attr.to(device)

    signed_labels = edge_attr.float()

    # Create signed adjacency matrix (A) and degree matrix (D)
    A = torch.zeros((num_nodes, num_nodes), device=device)

    # Build the adjacency matrix
    for i in range(edge_index.size(1)):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        value = signed_labels[i].item()
        A[u, v] = value
        A[v, u] = value  # Ensure symmetry

    # Create absolute adjacency matrix for unsigned calculations
    A_abs = torch.abs(A)

    # Calculate degree matrix D using absolute values of edges
    degree_vector = torch.sum(A_abs, dim=1)
    D_inv = torch.zeros_like(A)

    # Avoid division by zero for isolated nodes
    non_zero_mask = degree_vector > 0
    D_inv[non_zero_mask, non_zero_mask] = 1.0 / degree_vector[non_zero_mask]

    # Calculate normalized Laplacian matrices for signed and unsigned versions
    # L = I - D^(-1)A
    I = torch.eye(num_nodes, device=device)
    L_signed = I - torch.matmul(D_inv, A)
    L_unsigned = I - torch.matmul(D_inv, A_abs)

    # Convert to numpy for matrix exponential (faster on CPU for small/medium matrices)
    L_signed_np = L_signed.cpu().numpy()
    L_unsigned_np = L_unsigned.cpu().numpy()

    # Calculate continuous time random walk transition matrices
    # M(t) = exp(-(I - D^(-1)A)t)
    M_signed = linalg.expm(-L_signed_np * markov_time)
    M_unsigned = linalg.expm(-L_unsigned_np * markov_time)

    # Compute node-level polarization as correlation between signed and unsigned transitions
    node_polarization_scores = []

    for node in range(num_nodes):
        # Skip isolated nodes
        if degree_vector[node] == 0:
            continue

        signed_transitions = M_signed[:, node]
        unsigned_transitions = M_unsigned[:, node]

        # Calculate correlation coefficient
        corr = np.corrcoef(signed_transitions, unsigned_transitions)[0, 1]
        node_polarization_scores.append(corr)

    # Compute graph-level polarization as mean of node-level polarization
    if len(node_polarization_scores) > 0:
        graph_polarization = sum(node_polarization_scores) / len(node_polarization_scores)
        return float(graph_polarization)
    else:
        return 0.0



def compute_graph_polarity_unsigned_alignment_p_n_separation(
        edge_index,
        edge_attr,
        num_nodes,
        num_iterations_signed=200,  # For signed walk
        num_iterations_unsigned=200,  # For unsigned walk
        alpha_signed=1.0,  # Parameter for signed walk (e.g., p_w for weak walk)
        beta_unsigned=0.85,  # Continuation probability for unsigned RWR
        signed_walk_type='weak',  # 'weak' or 'strong'
        seed=None
):
    """
    Computes graph polarity.
    Polarization is high if positive walker distribution aligns with unsigned
    walker distribution AND positive/negative walker distributions are distinct.
    Uses Total Variation Distance (TVD) for P/N distinctness.

    Args:
        edge_index: Array-like of shape [2, num_edges] with edge indices.
        edge_attr: Array-like of shape [num_edges] with edge signs (-1 or 1).
        num_nodes: Total number of nodes in the graph.
        num_iterations_signed (int): Iterations for the signed random walk.
        num_iterations_unsigned (int): Iterations for the unsigned RWR.
        alpha_signed (float): Parameter for signed walk.
                              For weak walk (p_w from paper, e.g., 1.0 for parameter-free).
                              For strong walk (p_s continuation prob, e.g., 0.85).
        beta_unsigned (float): Continuation probability for unsigned RWR (e.g., 0.85).
        signed_walk_type (str): Type of signed walk ('weak' or 'strong').
        seed (int, optional): Random seed for numpy.

    Returns:
        float: Graph-level polarity score (between 0 and 1).
    """
    if seed is not None:
        np.random.seed(seed)

    edge_index_np = np.asarray(edge_index)
    edge_attr_np = np.asarray(edge_attr).flatten()

    if num_nodes == 0:
        return 0.0

    # --- 1. Construct Raw Adjacency Matrices (A_p_raw, A_n_raw) ---
    A_p_raw = np.zeros((num_nodes, num_nodes), dtype=float)
    A_n_raw = np.zeros((num_nodes, num_nodes), dtype=float)
    if edge_index_np.ndim == 2 and edge_index_np.shape[0] == 2 and edge_index_np.shape[1] > 0:
        for i in range(edge_index_np.shape[1]):
            if abs(edge_attr_np[i].item()) < 0.001:
                continue
            u, v = int(edge_index_np[0, i]), int(edge_index_np[1, i])
            sign_or_weight = edge_attr_np[i]  # This is now a continuous float
            if sign_or_weight > 0:
                A_p_raw[u, v] = sign_or_weight
                A_p_raw[v, u] = sign_or_weight
            elif sign_or_weight < 0:
                A_n_raw[u, v] = abs(sign_or_weight)
                A_n_raw[v, u] = abs(sign_or_weight)
    elif edge_index_np.shape[1] == 0 and num_nodes > 0:
        pass
    elif num_nodes > 0:
        print("Warning: edge_index might be malformed.")

    # --- 2. Calculate Components for Signed Walk (T_plus_norm, T_minus_norm) ---
    degrees_val_signed = A_p_raw.sum(axis=1) + A_n_raw.sum(axis=1)
    T_plus_norm = np.zeros_like(A_p_raw, dtype=float)
    T_minus_norm = np.zeros_like(A_n_raw, dtype=float)
    active_node_indices = []
    for i in range(num_nodes):
        if degrees_val_signed[i] > 0:
            T_plus_norm[i, :] = A_p_raw[i, :] / degrees_val_signed[i]
            T_minus_norm[i, :] = A_n_raw[i, :] / degrees_val_signed[i]
            active_node_indices.append(i)
    if not active_node_indices: return 0.0

    # --- Construct One-Step Signed Walk Transition Matrix ---
    if signed_walk_type == 'weak':
        T_signed_matrix = np.block([[T_plus_norm, T_minus_norm],
                                    [np.zeros((num_nodes, num_nodes)), T_plus_norm]])
    elif signed_walk_type == 'strong':
        T_signed_matrix = np.block([[T_plus_norm, T_minus_norm],
                                    [T_minus_norm, T_plus_norm]])
    else:
        raise ValueError("signed_walk_type must be 'weak' or 'strong'")

    # --- 3. Prepare for Unsigned Random Walk ---
    A_unsigned = A_p_raw + A_n_raw
    degrees_val_unsigned = A_unsigned.sum(axis=1)
    T_u_matrix = np.zeros_like(A_unsigned, dtype=float)
    for i in range(num_nodes):
        if degrees_val_unsigned[i] > 0:
            T_u_matrix[i, :] = A_unsigned[i, :] / degrees_val_unsigned[i]

    node_polarity_scores = []

    # --- 4. Loop through each active starting node ---
    for i in active_node_indices:
        # --- 4a. Unsigned Random Walk with Restart (to get U_i_vector) ---
        e_i_unsigned_start = np.zeros((1, num_nodes))
        e_i_unsigned_start[0, i] = 1.0
        U_current = e_i_unsigned_start.copy()
        for _ in range(num_iterations_unsigned):
            U_next_step = (1 - beta_unsigned) * e_i_unsigned_start + \
                          beta_unsigned * np.matmul(U_current, T_u_matrix)
            # Consider adding convergence check for U_current if performance is an issue
            if np.allclose(U_current, U_next_step, atol=1e-7):  # Basic convergence check
                U_current = U_next_step
                break
            U_current = U_next_step
        U_i_vector = U_current.flatten()

        # --- 4b. Signed Random Walk (to get P_i_vector, N_i_vector) ---
        e_i_signed_start = np.zeros((1, 2 * num_nodes))
        e_i_signed_start[0, i] = 1.0  # Start positive
        v_current_signed = e_i_signed_start.copy()

        for _ in range(num_iterations_signed):
            if signed_walk_type == 'weak':
                # Weak walk update (p_w = alpha_signed)
                # u_k = (1 - sum(p_w * u_{k-1} @ T_w)) * e_x + (p_w * u_{k-1} @ T_w)
                term_pwuT = alpha_signed * np.matmul(v_current_signed, T_signed_matrix)
                sum_term_pwuT = term_pwuT.sum()
                # Ensure restart probability coefficient is non-negative and sums to 1 overall
                restart_mass_coeff = 1.0 - sum_term_pwuT
                restart_mass_coeff = max(0.0, restart_mass_coeff) if alpha_signed == 1.0 else (
                                                                                                          alpha_signed - sum_term_pwuT) / alpha_signed  # Adjust if alpha!=1
                # Simplified for alpha_signed = p_w:
                # The (1-sum(p_w uT)) part correctly defines the mass for e_x if p_w uT is the second term
                v_next_step_signed = restart_mass_coeff * e_i_signed_start + term_pwuT

            elif signed_walk_type == 'strong':
                # Strong walk update (p_s = alpha_signed)
                # u_k = (1-p_s)e_x + p_s * u_{k-1} @ T_s
                u_after_step = np.matmul(v_current_signed, T_signed_matrix)
                v_next_step_signed = (1 - alpha_signed) * e_i_signed_start + \
                                     alpha_signed * u_after_step

            # Basic convergence check for signed walk
            if np.allclose(v_current_signed, v_next_step_signed, atol=1e-7):
                v_current_signed = v_next_step_signed
                break
            v_current_signed = v_next_step_signed

        u_final_signed = v_current_signed
        P_i_vector = u_final_signed[0, 0:num_nodes]
        N_i_vector = u_final_signed[0, num_nodes:(2 * num_nodes)]

        # --- 4c. Calculate Intermediate Values for Node Score ---
        # corr_PU = 0.0
        # # Ensure standard deviation is not zero for correlation calculation
        # if np.std(P_i_vector) > 1e-7 and np.std(U_i_vector) > 1e-7:
        #     corr_PU_val, _ = pearsonr(P_i_vector, U_i_vector)
        #     corr_PU = 0.0 if np.isnan(corr_PU_val) else corr_PU_val
        #
        # rectified_corr_PU = max(0, corr_PU)
        #
        # # Calculate Total Variation Distance (TVD) between P_i_vector and N_i_vector
        # tvd_PN = 0.6 * np.sum(np.abs(P_i_vector - N_i_vector))
        #
        # # --- 4d. Calculate Node-Level Polarity Score ---
        # node_score = rectified_corr_PU * tvd_PN  # Method S_D(i)

        P = np.clip(P_i_vector, 1e-12, None)
        N = np.clip(N_i_vector, 1e-12, None)

        P = P / P.sum()
        N = N / N.sum()

        jsd = jensenshannon(P, N, base=2.0)
        node_score = float(jsd ** 2)
        node_polarity_scores.append(node_score)

    # --- 5. Graph-level Polarity Score ---
    if not node_polarity_scores:
        return 0.0

    graph_polarity_score = sum(node_polarity_scores) / len(node_polarity_scores)

    return float(graph_polarity_score)


# import torch # If handling PyTorch tensor inputs explicitly

def compute_graph_polarity_strong_walk(
        edge_index,  # Expected: 2xNumEdges (numpy array or tensor)
        edge_attr,  # Expected: NumEdges (numpy array or tensor, values -1 or 1)
        num_nodes,  # Integer
        num_iterations=100,
        alpha=0.85,  # Continuation probability (p_s in the paper, 1-teleport_prob)
        seed=None
):
    """
    Computes graph polarity using the strong random walk method.

    Args:
        edge_index: Array/tensor of shape [2, num_edges] with edge indices.
        edge_attr: Array/tensor of shape [num_edges] with edge signs (-1 or 1).
        num_nodes: Total number of nodes in the graph.
        num_iterations (int): Number of iterations for the random walk simulation.
        alpha (float): Continuation probability for the walk (p_s).
                       (1-alpha) is the teleportation probability.
        seed (int, optional): Random seed for numpy.

    Returns:
        float: Graph-level polarity score (between 0 and 1).
    """
    if seed is not None:
        np.random.seed(seed)

    # --- Convert PyTorch tensors to NumPy arrays (if necessary) ---
    # (Similar to the weak walk function, assume inputs are/become NumPy by this point)
    edge_index_np = np.asarray(edge_index)
    edge_attr_np = np.asarray(edge_attr).flatten()

    if num_nodes == 0:
        return 0.0

    # --- 1. Construct Raw Adjacency Matrices (A_p_raw, A_n_raw) ---
    # (This logic is the same as in compute_graph_polarity_from_tensors)
    A_p_raw = np.zeros((num_nodes, num_nodes), dtype=float)
    A_n_raw = np.zeros((num_nodes, num_nodes), dtype=float)

    if edge_index_np.shape[1] > 0:  # If there are edges
        for i in range(edge_index_np.shape[1]):
            u, v = int(edge_index_np[0, i]), int(edge_index_np[1, i])
            sign = edge_attr_np[i]
            if sign == 1:
                A_p_raw[u, v] = 1.0
                A_p_raw[v, u] = 1.0
            elif sign == -1:
                A_n_raw[u, v] = 1.0
                A_n_raw[v, u] = 1.0

    # --- 2. Calculate Degrees and Normalized Transition Components (T_plus_norm, T_minus_norm) ---
    # (This logic is the same as in compute_graph_polarity_from_tensors)
    degrees_val = A_p_raw.sum(axis=1) + A_n_raw.sum(axis=1)

    T_plus_norm = np.zeros_like(A_p_raw, dtype=float)
    T_minus_norm = np.zeros_like(A_n_raw, dtype=float)

    active_node_indices = []
    for i in range(num_nodes):
        if degrees_val[i] > 0:
            T_plus_norm[i, :] = A_p_raw[i, :] / degrees_val[i]
            T_minus_norm[i, :] = A_n_raw[i, :] / degrees_val[i]
            active_node_indices.append(i)

    if not active_node_indices:
        return 0.0

    # --- 3. Construct One-Step Strong Walk Transition Matrix (T_strong_matrix) ---
    T_strong_matrix = np.block([[T_plus_norm, T_minus_norm],
                                [T_minus_norm, T_plus_norm]])  # Key difference from weak walk

    node_sign_affinities = []

    # --- 4. Simulate Strong Walk with Teleportation ---
    for i in active_node_indices:  # Iterate only over non-isolated starting nodes
        # Initial state: walker starts at node i in a positive state
        u_prev = np.zeros((1, 2 * num_nodes))
        u_prev[0, i] = 1.0

        # Restart state: teleport back to node i as a positive walker
        e_start_positive = np.zeros((1, 2 * num_nodes))
        e_start_positive[0, i] = 1.0

        for _ in range(num_iterations):
            # Perform one step of the random walk
            u_after_step = np.matmul(u_prev, T_strong_matrix)

            # Apply teleportation (Equation 13 from the paper)
            # alpha is p_s (continuation probability)
            # (1 - alpha) is teleportation probability
            u_curr = (1 - alpha) * e_start_positive + alpha * u_after_step
            u_prev = u_curr

        u_final = u_prev

        # --- 5. Calculate Node-level Sign Affinity ---
        sum_P_i = u_final[0, 0:num_nodes].sum()

        # Clamp sum_P_i for robustness before calculating sign_affinity
        sum_P_i_clamped = np.clip(sum_P_i, 0.0, 1.0)
        sign_affinity_score = 2 * sum_P_i_clamped - 1.0
        node_sign_affinities.append(sign_affinity_score)

    if not node_sign_affinities:
        return 0.0

    # --- 6. Graph-level Polarity Score ---
    graph_polarity = sum(abs(sa) for sa in node_sign_affinities) / len(node_sign_affinities)

    return float(graph_polarity)

def compute_triadic_degree_of_balance(edge_index, edge_attr, num_nodes):
    """
    Computes the degree of balance based on 3-cycles (triangles).
    Degree of Balance (triadic) = (number of positive 3-cycles) / (total number of 3-cycles)
    A 3-cycle is positive if it has 0 or 2 negative edges.

    Args:
        edge_index: Tensor of shape [2, num_edges] with edge indices.
                    Assumes an undirected graph where each edge (u,v) might appear once
                    or as (u,v) and (v,u). The NetworkX conversion will handle this.
        edge_attr: Tensor of shape [num_edges] with edge labels {-1,0,1}.
        num_nodes: Number of nodes in the graph.

    Returns:
        float: The triadic degree of balance (between 0 and 1), or NaN if no triangles.
    """
    if num_nodes < 3:
        return np.nan  # Or 0.0 or 1.0 depending on convention for no triangles

    # 1. Create a NetworkX graph to easily find cycles and get edge signs.
    # Store signs as +1 or -1 for easier product calculation.
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))

    # We need a way to quickly get the sign of an edge between two nodes
    # Build an adjacency matrix with signs, or store signs in the graph
    # Using edge attributes in NetworkX graph is cleaner for cycle traversal


    # Create a dictionary to store signs for unique edges (u,v) where u < v
    edge_signs_dict = {}
    processed_edges = set()

    for i in range(edge_index.size(1)):
        if abs(edge_attr[i].item()) < 0.001:
            continue
        u, v = sorted((edge_index[0, i].item(), edge_index[1, i].item()))  # Canonical edge

        # Only process each undirected edge once
        if (u, v) in processed_edges:
            continue
        processed_edges.add((u, v))

        attr_val = edge_attr[i].item()
        sign = 0  # Default for neutral or unhandled
        if attr_val > 0:  # +1 sign
            sign = 1
        elif attr_val < 0:  # -1 sign
            sign = -1

        if sign != 0:  # Only add edges with definite +1 or -1 sign
            G.add_edge(u, v, sign=sign)

    if G.number_of_edges() == 0:
        return np.nan

    num_positive_triangles = 0
    total_triangles = 0

    # Iterate through all nodes to find triangles involving that node
    # This method counts each triangle 3 times, so we'll divide by 3 later if needed,
    # but for ratio, it cancels out if using nx.triangles() which gives total count.
    # A simpler way: iterate all combinations of 3 nodes

    # Using nx.simple_cycles which is more general but can be slow.
    # For just triangles, there are more direct ways.
    # nx.triangles(G) gives the number of triangles each node is part of.
    # sum(nx.triangles(G).values()) / 3 gives the total number of triangles.

    # Let's find all unique triangles
    unique_triangles_found = set()

    for n1 in G.nodes():
        # Find neighbors of n1
        neighbors_n1 = list(G.neighbors(n1))
        if len(neighbors_n1) < 2:
            continue

        # Find pairs of neighbors of n1
        for n2, n3 in combinations(neighbors_n1, 2):
            # Check if n2 and n3 are connected to form a triangle with n1
            if G.has_edge(n2, n3):
                # Found a triangle (n1, n2, n3)
                # Sort nodes to store uniquely and avoid processing duplicates
                triangle = tuple(sorted((n1, n2, n3)))

                if triangle not in unique_triangles_found:
                    unique_triangles_found.add(triangle)
                    total_triangles += 1

                    # Get signs of the three edges
                    sign12 = G[n1][n2]['sign']
                    sign23 = G[n2][n3]['sign']
                    sign13 = G[n1][n3]['sign']  # or G[n3][n1]

                    product_of_signs = sign12 * sign23 * sign13

                    # A triangle is positive (balanced) if product of signs is positive
                    # (0 or 2 negative edges)
                    if product_of_signs > 0:
                        num_positive_triangles += 1

    if total_triangles == 0:
        return np.nan  # Or 1.0 if convention is "perfectly balanced if no imbalanced structures"
        # Or 0.0 if "no evidence of balance". NaN is safest.

    degree_of_balance = num_positive_triangles / total_triangles
    return degree_of_balance




def compute_weighted_triadic_degree_of_balance(edge_index, edge_attr, num_nodes):
    """
    Computes the degree of balance based on 3-cycles (triangles),
    using continuous edge weights.
    WTB = sum(w_ij * w_jk * w_ki) / sum(|w_ij * w_jk * w_ki|)

    Args:
        edge_index: Tensor of shape [2, num_edges] with edge indices.
        edge_attr: Tensor of shape [num_edges] with continuous edge weights.
                   (e.g., from -1.0 to +1.0).
        num_nodes: Number of nodes in the graph.

    Returns:
        float: The weighted triadic degree of balance (between -1 and 1),
               or NaN if no triangles with non-zero product of weights.
               Optionally, can be scaled to [0,1].
    """
    if num_nodes < 3:
        return np.nan

    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))

    processed_edges = set()
    for i in range(edge_index.size(1)):
        u, v = sorted((edge_index[0, i].item(), edge_index[1, i].item()))
        if (u, v) in processed_edges:
            continue
        processed_edges.add((u, v))

        weight = edge_attr[i].item()

        # Decide if zero-weight edges should be added or not.
        # If added, triangles with them will have zero intensity.
        # If not added, they simply don't form triangles.
        # Let's assume we only care about triangles formed by non-zero weight edges
        # for calculating intensity.
        if weight != 0.0:  # Or abs(weight) > some_small_epsilon
            G.add_edge(u, v, weight=weight)

    if G.number_of_edges() < 3:  # Need at least 3 edges to form a triangle
        return np.nan

    sum_signed_intensities = 0.0
    sum_absolute_intensities = 0.0

    unique_triangles_found = set()

    for n1 in G.nodes():
        neighbors_n1 = list(G.neighbors(n1))
        if len(neighbors_n1) < 2:
            continue

        for n2, n3 in combinations(neighbors_n1, 2):
            if G.has_edge(n2, n3):
                triangle_nodes = tuple(sorted((n1, n2, n3)))
                if triangle_nodes not in unique_triangles_found:
                    unique_triangles_found.add(triangle_nodes)

                    w12 = G[n1][n2]['weight']
                    w23 = G[n2][n3]['weight']
                    # For an undirected graph in NetworkX, edge n1-n3 might be stored as (n1,n3) or (n3,n1)
                    # but G[n1][n3] works.
                    w13 = G[n1][n3]['weight']

                    signed_intensity = w12 * w23 * w13

                    sum_signed_intensities += signed_intensity
                    sum_absolute_intensities += abs(signed_intensity)

    if sum_absolute_intensities == 0:
        # This happens if no triangles are formed, or all formed triangles
        # have at least one edge with weight ~0 (if they were allowed).
        return np.nan

    weighted_degree_of_balance = sum_signed_intensities / sum_absolute_intensities

    # To return a value in [0, 1] similar to the original function:
    # return (weighted_degree_of_balance + 1) / 2.0
    return weighted_degree_of_balance

def get_largest_component_signed_laplacian_partition(edge_index, edge_attr, num_nodes, epsilon=1e-6):
    """
    Computes SPONGE polarization partition for the LCC and maps it to the full graph.

    Args:
        edge_index: Full graph edge_index.
        edge_attr: (-1,0,1).
        num_nodes: Total number of nodes in the full graph.
        epsilon: Small value for numerical stability.

    Returns:
        full_graph_partition: Tensor of shape [num_nodes] with partition values (+1, -1, or 0 for non-LCC).
        lcc_original_node_ids: Tensor mapping remapped LCC indices to original node IDs.
        remapped_lcc_edge_index: Edge indices for LCC, remapped to 0..component_size-1.
        signed_lcc_edge_labels: Signed edge labels (-1,0,1) for LCC edges.
        component_size: Number of nodes in the LCC.
        meta_info: Additional information (e.g., eigenvalues for LCC).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    edge_index = edge_index.to(device)
    edge_attr = edge_attr.to(device)

    # 1. Find Largest Connected Component (LCC)
    # find_largest_connected_component returns:
    # - remapped_lcc_edge_index: Edge indices for LCC, nodes remapped to 0..component_size-1
    # - lcc_edge_attr_original: Original attributes (0,1,2) for edges in LCC
    # - lcc_original_node_ids: Mapping from remapped LCC indices back to original graph node IDs
    # - component_size: Number of nodes in LCC
    remapped_lcc_edge_index, lcc_edge_attr_original, lcc_original_node_ids, component_size = \
        find_largest_connected_component(edge_index, edge_attr, num_nodes)

    remapped_lcc_edge_index = remapped_lcc_edge_index.to(device)
    lcc_edge_attr_original = lcc_edge_attr_original.to(device)
    lcc_original_node_ids = lcc_original_node_ids.to(device)

    # Default partition: 0 for all nodes (especially non-LCC)
    full_graph_partition = torch.zeros(num_nodes, dtype=torch.float, device=device)

    if component_size <= 1:  # Or some other threshold like component_size < 3
        print(f"LCC too small ({component_size} nodes). Returning default partition and no LCC data for metrics.")
        # Return shape compatibility for metrics expecting LCC data
        signed_lcc_edge_labels = torch.tensor([], dtype=torch.float, device=device)
        if component_size == 1 and lcc_original_node_ids.numel() > 0:
            full_graph_partition[lcc_original_node_ids[0]] = 1.0  # Assign +1 to the single LCC node

        return full_graph_partition, lcc_original_node_ids, remapped_lcc_edge_index, \
            signed_lcc_edge_labels, component_size, {'eigenvalues': None, 'status': 'LCC too small'}

    # This conversion happens *after* LCC extraction, using LCC's specific edge attributes
    signed_lcc_edge_labels = lcc_edge_attr_original.float()

    # Sort LCC edges for deterministic processing (using remapped indices)
    edge_tuples = []
    for i in range(remapped_lcc_edge_index.size(1)):
        u = int(remapped_lcc_edge_index[0, i].item())  # remapped u
        v = int(remapped_lcc_edge_index[1, i].item())  # remapped v
        if u > v: u, v = v, u  # Canonical order for remapped indices
        label = signed_lcc_edge_labels[i].item()  # Use the just-converted signed label
        edge_tuples.append((u, v, label))

    edge_tuples.sort()  # Sorts by (u,v,label)

    # Reconstruct sorted remapped_lcc_edge_index and signed_lcc_edge_labels
    # This is mainly to ensure deterministic majority voting if multiple edges exist (already handled by edge_dict keying)
    # but also useful if any downstream task relies on this specific sorted order.
    # For SPONGE, the edge_dict handles multiple edges, so original remapped_lcc_edge_index is fine for it.
    # We'll use the original remapped_lcc_edge_index and its corresponding signed_lcc_edge_labels for A.

    # 2. Build signed adjacency matrix A_lcc for the LCC
    A_lcc = torch.zeros((component_size, component_size), device=device)
    edge_dict = {}  # Using remapped LCC indices as keys

    for i in range(remapped_lcc_edge_index.size(1)):
        u_remapped = int(remapped_lcc_edge_index[0, i].item())
        v_remapped = int(remapped_lcc_edge_index[1, i].item())
        label_val = signed_lcc_edge_labels[i].item()

        # Canonical ordering for dictionary key
        edge_pair_key = tuple(sorted((u_remapped, v_remapped)))

        if edge_pair_key in edge_dict:
            edge_dict[edge_pair_key].append(label_val)
        else:
            edge_dict[edge_pair_key] = [label_val]

    for (u_rem, v_rem), labels_list in edge_dict.items():
        # s = sum(labels_list)
        # majority_value = 0
        # if s > 0:
        #     majority_value = 1
        # elif s < 0:
        #     majority_value = -1
        # A_lcc[u_rem, v_rem] = majority_value
        # A_lcc[v_rem, u_rem] = majority_value
        accumulated_score = sum(labels_list)  # This is the sum of {-1, 0, 1} values
        A_lcc[u_rem, v_rem] = accumulated_score
        A_lcc[v_rem, u_rem] = accumulated_score  # Ensure symmetry

    A_lcc.diagonal().add_(epsilon)

    # 3. Compute SPONGE matrices for LCC
    A_plus = torch.where(A_lcc > 0, A_lcc, torch.zeros_like(A_lcc))
    A_minus = torch.where(A_lcc < 0, -A_lcc, torch.zeros_like(A_lcc))

    D_plus = torch.diag(A_plus.sum(1))
    D_minus = torch.diag(A_minus.sum(1))

    L_plus = D_plus - A_plus
    L_minus = D_minus - A_minus

    vol_plus = torch.sum(D_plus)
    vol_minus = torch.sum(D_minus)

    # tau_plus = vol_minus / (vol_plus + epsilon)
    # eta_est = 0.5  # SPONGE parameter
    # n_effective = component_size
    #
    # if n_effective <= 2 or (n_effective / 2 - eta_est) < epsilon:  # Avoid division by zero or unstable R
    #     R = 1.0  # Default R
    #     # print(f"Warning: n_effective ({n_effective}) for LCC is too small for R calculation. Defaulting R=1.")
    # else:
    #     R = ((n_effective / 2 - 1) + eta_est) / (n_effective / 2 - eta_est)
    #
    # alpha = 0.8  # SPONGE parameter
    # tau_minus = alpha * tau_plus * R

    # Follow the SPONGE formulation: tau_plus controls the relative importance of
    # the positive Laplacian on the right-hand side, while tau_minus down-weights
    # the negative Laplacian on the left.  Setting both to 1 (as the previous
    # placeholder implementation did) effectively ignores the volume imbalance
    # between positive and negative edges and can produce extremely large
    # generalized eigenvalues whenever one side is sparse.  We reinstate the
    # volume-aware scaling suggested in the paper and the original code comments.

    vol_plus_val = float(vol_plus.item())
    vol_minus_val = float(vol_minus.item())

    if vol_plus_val <= epsilon and vol_minus_val <= epsilon:
        tau_plus = tau_minus = 1.0
    else:
        tau_plus = vol_minus_val / (vol_plus_val + epsilon)

        # Estimate R as proposed in SPONGE: depends on half the component size
        # and an eta parameter controlling the expected signed imbalance.
        eta_est = 0.5
        n_effective = float(component_size)
        denom = (n_effective / 2.0) - eta_est
        if n_effective <= 2.0 or abs(denom) < epsilon:
            R = 1.0
        else:
            R = ((n_effective / 2.0) - 1.0 + eta_est) / denom

        alpha = 0.8  # continuation parameter from the paper (their default)
        tau_minus = alpha * tau_plus * R

        if not np.isfinite(tau_minus):
            tau_minus = 1.0
        if not np.isfinite(tau_plus):
            tau_plus = 1.0

    left_matrix = L_plus + tau_minus * D_minus
    right_matrix = L_minus + tau_plus * D_plus
    right_matrix += epsilon * torch.eye(component_size, device=device)

    right_matrix_inv_sqrt = compute_matrix_inv_sqrt(right_matrix, epsilon=epsilon)
    T = right_matrix_inv_sqrt @ left_matrix @ right_matrix_inv_sqrt

    # 4. Solve eigenproblem for LCC
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(T)
    except torch.linalg.LinAlgError as e:
        print(f"linalg.eigh failed for LCC: {e}. Returning default partition.")
        # full_graph_partition is already zeros, populate LCC nodes with a default (e.g. 1)
        full_graph_partition[lcc_original_node_ids] = 1.0
        return full_graph_partition, lcc_original_node_ids, remapped_lcc_edge_index, \
            signed_lcc_edge_labels, component_size, {'eigenvalues': None, 'status': f'linalg.eigh failed: {e}'}

    # Find smallest non-trivial eigenvalue/vector for LCC
    nonzero_idx = 0  # Default to the first one (smallest eigenvalue by eigh)
    for idx, eigval in enumerate(eigenvalues):
        if torch.abs(eigval) > epsilon:
            nonzero_idx = idx
            break

    v_transformed = eigenvectors[:, nonzero_idx]
    v_lcc = right_matrix_inv_sqrt @ v_transformed  # Partition vector for LCC nodes (remapped)

    # 5. Compute discrete partition for LCC and map to full graph
    lcc_partition_values = torch.sign(v_lcc)

    # lcc_partition_values[torch.abs(v_lcc) < epsilon] = 0  # Resolve near-zero to 0

    full_graph_partition[lcc_original_node_ids] = lcc_partition_values

    meta_info = {
        'eigenvalues_lcc': eigenvalues.cpu().tolist(),
        'lcc_min_eig': eigenvalues.min().item(),
        'lcc_max_eig': eigenvalues.max().item(),
        'lcc_small_eig_count': torch.sum(eigenvalues < epsilon).item()
    }
    print(f"LCC Eigenvalues for SPONGE - min: {meta_info['lcc_min_eig']}, max: {meta_info['lcc_max_eig']}")
    print(f"LCC Number of small eigenvalues (<{epsilon}): {meta_info['lcc_small_eig_count']}")

    pos_count = torch.sum(full_graph_partition == 1).item()
    neg_count = torch.sum(full_graph_partition == -1).item()
    neutral_count = torch.sum(full_graph_partition == 0).item()
    print(f"Partition distribution from SPONGE: +1: {pos_count}, -1: {neg_count}, 0: {neutral_count}")

    return full_graph_partition, lcc_original_node_ids, remapped_lcc_edge_index, \
        signed_lcc_edge_labels, component_size, meta_info


def compute_edge_agreement_for_lcc(lcc_remapped_edge_index, lcc_signed_labels, lcc_partition_values):
    """
    Compute edge agreement ratio for the LCC.
    Args:
        lcc_remapped_edge_index: Edge indices for LCC, remapped to 0..component_size-1.
        lcc_signed_labels: Signed edge labels (-1,0,1) for LCC edges.
        lcc_partition_values: Partition values (+1,-1) for nodes in LCC (size component_size).
    """
    if lcc_remapped_edge_index.numel() == 0 or lcc_partition_values.numel() == 0:
        return 0.0

    total_relevant_edges = 0
    consistent_edges = 0
    for i in range(lcc_remapped_edge_index.shape[1]):
        u_lcc = lcc_remapped_edge_index[0, i].item()  # remapped LCC index
        v_lcc = lcc_remapped_edge_index[1, i].item()  # remapped LCC index

        edge_sign = lcc_signed_labels[i].item()
        if edge_sign == 0:  # Skip neutral edges
            continue

        # Partition values are for LCC nodes, already indexed correctly
        part_u = lcc_partition_values[u_lcc].item()
        part_v = lcc_partition_values[v_lcc].item()

        if part_u == 0 or part_v == 0:  # Should not happen if lcc_partition_values are only for LCC
            continue

        total_relevant_edges += 1
        if edge_sign * (part_u * part_v) > 0:
            consistent_edges += 1

    return consistent_edges / total_relevant_edges if total_relevant_edges > 0 else 0.0


def compute_signed_modularity_for_lcc(lcc_remapped_edge_index, lcc_signed_labels,
                                      lcc_partition_values, component_size, epsilon=1e-8):
    """
    Compute signed modularity for the LCC given its partition.
    Args:
        lcc_remapped_edge_index: Edge indices for LCC, remapped to 0..component_size-1.
        lcc_signed_labels: Signed edge labels (-1,0,1) for LCC edges.
        lcc_partition_values: Partition values (+1,-1, potentially 0 if allowed) for LCC nodes.
        component_size: Number of nodes in the LCC.
        epsilon: Small constant for numerical stability.
    """
    if component_size == 0 or lcc_remapped_edge_index.numel() == 0:
        return 0.0

    device = lcc_remapped_edge_index.device

    # Build Adjacency matrix A_lcc for the LCC
    A_lcc = torch.zeros((component_size, component_size), device=device)
    for i in range(lcc_remapped_edge_index.size(1)):
        u_lcc, v_lcc = lcc_remapped_edge_index[0, i].item(), lcc_remapped_edge_index[1, i].item()
        A_lcc[u_lcc, v_lcc] = lcc_signed_labels[i].item()
        A_lcc[v_lcc, u_lcc] = lcc_signed_labels[i].item()  # Ensure symmetry for LCC

    # Calculate degrees for LCC nodes
    pos_degree_lcc = torch.sum(torch.where(A_lcc > 0, A_lcc, torch.zeros_like(A_lcc)), dim=1)
    neg_degree_lcc = torch.sum(torch.where(A_lcc < 0, -A_lcc, torch.zeros_like(A_lcc)), dim=1)

    total_pos_strength_lcc = torch.sum(pos_degree_lcc) / 2.0  # m+
    total_neg_strength_lcc = torch.sum(neg_degree_lcc) / 2.0  # m-

    Q_signed = 0.0
    for i in range(component_size):
        for j in range(component_size):
            # Only consider pairs in the same community based on lcc_partition_values
            if lcc_partition_values[i] == lcc_partition_values[j] and lcc_partition_values[i] != 0:
                # Contribution from positive edges
                if total_pos_strength_lcc > epsilon:
                    Q_signed += (A_lcc[i, j] > 0).float() * (
                                1.0 - (pos_degree_lcc[i] * pos_degree_lcc[j]) / (2 * total_pos_strength_lcc))
                # Contribution from negative edges (term is (A_ij - (d_i^- d_j^-)/(2m^-)))
                # but since A_ij is negative, and we want agreement, this becomes positive in sum
                # A common formulation: sum_{ij} [ (A_ij^+ - P_ij^+) + (A_ij^- - P_ij^-) ] * delta(c_i,c_j)
                # where P is expected null model. For signed modularity, it's often split.
                # Simpler: (1/2m) * sum (A_ij - (k_i k_j)/2m) * delta(c_i, c_j)
                # For signed networks, Gomez et al. 2009:
                # Q = 1/(2m+ + 2m-) * sum_{ij} [ (A_ij - (k_i^+ k_j^+ / 2m+ - k_i^- k_j^- / 2m-)) * delta(c_i, c_j) ]
                # This is complex. Let's use a common formulation where positive edges contribute positively
                # to modularity if intra-community, and negative edges contribute positively if inter-community.
                # Or, more simply, sum (A_ij - gamma * P_ij)delta(c_i,c_j).
                # The definition in your original `compute_signed_modularity` seems custom.
                # Let's use a simplified interpretation for LCC for now, similar to Newman-Girvan but accounting for sign.
                # If A_ij > 0 (positive edge):
                #   Q_signed += (A_lcc[i,j] - (pos_degree_lcc[i] * pos_degree_lcc[j]) / (2 * total_pos_strength_lcc + epsilon) )
                # If A_ij < 0 (negative edge): # This should be if nodes are in different communities
                # This needs a clear definition of signed modularity.
                # For now, let's assume the one from your original code, applied to LCC:
                # This part from your original code is a bit unusual:
                # pos_term = A[i, j] - (pos_degree[i] * pos_degree[j] / (2 * total_pos + epsilon))
                # neg_term = -A[i, j] - (neg_degree[i] * neg_degree[j] / (2 * total_neg + epsilon))
                # if A[i, j] > 0: Q += pos_term / (2 * total_pos + epsilon)
                # elif A[i, j] < 0: Q += neg_term / (2 * total_neg + epsilon)
                # This means for positive edges in same community, it adds (A_ij - P_ij)/2m+
                # For negative edges in same community, it adds (-A_ij - P_ij)/2m-
                # This formulation might penalize negative intra-cluster edges.

                # Using the structure from your original code:
                if A_lcc[i, j] > 0:
                    if total_pos_strength_lcc > epsilon:
                        Q_signed += (A_lcc[i, j] - (
                                    pos_degree_lcc[i] * pos_degree_lcc[j] / (2 * total_pos_strength_lcc))) / (
                                                2 * total_pos_strength_lcc)
                elif A_lcc[i, j] < 0:  # A_lcc[i,j] is negative
                    if total_neg_strength_lcc > epsilon:
                        # Original: neg_term = -A[i,j] - expected_neg_links
                        # then Q += neg_term / (2*m^-)
                        # So, (-A_lcc[i,j] - (neg_degree_lcc[i] * neg_degree_lcc[j] / (2*total_neg_strength_lcc))) / (2*total_neg_strength_lcc)
                        # This measures how much more "anti-link" density there is than expected for nodes in same community.
                        # A high value means many negative links within the same community, which is "bad" for polarization.
                        # Modularity usually rewards "good" structure.
                        # Let's use standard unsigned modularity on A+ and A- separately if definition is unclear.
                        # For now, sticking to the provided definition structure:
                        Q_signed += (-A_lcc[i, j] - (
                                    neg_degree_lcc[i] * neg_degree_lcc[j] / (2 * total_neg_strength_lcc))) / (
                                                2 * total_neg_strength_lcc)

    # The above Q calculation might need refinement based on the exact signed modularity definition desired.
    # A common one sums contributions from positive edges within communities and negative edges between communities.
    # If we use a simpler definition Q = (1/2m) * sum_ij (A_ij - P_ij) delta(ci,cj)
    # And define A_ij as +1 for positive, -1 for negative (ignoring neutral)
    # And P_ij = k_i k_j / 2m where k is sum of absolute weights.
    # This is not standard. For now, I'll keep Q_signed as sum of terms derived from your original.
    # The result might be difficult to interpret directly without a standard reference for that formula.

    # A more standard approach (e.g. Traag & Bruggeman 2009, or a variant from Gomez et al. 2009 for two communities):
    # Q_signed = 0.0
    # m_total_abs = total_pos_strength_lcc + total_neg_strength_lcc
    # if m_total_abs < epsilon: return 0.0
    # for i in range(component_size):
    #     for j in range(component_size):
    #         if lcc_partition_values[i] == lcc_partition_values[j] and lcc_partition_values[i] !=0: # same community
    #             Q_signed += A_lcc[i,j] # positive A_ij adds, negative A_ij subtracts
    #             # Expected part
    #             Q_signed -= (pos_degree_lcc[i]*pos_degree_lcc[j] - neg_degree_lcc[i]*neg_degree_lcc[j]) / (2*m_total_abs)
    # Q_signed /= (2*m_total_abs)
    # This above is one version. For simplicity, I'm commenting it out and using derived one.
    # The one derived from your code above actually is more complex and could be correct in some context.

    return Q_signed.item() if isinstance(Q_signed, torch.Tensor) else Q_signed

def compute_signed_network_homophily_for_lcc(
        lcc_remapped_edge_index,
        lcc_signed_labels,
        component_size,
        lcc_partition_values,
        lcc_original_node_ids  # New argument to map scores back to original IDs
):
    """
    Computes node-level and graph-level signed homophily scores for the LCC,
    adapting the structural homophily definitions for signed networks.

    Node-level h(v) = (positive_intra_community_ties_of_v) / (total_non_neutral_ties_of_v)
    Graph-level H = (sum_v positive_intra_community_ties_of_v) / (sum_v total_non_neutral_ties_of_v)
                     where sums are over relevant nodes in LCC.

    Args:
        lcc_remapped_edge_index: Edge indices for LCC, remapped to 0..component_size-1.
        lcc_signed_labels: Signed edge labels (-1,0,1) for LCC edges.
        component_size: Number of nodes in the LCC.
        lcc_partition_values: Partition values (+1,-1, or 0) for LCC nodes (remapped indices).
        lcc_original_node_ids: Tensor mapping remapped LCC indices to original graph node IDs.

    Returns:
        tuple: (node_level_homophily_scores_dict, graph_level_homophily_score)
               node_level_homophily_scores_dict (dict): {original_node_id: score} for LCC nodes.
               graph_level_homophily_score (float): The graph-level signed homophily for LCC.
    """
    if component_size == 0 or lcc_remapped_edge_index.numel() == 0:
        return {}, 0.0

    device = lcc_remapped_edge_index.device

    # Build a symmetric adjacency list for LCC nodes (remapped indices)
    # adj_lcc_symmetric[u] will be a list of tuples (neighbor_node_lcc_idx, sign_value)
    adj_lcc_symmetric = [[] for _ in range(component_size)]
    for i in range(lcc_remapped_edge_index.size(1)):
        u_lcc, v_lcc = lcc_remapped_edge_index[0, i].item(), lcc_remapped_edge_index[1, i].item()
        sign = lcc_signed_labels[i].item()
        if sign != 0:  # Only consider non-neutral edges
            adj_lcc_symmetric[u_lcc].append((v_lcc, sign))
            if u_lcc != v_lcc:  # Avoid double-adding self-loops if they were to exist and be non-neutral
                adj_lcc_symmetric[v_lcc].append((u_lcc, sign))

    node_level_homophily_scores_dict = {}
    total_sum_positive_intra_community_ties = 0.0
    total_sum_non_neutral_ties = 0.0

    for u_idx_lcc in range(component_size):
        original_node_id = lcc_original_node_ids[u_idx_lcc].item()
        u_community_id = lcc_partition_values[u_idx_lcc].item()

        current_node_positive_intra_community_ties = 0

        # Iterate over neighbors of u_idx_lcc from the symmetric adjacency list
        # Use a set to count unique neighbors if adj_lcc_symmetric might have duplicates from its construction
        # (though the current construction avoids trivial duplicates from single edge list processing)
        # For degree calculation, len(adj_lcc_symmetric[u_idx_lcc]) should be correct.

        processed_neighbors_for_degree = set()  # To correctly count degree if an edge (u,v) appears multiple times in edge_index leading to multiple entries in adj_lcc_symmetric for same neighbor.
        # However, standard degree is just number of incident edges.
        # The current adj_lcc_symmetric construction counts each edge end.

        # The number of entries in adj_lcc_symmetric[u_idx_lcc] IS the non-neutral degree.
        current_node_total_non_neutral_ties = len(adj_lcc_symmetric[u_idx_lcc])

        for neighbor_idx_lcc, edge_sign in adj_lcc_symmetric[u_idx_lcc]:
            # current_node_total_non_neutral_ties is already set by len()

            if u_community_id == 0:  # Node u is not in a primary community
                continue  # Its positive_intra_community_ties will be 0

            neighbor_community_id = lcc_partition_values[neighbor_idx_lcc].item()
            if edge_sign > 0 and neighbor_community_id == u_community_id:
                current_node_positive_intra_community_ties += 1

        node_score = 0.0
        if current_node_total_non_neutral_ties > 0:
            node_score = current_node_positive_intra_community_ties / current_node_total_non_neutral_ties

        node_level_homophily_scores_dict[original_node_id] = node_score

        # For graph-level H, sum numerators and denominators for nodes in a primary group
        if u_community_id != 0:
            total_sum_positive_intra_community_ties += current_node_positive_intra_community_ties
            total_sum_non_neutral_ties += current_node_total_non_neutral_ties

    if total_sum_non_neutral_ties > 0:
        graph_level_homophily_score = total_sum_positive_intra_community_ties / total_sum_non_neutral_ties
    else:  # Handle case where all LCC nodes have partition 0 or no non-neutral ties
        # If only nodes with partition 0 exist, sums will be 0.
        # If nodes exist with partition !=0 but they have 0 non_neutral_ties, sums also 0.
        # This implies no structure to measure homophily on.
        graph_level_homophily_score = 0.0  # Or np.nan if that's preferred for undefined cases

    return node_level_homophily_scores_dict, graph_level_homophily_score

import math

def compute_signed_assortativity_for_lcc(
        lcc_remapped_edge_index,
        lcc_signed_weights,
        component_size,
        lcc_partition_values,
        lcc_original_node_ids
):
    """
    Computes node‐level and graph‐level signed‐assortativity (Pearson correlation
    between continuous edge weight and attribute similarity) for the LCC.

    Node‐level r(v) = Pearson correlation over neighbors w ∈ N(v) of:
         { s_{vw} ,  X_{vw} }
        where s_{vw} ∈ ℝ is the edge weight, and
              X_{vw} = +1 if comm(v) == comm(w), else –1.
    If a node has fewer than 2 neighbors, or zero variance in {s} or {X}, we set r(v)=0.0.

    Graph‐level R = Pearson correlation over non‐neutral edges (u,v) of:
         { s_{uv} ,  X_{uv} }
        where s_{uv} ∈ ℝ is the edge weight, and
              X_{uv} = +1 if comm(u) == comm(v), else –1.
    Edges where either endpoint has comm = 0 are excluded. If fewer than 2 edges remain,
    or zero variance in {s} or {X}, we set R = 0.0.

    Args:
        lcc_remapped_edge_index: LongTensor of shape (2, E), remapped node indices in [0..component_size-1].
        lcc_signed_weights:    Tensor of shape (E,), continuous weights (can be negative/positive).
        component_size:        int, number of nodes in the LCC.
        lcc_partition_values:  LongTensor of shape (component_size,), labels ∈ {–1, 0, +1}.
        lcc_original_node_ids: LongTensor of shape (component_size,), maps remapped index → original node ID.

    Returns:
        (node_level_scores_dict, graph_level_score)
          node_level_scores_dict: dict mapping original_node_id → r(v) ∈ [–1,1].
          graph_level_score: float, R ∈ [–1,1].
    """
    if component_size == 0 or lcc_remapped_edge_index.numel() == 0:
        return {}, 0.0

    # Step 1: Build adjacency list of non‐neutral edges (weights ≠ 0) for node‐level
    adj_lcc_symmetric = [[] for _ in range(component_size)]
    E = lcc_remapped_edge_index.size(1)

    for i in range(E):
        u = lcc_remapped_edge_index[0, i].item()
        v = lcc_remapped_edge_index[1, i].item()
        w_uv = lcc_signed_weights[i].item()
        # Consider only truly non‐zero weights
        if w_uv != 0.0:
            adj_lcc_symmetric[u].append((v, w_uv))
            if u != v:
                adj_lcc_symmetric[v].append((u, w_uv))

    node_level_scores_dict = {}

    # Step 2: Node‐level Pearson correlation for each node v
    for u_lcc in range(component_size):
        original_node_id = lcc_original_node_ids[u_lcc].item()
        comm_u = lcc_partition_values[u_lcc].item()

        # Gather all neighbor weights and attribute similarities
        neighbors = adj_lcc_symmetric[u_lcc]
        d_u = len(neighbors)

        # If node is unassigned (comm=0) or has fewer than 2 neighbors, r(v)=0.0
        if comm_u == 0 or d_u < 2:
            node_level_scores_dict[original_node_id] = 0.0
            continue

        # Build two lists: S = [s_1, ..., s_d], X = [X_1, ..., X_d]
        S_vals = []
        X_vals = []
        for (w_lcc, weight) in neighbors:
            comm_w = lcc_partition_values[w_lcc].item()
            # X = +1 if same community, else –1
            X = +1 if (comm_w == comm_u) else -1
            S_vals.append(weight)
            X_vals.append(X)

        # Compute means
        mean_s = sum(S_vals) / d_u
        mean_X = sum(X_vals) / d_u

        # Compute variances
        var_s = sum((sv - mean_s) ** 2 for sv in S_vals) / d_u
        var_X = sum((xv - mean_X) ** 2 for xv in X_vals) / d_u

        # If either variance is zero, correlation undefined ⇒ set to 0.0
        if var_s == 0.0 or var_X == 0.0:
            node_level_scores_dict[original_node_id] = 0.0
            continue

        # Covariance = (1/d_u) * Σ_{i=1..d_u} [(s_i - mean_s)*(X_i - mean_X)]
        cov = sum((S_vals[i] - mean_s) * (X_vals[i] - mean_X) for i in range(d_u)) / d_u

        r_u = cov / math.sqrt(var_s * var_X)
        node_level_scores_dict[original_node_id] = r_u

    # Step 3: Graph‐level Pearson correlation over unique edges (u < v)
    s_all = []
    X_all = []
    for i in range(E):
        u = lcc_remapped_edge_index[0, i].item()
        v = lcc_remapped_edge_index[1, i].item()
        w_uv = lcc_signed_weights[i].item()
        if w_uv == 0.0:
            continue

        comm_u = lcc_partition_values[u].item()
        comm_v = lcc_partition_values[v].item()
        # Skip if either endpoint is unassigned
        if comm_u == 0 or comm_v == 0:
            continue

        # Compute attribute similarity for the edge
        X = +1 if (comm_u == comm_v) else -1
        s_all.append(w_uv)
        X_all.append(X)

    n_edges = len(s_all)
    if n_edges < 2:
        return node_level_scores_dict, 0.0

    mean_s_global = sum(s_all) / n_edges
    mean_X_global = sum(X_all) / n_edges

    var_s_global = sum((sv - mean_s_global) ** 2 for sv in s_all) / n_edges
    var_X_global = sum((xv - mean_X_global) ** 2 for xv in X_all) / n_edges

    if var_s_global == 0.0 or var_X_global == 0.0:
        return node_level_scores_dict, 0.0

    cov_global = sum((s_all[i] - mean_s_global) * (X_all[i] - mean_X_global)
                     for i in range(n_edges)) / n_edges

    graph_level_score = cov_global / math.sqrt(var_s_global * var_X_global)

    return node_level_scores_dict, graph_level_score


import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def visualize_signed_graph(edge_index, edge_attr, communities, num_nodes, title="Signed Graph", eta=None):
    """
    Draws a signed, node‐colored graph using NetworkX + Matplotlib.
    - edge_index: 2×E LongTensor of undirected edges (each edge appears twice, (u,v) and (v,u)).
    - edge_attr: 1D Tensor of length E, where each value is an integer sign (e.g. -1, 0, +1).
    - communities: 1D LongTensor of length num_nodes, giving each node's community label.
    - num_nodes: total number of nodes.
    - title: plot title.
    - eta: optional noise parameter (used to annotate title or adjust layout).
    Returns: the Matplotlib Figure object.
    """
    G = nx.Graph()
    # 1) Add each node with its community as a node attribute
    for i in range(num_nodes):
        G.add_node(i, community=communities[i].item())

    # 2) Add each undirected edge once, storing its sign in attribute 'sign'
    added_edges = set()
    for i in range(edge_index.shape[1]):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()
        # canonical undirected pair
        e_pair = tuple(sorted((u, v)))
        if e_pair not in added_edges:
            # interpret edge_attr[i] as sign: expected in { -1, 0, +1 }
            sign = int(edge_attr[i].item())
            G.add_edge(u, v, sign=sign)
            added_edges.add(e_pair)

    # 3) Choose a layout: spring_layout with a slight tweak if eta==0
    k = 1.0
    if eta is not None and eta == 0:
        k = 2.0
    pos = nx.spring_layout(G, k=k, seed=42, iterations=50)

    # 4) Determine unique community IDs and assign colors
    unique_comms = np.unique([G.nodes[n]['community'] for n in G.nodes()])
    base_colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
        '#bcbd22', '#17becf'
    ]
    if len(unique_comms) > len(base_colors):
        # repeat color list if there are more communities
        repeats = (len(unique_comms) // len(base_colors)) + 1
        base_colors = base_colors * repeats
    color_map = {comm: base_colors[i] for i, comm in enumerate(unique_comms)}

    # 5) Draw nodes, grouped by community
    plt.figure(figsize=(12, 10))
    for comm in unique_comms:
        nodelist = [n for n in G.nodes if G.nodes[n]['community'] == comm]
        nx.draw_networkx_nodes(
            G, pos,
            nodelist=nodelist,
            node_color=color_map[comm],
            node_size=150,
            alpha=0.9,
            label=f"Community {int(comm)}"
        )

    # 6) Separate edges by sign
    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] > 0]
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] < 0]
    neu_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] == 0]

    # 7) Draw edges: positive as solid green, negative as dashed red, neutral as thin gray
    nx.draw_networkx_edges(
        G, pos, edgelist=pos_edges,
        edge_color='green', width=1.5, alpha=0.8
    )
    nx.draw_networkx_edges(
        G, pos, edgelist=neg_edges,
        edge_color='red', width=1.5, style='dashed', alpha=0.8
    )
    if neu_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=neu_edges,
            edge_color='gray', width=0.7, alpha=0.5
        )

    # 8) Optionally draw labels if the graph is small
    if num_nodes <= 50:
        nx.draw_networkx_labels(
            G, pos,
            font_size=10, font_color='black', font_weight='bold'
        )

    # 9) Build a custom legend: edge‐type and community markers
    edge_legend = [
        Line2D([0], [0], color='green', lw=2, label='Positive Edge'),
        Line2D([0], [0], color='red',   lw=2, linestyle='--', label='Negative Edge')
    ]
    if neu_edges:
        edge_legend.append(
            Line2D([0], [0], color='gray', lw=1, alpha=0.5, label='Neutral Edge')
        )
    comm_legend = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=color_map[comm], markersize=10,
               label=f'Community {int(comm)}')
        for comm in unique_comms
    ]
    all_handles = edge_legend + comm_legend
    plt.legend(
        handles=all_handles,
        loc='upper right',
        bbox_to_anchor=(1.15, 1.0)
    )

    # 10) Set title (including η if provided) and finalize
    if eta is not None:
        full_title = f"{title} (η={eta:.3f})"

    else:
        full_title = title
    plt.title(full_title, fontsize=16)
    plt.axis('off')
    plt.tight_layout()

    return plt.gcf()


import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import networkx as nx

def compare_partitions(edge_index, num_nodes, partitions, names, draw=True, save_path=None):
    """
    Compare and optionally visualize three node‐labelings.

    Args:
        edge_index:   torch.Tensor of shape [2, E] with undirected edges.
        num_nodes:    int, number of nodes (0…num_nodes-1).
        partitions:   list of three 1D torch.Tensor (length num_nodes) with labels in {-1,0,+1}.
        names:        list of three strings naming each method.
        draw:         bool, whether to draw the graph colored by each labeling.
        save_path:    str or None, path to save the figure. If None, figure is not saved.
    """
    # 1) Compute pairwise ARI/NMI (No changes here)
    labels = [p.cpu().numpy() for p in partitions]
    metrics = {}
    for i in range(3):
        for j in range(i+1, 3):
            key = f"{names[i]} vs {names[j]}"
            metrics[key] = {
                "ARI": adjusted_rand_score(labels[i], labels[j]),
                "NMI": normalized_mutual_info_score(labels[i], labels[j])
            }

    # 2) Build a NetworkX graph (No changes here)
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    edges = edge_index.cpu().numpy().T
    G.add_edges_from(edges)

    if draw:
        # common layout
        pos = nx.spring_layout(G, seed=42)
        color_map = {1: "tab:blue", -1: "tab:orange", 0: "lightgray"}

        fig, axes = plt.subplots(1, 3, figsize=(15,5))
        for ax, lab, name in zip(axes, labels, names):
            node_colors = [color_map[int(lab[i])] for i in range(num_nodes)]
            nx.draw_networkx_nodes(G, pos,
                                   node_color=node_colors,
                                   node_size=40,
                                   ax=ax)
            nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax)
            ax.set_title(name)
            ax.set_axis_off()

        plt.tight_layout()

        # --- NEW CODE BLOCK ---
        # If a save_path is provided, save the figure there.
        if save_path:
            # Ensure the directory exists if it's part of the path
            # os.makedirs(os.path.dirname(save_path), exist_ok=True) # Optional, if path may not exist
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Partition comparison plot saved to {save_path}")
        # --- END NEW CODE BLOCK ---

        plt.show()
        plt.close(fig) # Add this to free memory after saving/showing

    return metrics


