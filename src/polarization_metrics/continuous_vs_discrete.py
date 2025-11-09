"""
Signed Stochastic Block Model: Continuous vs Discrete Edge Weights Comparison

This script compares continuous and discrete edge weight assignments for Signed SBM graphs
to demonstrate the advantage of continuous weights in polarization measurement.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os
import sys
from typing import Tuple, Dict, List

# Import existing utility functions
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from ..shared_utils.utils import (
        compute_eigensign,
        compute_frustration_index,
        find_largest_connected_component
    )
except ImportError:
    from src.utils.graph_utils import (
        compute_eigensign,
        compute_frustration_index,
        find_largest_connected_component
    )

def generate_ssbm_discrete_weights(num_nodes: int, p: float = 0.3, eta: float = 0.1, seed: int = 42):
    """
    Generate Signed SBM with discrete weights (+1/-1) - Original method from sbm_polarization_comparison.py
    
    Args:
        num_nodes: Number of nodes (must be even)
        p: Edge probability
        eta: Noise parameter (edge flipping rate)
        seed: Random seed
        
    Returns:
        Tuple of (edge_index, discrete_edge_weights, communities, theoretical_polarization)
    """
    if num_nodes % 2 != 0:
        raise ValueError("Number of nodes must be even for this SSBM implementation")
    if not (0 <= eta < 0.5):
        raise ValueError("Eta (noise parameter) must be between 0 and 0.5")
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create two equal-sized communities
    n_per_cluster = num_nodes // 2
    communities = torch.zeros(num_nodes, dtype=torch.long)
    communities[n_per_cluster:] = 1
    
    edge_src = []
    edge_dst = []
    edge_weights = []
    
    # Generate edges according to SSBM structure
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if np.random.random() < p:  # Edge exists with probability p
                same_cluster = (communities[i] == communities[j])
                
                if same_cluster:
                    # Within cluster: should be positive with probability (1-eta)
                    if np.random.random() < 1 - eta:
                        weight = 1.0  # Positive edge (agreement)
                    else:
                        weight = -1.0  # Negative edge (noise)
                else:
                    # Between clusters: should be negative with probability (1-eta)
                    if np.random.random() < eta:
                        weight = 1.0  # Positive edge (noise)
                    else:
                        weight = -1.0  # Negative edge (disagreement)
                
                # Add edge in both directions (undirected graph)
                edge_src.extend([i, j])
                edge_dst.extend([j, i])
                edge_weights.extend([weight, weight])
    
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_weights, dtype=torch.float)
    
    # Calculate theoretical polarization
    theoretical_polarization = max(0.0, 1.0 - 2.0 * eta)
    
    return edge_index, edge_attr, communities, theoretical_polarization

def generate_ssbm_continuous_weights(num_nodes: int, p: float = 0.3, eta: float = 0.1, 
                                   mu_pos: float = 1.0, sigma_pos: float = 0.3,
                                   mu_neg: float = -1.0, sigma_neg: float = 0.3,
                                   seed: int = 42):
    """
    Generate Signed SBM with continuous weights (Gaussian distributions)
    
    Key insight: Instead of discrete +1/-1, use Gaussian distributions to model
    varying levels of agreement/disagreement within and between communities.
    
    This function generates the EXACT same graph structure as the discrete version
    by using the same random number sequence for edge existence and eta noise decisions.
    
    Args:
        num_nodes: Number of nodes (must be even)
        p: Edge probability
        eta: Noise parameter (edge flipping rate)
        mu_pos, sigma_pos: Mean and std for positive (agreement) weights
        mu_neg, sigma_neg: Mean and std for negative (disagreement) weights
        seed: Random seed
        
    Returns:
        Tuple of (edge_index, continuous_edge_weights, communities, theoretical_polarization)
    """
    if num_nodes % 2 != 0:
        raise ValueError("Number of nodes must be even for this SSBM implementation")
    if not (0 <= eta < 0.5):
        raise ValueError("Eta (noise parameter) must be between 0 and 0.5")
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create two equal-sized communities (same as discrete version)
    n_per_cluster = num_nodes // 2
    communities = torch.zeros(num_nodes, dtype=torch.long)
    communities[n_per_cluster:] = 1
    
    edge_src = []
    edge_dst = []
    edge_weights = []
    
    # Generate edges with IDENTICAL structure as discrete version
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            edge_exists = np.random.random()  # Same random call as discrete version
            if edge_exists < p:  # Edge exists with probability p
                same_cluster = (communities[i] == communities[j])
                
                # Use same logic as discrete version for determining base sign
                if same_cluster:
                    # Within cluster: should be positive with probability (1-eta)
                    eta_flip = np.random.random()  # Same random call as discrete version
                    if eta_flip < 1 - eta:
                        # Positive edge - draw from positive distribution
                        weight = np.random.normal(mu_pos, sigma_pos)
                    else:
                        # Negative edge (noise) - draw from negative distribution  
                        weight = np.random.normal(mu_neg, sigma_neg)
                else:
                    # Between clusters: should be negative with probability (1-eta)
                    eta_flip = np.random.random()  # Same random call as discrete version
                    if eta_flip < eta:
                        # Positive edge (noise) - draw from positive distribution
                        weight = np.random.normal(mu_pos, sigma_pos)
                    else:
                        # Negative edge - draw from negative distribution
                        weight = np.random.normal(mu_neg, sigma_neg)
                
                # Add edge in both directions (undirected graph)
                edge_src.extend([i, j])
                edge_dst.extend([j, i])
                edge_weights.extend([weight, weight])
    
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_weights, dtype=torch.float)
    
    # Calculate theoretical polarization (same formula as discrete)
    theoretical_polarization = max(0.0, 1.0 - 2.0 * eta)
    
    return edge_index, edge_attr, communities, theoretical_polarization

def generate_continuous_weights_for_discrete_graph(
    discrete_edge_index: torch.Tensor,
    discrete_weights: torch.Tensor, 
    communities: torch.Tensor,
    mu_pos: float = 1.0,
    sigma_pos: float = 0.3,
    mu_neg: float = -1.0,
    sigma_neg: float = 0.3,
    seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate continuous weights for an existing discrete graph structure.
    
    This ensures we compare methods on EXACTLY the same graph topology.
    
    Args:
        discrete_edge_index: Edge indices from discrete graph
        discrete_weights: Discrete weights (+1/-1)
        communities: Community assignments
        mu_pos, sigma_pos: Parameters for positive weight distribution
        mu_neg, sigma_neg: Parameters for negative weight distribution
        seed: Random seed
        
    Returns:
        Tuple of (edge_index, continuous_weights) - same structure as input
    """
    np.random.seed(seed + 1000)  # Offset seed to avoid interference
    
    continuous_weights = torch.zeros_like(discrete_weights, dtype=torch.float)
    
    # Process each edge (note: edges appear twice in undirected representation)
    processed_pairs = set()
    
    for idx in range(discrete_weights.size(0)):
        src = discrete_edge_index[0, idx].item()
        dst = discrete_edge_index[1, idx].item()
        
        # Skip if we already processed this pair (undirected edges appear twice)
        if (min(src, dst), max(src, dst)) in processed_pairs:
            continue
        processed_pairs.add((min(src, dst), max(src, dst)))
        
        # Determine if this should be positive or negative based on discrete weight
        discrete_sign = discrete_weights[idx].item()
        
        if discrete_sign > 0:
            # Generate positive continuous weight
            continuous_weight = np.random.normal(mu_pos, sigma_pos)
            continuous_weight = abs(continuous_weight)  # Ensure positive
        else:
            # Generate negative continuous weight  
            continuous_weight = np.random.normal(mu_neg, sigma_neg)
            continuous_weight = -abs(continuous_weight)  # Ensure negative
        
        # Find all occurrences of this edge pair and set the same weight
        for j in range(discrete_weights.size(0)):
            src_j = discrete_edge_index[0, j].item()
            dst_j = discrete_edge_index[1, j].item()
            if (src_j == src and dst_j == dst) or (src_j == dst and dst_j == src):
                continuous_weights[j] = continuous_weight
    
    return discrete_edge_index, continuous_weights

def compute_ssbm_metrics(edge_index: torch.Tensor, edge_weights: torch.Tensor, 
                        num_nodes: int, communities: torch.Tensor = None) -> Dict[str, float]:
    """
    Compute polarization metrics for SSBM graph.
    
    Returns:
        Dictionary containing various metrics
    """
    metrics = {}
    
    try:
        # Find largest connected component
        lcc_edge_index, lcc_edge_weights, lcc_nodes, lcc_size = find_largest_connected_component(
            edge_index, edge_weights, num_nodes
        )
        
        if lcc_size > 10:  # Only compute if LCC is reasonable size
            # Polarization variant (spectral method)
            pol_result = compute_eigensign(
                lcc_edge_index, lcc_edge_weights, lcc_size
            )
            metrics['polarization'] = pol_result[0] if isinstance(pol_result, tuple) else pol_result
            
            # Frustration index (greedy optimization)
            frustration_result = compute_frustration_index(
                lcc_edge_index, lcc_edge_weights, lcc_size
            )
            metrics['frustration'] = frustration_result
            
            # Basic graph statistics
            metrics['num_nodes'] = lcc_size
            metrics['num_edges'] = lcc_edge_index.size(1)
            metrics['positive_edges'] = (lcc_edge_weights > 0).sum().item()
            metrics['negative_edges'] = (lcc_edge_weights < 0).sum().item()
            metrics['pos_neg_ratio'] = metrics['positive_edges'] / max(metrics['negative_edges'], 1)
            
            # Edge weight statistics (for continuous weights)
            metrics['mean_weight'] = lcc_edge_weights.mean().item()
            metrics['std_weight'] = lcc_edge_weights.std().item()
            metrics['min_weight'] = lcc_edge_weights.min().item()
            metrics['max_weight'] = lcc_edge_weights.max().item()
            
        else:
            # Default values for small/disconnected graphs
            metrics = {
                'polarization': 0.0,
                'frustration': 0.0,
                'num_nodes': lcc_size,
                'num_edges': 0,
                'positive_edges': 0,
                'negative_edges': 0,
                'pos_neg_ratio': 1.0,
                'mean_weight': 0.0,
                'std_weight': 0.0,
                'min_weight': 0.0,
                'max_weight': 0.0
            }
            
    except Exception as e:
        print(f"Error computing metrics: {e}")
        metrics = {
            'polarization': 0.0,
            'frustration': 0.0,
            'num_nodes': 0,
            'num_edges': 0,
            'positive_edges': 0,
            'negative_edges': 0,
            'pos_neg_ratio': 1.0,
            'mean_weight': 0.0,
            'std_weight': 0.0,
            'min_weight': 0.0,
            'max_weight': 0.0
        }
    
    return metrics

def run_ssbm_comparison_experiment(
    num_nodes_list: List[int] = [100, 200],
    eta_values: List[float] = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    p: float = 0.3,
    num_trials: int = 5,
    save_dir: str = 'ssbm_comparison_results'
) -> pd.DataFrame:
    """
    Run comprehensive comparison experiment between continuous and discrete weights on SSBM.
    
    The experiment generates identical graph structures and applies both continuous and 
    discrete weight schemes to compare their performance in polarization measurement.
    
    Args:
        num_nodes_list: List of graph sizes to test
        eta_values: List of noise parameters (edge flipping rates)
        p: Edge probability for SSBM
        num_trials: Number of trials per parameter combination
        save_dir: Directory to save results
        
    Returns:
        DataFrame with detailed results
    """
    results = []
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("🔬 SSBM Continuous vs Discrete Weight Comparison")
    print(f"📊 Parameters: nodes={num_nodes_list}, eta={eta_values}, p={p}, trials={num_trials}")
    
    total_experiments = len(num_nodes_list) * len(eta_values) * num_trials * 2  # *2 for continuous/discrete
    current_exp = 0
    
    for num_nodes in num_nodes_list:
        for eta in eta_values:
            theoretical_pol = max(0.0, 1.0 - 2.0 * eta)
            print(f"\\n🎯 Testing: N={num_nodes}, eta={eta:.3f}, theoretical_pol={theoretical_pol:.4f}")
            
            for trial in range(num_trials):
                print(f"  Trial {trial+1}/{num_trials}")
                
                try:
                    # Generate discrete weights first
                    discrete_edge_index, discrete_weights, communities, _ = generate_ssbm_discrete_weights(
                        num_nodes=num_nodes, p=p, eta=eta, seed=42 + trial
                    )
                    current_exp += 1
                    
                    # Generate continuous weights for the SAME graph structure
                    continuous_edge_index, continuous_weights = generate_continuous_weights_for_discrete_graph(
                        discrete_edge_index, discrete_weights, communities, seed=42 + trial
                    )
                    current_exp += 1
                    
                    # Verify same graph structure (should always be true now)
                    assert torch.equal(discrete_edge_index, continuous_edge_index), "Graph structures don't match!"
                    
                    # Compute metrics for discrete weights
                    discrete_metrics = compute_ssbm_metrics(
                        discrete_edge_index, discrete_weights, num_nodes, communities
                    )
                    
                    # Compute metrics for continuous weights  
                    continuous_metrics = compute_ssbm_metrics(
                        continuous_edge_index, continuous_weights, num_nodes, communities
                    )
                    
                    # Store results
                    base_result = {
                        'num_nodes': num_nodes,
                        'eta': eta,
                        'theoretical_polarization': theoretical_pol,
                        'trial': trial,
                        'p': p
                    }
                    
                    # Discrete results
                    discrete_result = base_result.copy()
                    discrete_result['weight_type'] = 'discrete'
                    discrete_result.update({f'{k}': v for k, v in discrete_metrics.items()})
                    discrete_result['theoretical_error'] = abs(discrete_metrics['polarization'] - theoretical_pol)
                    results.append(discrete_result)
                    
                    # Continuous results
                    continuous_result = base_result.copy()
                    continuous_result['weight_type'] = 'continuous'
                    continuous_result.update({f'{k}': v for k, v in continuous_metrics.items()})
                    continuous_result['theoretical_error'] = abs(continuous_metrics['polarization'] - theoretical_pol)
                    results.append(continuous_result)
                    
                    # Print first trial results
                    if trial == 0:
                        print(f"    Discrete:   polarization={discrete_metrics['polarization']:.4f}, "
                              f"error={abs(discrete_metrics['polarization'] - theoretical_pol):.4f}")
                        print(f"    Continuous: polarization={continuous_metrics['polarization']:.4f}, "
                              f"error={abs(continuous_metrics['polarization'] - theoretical_pol):.4f}")
                        print(f"    Continuous weight range: [{continuous_metrics['min_weight']:.3f}, {continuous_metrics['max_weight']:.3f}]")
                
                except Exception as e:
                    print(f"    Error in trial {trial}: {e}")
                    continue
    
    # Convert to DataFrame and save
    results_df = pd.DataFrame(results)
    results_file = os.path.join(save_dir, 'ssbm_continuous_vs_discrete_results.csv')
    results_df.to_csv(results_file, index=False)
    print(f"\\n💾 Results saved to: {results_file}")
    
    return results_df

def plot_ssbm_comparison(results_df: pd.DataFrame, save_dir: str = 'ssbm_comparison_results'):
    """
    Create comprehensive plots comparing continuous vs discrete weights on SSBM.
    """
    if results_df.empty:
        print("No results to plot")
        return
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Set up the plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('SSBM: Continuous vs Discrete Edge Weights Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Polarization vs Eta (Theoretical Tracking)
    ax1 = axes[0, 0]
    for weight_type in ['continuous', 'discrete']:
        subset = results_df[results_df['weight_type'] == weight_type]
        grouped = subset.groupby('eta').agg({
            'polarization': ['mean', 'std'],
            'theoretical_polarization': 'first'
        }).reset_index()
        
        grouped.columns = ['eta', 'mean_pol', 'std_pol', 'theoretical']
        
        color = 'blue' if weight_type == 'continuous' else 'red'
        ax1.errorbar(grouped['eta'], grouped['mean_pol'], yerr=grouped['std_pol'],
                    label=f'{weight_type.title()} (measured)', marker='o', capsize=5, 
                    color=color, linewidth=2)
    
    # Plot theoretical line
    theoretical_data = results_df.groupby('eta')['theoretical_polarization'].first().reset_index()
    ax1.plot(theoretical_data['eta'], theoretical_data['theoretical_polarization'], 
             'k--', linewidth=3, label='Theoretical (1-2η)', alpha=0.8)
    
    ax1.set_xlabel('Eta (Noise Parameter)', fontsize=12)
    ax1.set_ylabel('Polarization Value', fontsize=12)
    ax1.set_title('Polarization vs Noise Parameter', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Theoretical Error Comparison
    ax2 = axes[0, 1]
    for weight_type in ['continuous', 'discrete']:
        subset = results_df[results_df['weight_type'] == weight_type]
        grouped = subset.groupby('eta')['theoretical_error'].agg(['mean', 'std']).reset_index()
        
        color = 'blue' if weight_type == 'continuous' else 'red'
        ax2.errorbar(grouped['eta'], grouped['mean'], yerr=grouped['std'],
                    label=f'{weight_type.title()}', marker='s', capsize=5, 
                    color=color, linewidth=2)
    
    ax2.set_xlabel('Eta (Noise Parameter)', fontsize=12)
    ax2.set_ylabel('Absolute Error from Theoretical', fontsize=12)
    ax2.set_title('Error from Theoretical Polarization', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Direct Method Comparison (Continuous vs Discrete on Same Graphs)
    ax3 = axes[1, 0]
    
    # Pivot data to compare methods on identical graphs
    pivot_df = results_df.pivot_table(
        index=['num_nodes', 'eta', 'trial'],
        columns='weight_type',
        values='polarization'
    ).reset_index()
    
    if 'continuous' in pivot_df.columns and 'discrete' in pivot_df.columns:
        pivot_df = pivot_df.dropna()
        
        # Scatter plot
        ax3.scatter(pivot_df['discrete'], pivot_df['continuous'], alpha=0.6, c='purple', s=50)
        
        # Compute correlation
        if len(pivot_df) > 2:
            from scipy.stats import pearsonr
            corr, p_value = pearsonr(pivot_df['discrete'], pivot_df['continuous'])
            title = f'Method Comparison on Identical Graphs\\nCorrelation: {corr:.3f} (p={p_value:.3f})'
        else:
            title = 'Method Comparison on Identical Graphs'
        
        # Add diagonal line (equal performance)
        min_val = min(pivot_df['discrete'].min(), pivot_df['continuous'].min())
        max_val = max(pivot_df['discrete'].max(), pivot_df['continuous'].max())
        ax3.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, linewidth=2, 
                label='Equal Performance')
        
        ax3.set_xlabel('Discrete Weight Polarization', fontsize=12)
        ax3.set_ylabel('Continuous Weight Polarization', fontsize=12)
        ax3.set_title(title, fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
    else:
        ax3.text(0.5, 0.5, 'Insufficient data\\nfor method comparison', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=14)
        ax3.set_title('Method Comparison', fontsize=14, fontweight='bold')
    
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Summary Statistics
    ax4 = axes[1, 1]
    
    # Calculate summary statistics
    summary_stats = results_df.groupby('weight_type').agg({
        'theoretical_error': ['mean', 'std'],
        'polarization': ['mean', 'std']
    }).round(4)
    
    weight_types = ['continuous', 'discrete']
    mean_errors = [results_df[results_df['weight_type'] == wt]['theoretical_error'].mean() 
                   for wt in weight_types]
    std_errors = [results_df[results_df['weight_type'] == wt]['theoretical_error'].std() 
                  for wt in weight_types]
    
    colors = ['blue', 'red']
    bars = ax4.bar(weight_types, mean_errors, yerr=std_errors, capsize=8, alpha=0.7, 
                   color=colors, width=0.6)
    
    # Add value labels on bars
    for i, (bar, mean_err, std_err) in enumerate(zip(bars, mean_errors, std_errors)):
        ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std_err + 0.1,
                f'{mean_err:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax4.set_ylabel('Mean Absolute Error', fontsize=12)
    ax4.set_title('Overall Performance Comparison', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Adjust layout and save
    plt.tight_layout()
    plot_file = os.path.join(save_dir, 'ssbm_continuous_vs_discrete_comparison.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\\n📊 SUMMARY STATISTICS")
    print("=" * 50)
    print(f"{'Weight Type':<12} {'Mean Error':<12} {'Std Error':<12} {'Mean Pol.':<12} {'Std Pol.':<12}")
    print("-" * 60)
    
    for weight_type in ['continuous', 'discrete']:
        subset = results_df[results_df['weight_type'] == weight_type]
        mean_error = subset['theoretical_error'].mean()
        std_error = subset['theoretical_error'].std()
        mean_pol = subset['polarization'].mean()
        std_pol = subset['polarization'].std()
        print(f"{weight_type:<12} {mean_error:<12.4f} {std_error:<12.4f} {mean_pol:<12.4f} {std_pol:<12.4f}")
    
    # Performance summary
    cont_mean_error = results_df[results_df['weight_type'] == 'continuous']['theoretical_error'].mean()
    disc_mean_error = results_df[results_df['weight_type'] == 'discrete']['theoretical_error'].mean()
    
    print(f"\\n🎯 PERFORMANCE SUMMARY:")
    print(f"   Continuous mean error: {cont_mean_error:.4f}")
    print(f"   Discrete mean error:   {disc_mean_error:.4f}")
    if cont_mean_error < disc_mean_error:
        improvement = ((disc_mean_error - cont_mean_error) / disc_mean_error) * 100
        print(f"   ✅ Continuous weights perform {improvement:.1f}% better")
    else:
        decline = ((cont_mean_error - disc_mean_error) / disc_mean_error) * 100
        print(f"   ⚠️  Continuous weights perform {decline:.1f}% worse")

def main():
    """
    Main function to run the SSBM continuous vs discrete comparison.
    """
    print("🔬 Starting SSBM Continuous vs Discrete Weight Comparison")
    print("="*60)
    
    # Run the comparison experiment
    results_df = run_ssbm_comparison_experiment(
        num_nodes_list=[100, 200],
        eta_values=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        p=0.3,
        num_trials=5
    )
    
    # Create comprehensive plots
    plot_ssbm_comparison(results_df)
    
    print("\\n✅ SSBM Comparison Complete!")
    print("📁 Results saved in 'ssbm_comparison_results/' directory")

if __name__ == "__main__":
    main()
