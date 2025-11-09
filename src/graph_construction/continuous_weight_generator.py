"""
Module for generating continuous edge weights for signed networks.
This implements the LLaMA-inspired continuous weight formula:
w = (P(agree) - P(disagree)) * (1 - P(neutral))

This is a core component of the graph construction pipeline.
"""

import torch
import numpy as np
from typing import Tuple, Optional


class ContinuousWeightGenerator:
    """
    Generate continuous weights for signed networks using probability-based formula.

    This class converts discrete edge signs to continuous weights that mimic
    the output of a fine-tuned LLaMA model for agreement/disagreement classification.
    """

    @staticmethod
    def from_discrete_signs(
        edge_attr: torch.Tensor,
        uncertainty: float = 0.2,
        confidence_range: Tuple[float, float] = (0.7, 0.95),
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Convert discrete edge signs to continuous weights mimicking LLaMA output.

        Args:
            edge_attr: Discrete edge signs {-1, +1}
            uncertainty: Fraction of edges with high P(neutral)
            confidence_range: Range for confident predictions (min, max)
            seed: Random seed for reproducibility

        Returns:
            Continuous edge weights using formula: (P(agree) - P(deny)) * (1 - P(neutral))
        """
        if seed is not None:
            np.random.seed(seed)

        continuous_weights = []

        for i in range(edge_attr.size(0)):
            sign = edge_attr[i].item()

            # Simulate LLaMA-like probability distribution
            if np.random.random() < uncertainty:
                # High uncertainty edge - probabilities closer to uniform
                if sign == 1:
                    p_agree = np.random.uniform(0.35, 0.55)
                    p_disagree = np.random.uniform(0.25, 0.35)
                else:
                    p_agree = np.random.uniform(0.25, 0.35)
                    p_disagree = np.random.uniform(0.35, 0.55)
                p_neutral = 1.0 - p_agree - p_disagree
            else:
                # Confident edge - clear probability separation
                low, high = confidence_range
                if sign == 1:
                    p_agree = np.random.uniform(low, high)
                    p_disagree = np.random.uniform(0.05, 0.2)
                else:
                    p_agree = np.random.uniform(0.05, 0.2)
                    p_disagree = np.random.uniform(low, high)
                p_neutral = max(0, 1.0 - p_agree - p_disagree)

            # Apply continuous weight formula from paper
            w = (p_agree - p_disagree) * (1.0 - p_neutral)
            continuous_weights.append(w)

        return torch.tensor(continuous_weights, dtype=torch.float32)

    @staticmethod
    def from_probabilities(
        p_agree: np.ndarray,
        p_disagree: np.ndarray,
        p_neutral: np.ndarray
    ) -> np.ndarray:
        """
        Compute continuous weights directly from probability arrays.

        Args:
            p_agree: Probability of agreement for each edge
            p_disagree: Probability of disagreement for each edge
            p_neutral: Probability of neutral for each edge

        Returns:
            Continuous weights using the formula
        """
        return (p_agree - p_disagree) * (1.0 - p_neutral)

    @staticmethod
    def add_gradient_noise(
        weights: torch.Tensor,
        noise_level: float = 0.1
    ) -> torch.Tensor:
        """
        Add Gaussian noise to continuous weights.

        Args:
            weights: Continuous edge weights
            noise_level: Standard deviation of noise

        Returns:
            Noisy weights clamped to [-1, 1]
        """
        noise = torch.randn_like(weights) * noise_level
        noisy_weights = weights + noise
        return torch.clamp(noisy_weights, -1.0, 1.0)

    @staticmethod
    def discretize(
        weights: torch.Tensor,
        threshold: float = 0.1
    ) -> torch.Tensor:
        """
        Convert continuous weights to discrete {-1, 0, +1}.

        Args:
            weights: Continuous weights
            threshold: Threshold for discretization

        Returns:
            Discrete weights where:
            - w > threshold → +1
            - w < -threshold → -1
            - |w| ≤ threshold → 0
        """
        discrete = torch.zeros_like(weights)
        discrete[weights > threshold] = 1.0
        discrete[weights < -threshold] = -1.0
        return discrete

    @staticmethod
    def generate_with_gradient(
        num_edges: int,
        gradient_strength: float = 0.5,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate continuous weights with gradient polarization.

        This creates weights that vary smoothly rather than being
        strictly binary, useful for testing gradient detection.

        Args:
            num_edges: Number of edges
            gradient_strength: How smooth the gradient is (0=binary, 1=uniform)
            seed: Random seed

        Returns:
            Continuous weights with gradient structure
        """
        if seed is not None:
            np.random.seed(seed)

        # Generate base polarization levels
        base_polarization = np.random.uniform(-1, 1, num_edges)

        # Add gradient smoothing
        if gradient_strength > 0:
            # Sort to create gradient
            sorted_idx = np.argsort(base_polarization)
            smooth_values = np.linspace(-1, 1, num_edges)

            # Mix original and smooth based on gradient_strength
            final_weights = (1 - gradient_strength) * base_polarization + \
                          gradient_strength * smooth_values[np.argsort(sorted_idx)]
        else:
            final_weights = base_polarization

        return torch.tensor(final_weights, dtype=torch.float32)


class ContinuousSignedNetworkGenerator:
    """
    Generate signed networks with continuous weights.
    This extends basic network generators with continuous weight capabilities.
    """

    def __init__(self, weight_generator: Optional[ContinuousWeightGenerator] = None):
        """
        Initialize with a weight generator.

        Args:
            weight_generator: Instance of ContinuousWeightGenerator
        """
        self.weight_generator = weight_generator or ContinuousWeightGenerator()

    def continuous_ssbm(
        self,
        num_nodes: int,
        p: float = 0.3,
        eta: float = 0.1,
        uncertainty: float = 0.2,
        seed: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate Signed Stochastic Block Model with continuous weights.

        Args:
            num_nodes: Number of nodes (must be even)
            p: Edge probability
            eta: Noise parameter (0 = perfect polarization, 0.5 = random)
            uncertainty: Fraction of uncertain edges
            seed: Random seed

        Returns:
            Tuple of (edge_index, continuous_weights, communities, discrete_weights)
        """
        # Import here to avoid circular dependency
        from polarization_metrics.sbm_comparison import generate_ssbm

        # Generate discrete SSBM
        edge_index, discrete_weights, communities = generate_ssbm(
            num_nodes=num_nodes,
            p=p,
            eta=eta,
            seed=seed
        )

        # Convert to continuous weights
        continuous_weights = self.weight_generator.from_discrete_signs(
            discrete_weights,
            uncertainty=uncertainty,
            seed=seed
        )

        return edge_index, continuous_weights, communities, discrete_weights

    def continuous_ba(
        self,
        num_nodes: int,
        m_attach: int = 3,
        noise_flip: float = 0.05,
        discretize_threshold: float = 0.1,
        seed: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate Barabási-Albert network with continuous weights.

        The BA model already generates continuous weights naturally.
        This method also provides a discretized version for comparison.

        Args:
            num_nodes: Number of nodes
            m_attach: Number of edges to attach from new node
            noise_flip: Fraction of edges to flip sign
            discretize_threshold: Threshold for discretization
            seed: Random seed

        Returns:
            Tuple of (edge_index, continuous_weights, communities, discrete_weights)
        """
        # Import here to avoid circular dependency
        from polarization_metrics.signed_ba_grid import generate_signed_ba

        # Generate BA with continuous weights (already continuous!)
        edge_index, continuous_weights, communities = generate_signed_ba(
            num_nodes=num_nodes,
            m_attach=m_attach,
            noise_flip=noise_flip,
            seed=seed
        )

        # Create discretized version
        discrete_weights = self.weight_generator.discretize(
            continuous_weights,
            threshold=discretize_threshold
        )

        return edge_index, continuous_weights, communities, discrete_weights

    def gradient_network(
        self,
        num_nodes: int = 150,
        num_communities: int = 3,
        gradient_strength: float = 0.7,
        seed: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate a network with gradient polarization between communities.

        This creates a network where:
        - Community 1 strongly opposes Community 2
        - Community 2 weakly opposes Community 3
        - Community 1 is neutral to Community 3

        Args:
            num_nodes: Total number of nodes
            num_communities: Number of communities
            gradient_strength: Strength of gradient effect
            seed: Random seed

        Returns:
            Tuple of (edge_index, continuous_weights, communities)
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        # Assign communities
        nodes_per_comm = num_nodes // num_communities
        communities = torch.zeros(num_nodes, dtype=torch.long)
        for i in range(num_communities):
            start = i * nodes_per_comm
            end = start + nodes_per_comm if i < num_communities - 1 else num_nodes
            communities[start:end] = i

        # Define inter-community relationships with gradient
        relationships = {
            (0, 1): -0.9,  # Strong opposition
            (1, 2): -0.3,  # Weak opposition
            (0, 2): 0.0,   # Neutral
            (0, 0): 0.7,   # Within-community positive
            (1, 1): 0.7,
            (2, 2): 0.7
        }

        # Generate edges
        edge_list = []
        weight_list = []

        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if np.random.random() < 0.1:  # 10% edge probability
                    ci = communities[i].item()
                    cj = communities[j].item()

                    # Get base weight from relationship
                    key = (min(ci, cj), max(ci, cj))
                    base_weight = relationships.get(key, 0.0)

                    # Add noise based on gradient strength
                    noise = np.random.normal(0, 0.1 * (1 - gradient_strength))
                    weight = np.clip(base_weight + noise, -1, 1)

                    edge_list.append([i, j])
                    edge_list.append([j, i])
                    weight_list.append(weight)
                    weight_list.append(weight)

        edge_index = torch.tensor(edge_list, dtype=torch.long).T
        weights = torch.tensor(weight_list, dtype=torch.float32)

        return edge_index, weights, communities