"""
Heavy tail analysis for language features and polarization.
Tests the hypothesis that extreme cases (not averages) drive polarization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr, powerlaw
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class HeavyTailAnalysis:
    """
    Analyze heavy-tailed distributions of language features and their relationship to polarization.
    """

    def __init__(self, threshold_percentiles: Dict[str, float] = None):
        """
        Initialize heavy tail analyzer.

        Args:
            threshold_percentiles: Percentiles for defining extreme cases for each feature
                                 Default: 90th percentile for all
        """
        if threshold_percentiles is None:
            self.threshold_percentiles = {
                'toxicity': 90,      # Top 10% most toxic
                'scalar_eigensign': 90,        # Top 10% most intense scalar_eigensign
                'sentiment': 10,     # Bottom 10% most negative
                'perplexity': 90,    # Top 10% most complex
                'subjectivity': 90   # Top 10% most subjective
            }
        else:
            self.threshold_percentiles = threshold_percentiles

        self.thresholds = {}
        self.results = {}

    def compute_thresholds(self, all_scores: Dict[str, np.ndarray]):
        """
        Compute threshold values for each feature based on percentiles.

        Args:
            all_scores: Dictionary mapping feature names to arrays of all scores
        """
        print("\nComputing heavy tail thresholds:")

        for feature, scores in all_scores.items():
            if feature in self.threshold_percentiles:
                percentile = self.threshold_percentiles[feature]

                # For sentiment, we want the most negative (lowest values)
                if feature == 'sentiment':
                    threshold = np.percentile(scores, percentile)
                else:
                    threshold = np.percentile(scores, percentile)

                self.thresholds[feature] = threshold

                # Compute statistics about the tail
                if feature == 'sentiment':
                    extreme_scores = scores[scores <= threshold]
                else:
                    extreme_scores = scores[scores >= threshold]

                print(f"\n  {feature}:")
                print(f"    Threshold ({percentile}th percentile): {threshold:.3f}")
                print(f"    Proportion in tail: {len(extreme_scores)/len(scores):.3f}")
                print(f"    Mean of tail: {np.mean(extreme_scores):.3f}")
                print(f"    Max/Min: {np.max(scores):.3f} / {np.min(scores):.3f}")

    def compute_heavy_tail_proportions(self, window_scores: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Compute proportion of extreme cases in a window.

        Args:
            window_scores: Dictionary of feature scores for a single window

        Returns:
            Dictionary of proportions for each feature
        """
        proportions = {}

        for feature, scores in window_scores.items():
            if feature in self.thresholds and len(scores) > 0:
                threshold = self.thresholds[feature]

                if feature == 'sentiment':
                    # For sentiment, extreme means very negative
                    proportion = np.mean(scores <= threshold)
                else:
                    # For others, extreme means high values
                    proportion = np.mean(scores >= threshold)

                proportions[f'{feature}_extreme_prop'] = proportion

                # Also compute the contribution of extreme cases to total
                if feature != 'sentiment':
                    total = np.sum(scores)
                    extreme_sum = np.sum(scores[scores >= threshold])
                    proportions[f'{feature}_extreme_contribution'] = extreme_sum / total if total > 0 else 0

        return proportions

    def test_power_law_distribution(self, scores: np.ndarray, feature_name: str) -> Dict:
        """
        Test if the distribution follows a power law (heavy-tailed).

        Args:
            scores: Array of scores
            feature_name: Name of the feature

        Returns:
            Dictionary with power law test results
        """
        try:
            # Remove zeros and negative values for power law testing
            positive_scores = scores[scores > 0]

            if len(positive_scores) < 50:
                return {'error': 'Insufficient data for power law testing'}

            # Fit power law
            from scipy.stats import powerlaw
            params = powerlaw.fit(positive_scores)

            # Kolmogorov-Smirnov test
            ks_stat, ks_pval = stats.kstest(positive_scores, 'powerlaw', args=params)

            # Calculate tail index (alpha)
            # Lower alpha = heavier tail
            alpha = params[0]

            # Check if it's heavy-tailed (typically alpha < 3)
            is_heavy_tailed = alpha < 3

            results = {
                'alpha': alpha,
                'is_heavy_tailed': is_heavy_tailed,
                'ks_statistic': ks_stat,
                'ks_pvalue': ks_pval,
                'interpretation': 'Heavy-tailed' if is_heavy_tailed else 'Light-tailed'
            }

            print(f"\n{feature_name} Power Law Test:")
            print(f"  Alpha (tail index): {alpha:.3f}")
            print(f"  Heavy-tailed: {is_heavy_tailed}")
            print(f"  KS test p-value: {ks_pval:.4f}")

            return results

        except Exception as e:
            return {'error': str(e)}

    def compute_tail_correlation(self, df: pd.DataFrame, feature: str,
                                polarization_col: str = 'polarization') -> Dict:
        """
        Compute correlation between proportion of extreme cases and polarization.

        Args:
            df: DataFrame with feature proportions and polarization
            feature: Feature name
            polarization_col: Name of polarization column

        Returns:
            Correlation results
        """
        extreme_col = f'{feature}_extreme_prop'

        if extreme_col not in df.columns:
            return {'error': f'{extreme_col} not found'}

        # Pearson correlation
        pearson_r, pearson_p = pearsonr(df[extreme_col], df[polarization_col])

        # Spearman correlation (robust to outliers)
        spearman_r, spearman_p = spearmanr(df[extreme_col], df[polarization_col])

        # Compare with average-based correlation
        avg_col = f'{feature}_mean'
        if avg_col in df.columns:
            avg_r, avg_p = pearsonr(df[avg_col], df[polarization_col])
        else:
            avg_r, avg_p = 0, 1

        results = {
            'extreme_pearson_r': pearson_r,
            'extreme_pearson_p': pearson_p,
            'extreme_spearman_r': spearman_r,
            'extreme_spearman_p': spearman_p,
            'average_pearson_r': avg_r,
            'average_pearson_p': avg_p,
            'improvement': abs(pearson_r) - abs(avg_r)
        }

        print(f"\n{feature} Correlation with Polarization:")
        print(f"  Extreme proportion: r={pearson_r:.3f} (p={pearson_p:.4f})")
        print(f"  Average score:      r={avg_r:.3f} (p={avg_p:.4f})")
        print(f"  Improvement:        {results['improvement']:.3f}")

        return results

    def analyze_cumulative_impact(self, scores: np.ndarray,
                                 top_percentages: List[float] = [1, 5, 10, 20, 50]) -> Dict:
        """
        Analyze cumulative impact of top X% of scores.
        Shows how much of total impact comes from extreme cases.

        Args:
            scores: Array of scores
            top_percentages: Percentages to analyze

        Returns:
            Cumulative impact at different thresholds
        """
        sorted_scores = np.sort(scores)[::-1]  # Sort descending
        total = np.sum(scores)

        cumulative_impact = {}

        for pct in top_percentages:
            n_items = int(len(scores) * pct / 100)
            if n_items > 0:
                top_sum = np.sum(sorted_scores[:n_items])
                impact = top_sum / total if total > 0 else 0
                cumulative_impact[f'top_{pct}pct'] = impact

        return cumulative_impact

    def visualize_heavy_tails(self, all_scores: Dict[str, np.ndarray]):
        """
        Create visualizations of heavy-tailed distributions.
        """
        n_features = len(all_scores)
        fig, axes = plt.subplots(2, n_features, figsize=(5*n_features, 10))

        if n_features == 1:
            axes = axes.reshape(2, 1)

        for idx, (feature, scores) in enumerate(all_scores.items()):
            # Top row: Distribution with tail highlighted
            ax1 = axes[0, idx]

            # Histogram
            counts, bins, _ = ax1.hist(scores, bins=50, alpha=0.7, color='blue', edgecolor='black')

            # Highlight extreme tail
            if feature in self.thresholds:
                threshold = self.thresholds[feature]
                if feature == 'sentiment':
                    tail_mask = scores <= threshold
                else:
                    tail_mask = scores >= threshold

                tail_scores = scores[tail_mask]
                ax1.hist(tail_scores, bins=bins, alpha=0.7, color='red', edgecolor='black')
                ax1.axvline(threshold, color='red', linestyle='--', linewidth=2,
                          label=f'Threshold: {threshold:.2f}')

            ax1.set_xlabel(f'{feature.capitalize()} Score')
            ax1.set_ylabel('Frequency')
            ax1.set_title(f'{feature.capitalize()} Distribution')
            ax1.legend()

            # Bottom row: Log-log plot to check for power law
            ax2 = axes[1, idx]

            # Compute complementary CDF (survival function)
            sorted_scores = np.sort(scores[scores > 0])
            ccdf = 1 - np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)

            # Log-log plot
            ax2.loglog(sorted_scores, ccdf, 'bo', alpha=0.5, markersize=2)

            # Fit power law line for reference
            if len(sorted_scores) > 10:
                # Simple power law fit on tail
                tail_start = int(0.8 * len(sorted_scores))
                x_tail = sorted_scores[tail_start:]
                y_tail = ccdf[tail_start:]

                if len(x_tail) > 2 and all(x_tail > 0) and all(y_tail > 0):
                    # Fit line in log space
                    log_x = np.log10(x_tail)
                    log_y = np.log10(y_tail)
                    slope, intercept = np.polyfit(log_x, log_y, 1)

                    # Plot fitted line
                    x_fit = np.logspace(np.log10(x_tail.min()), np.log10(x_tail.max()), 100)
                    y_fit = 10**(intercept) * x_fit**slope
                    ax2.loglog(x_fit, y_fit, 'r-', linewidth=2,
                             label=f'Power law fit (α={-slope:.2f})')
                    ax2.legend()

            ax2.set_xlabel(f'{feature.capitalize()} Score (log scale)')
            ax2.set_ylabel('P(X > x) (log scale)')
            ax2.set_title(f'{feature.capitalize()} Tail Behavior')
            ax2.grid(True, alpha=0.3)

        plt.suptitle('Heavy Tail Analysis of Language Features', fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig('heavy_tail_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("\n✓ Heavy tail visualizations saved to heavy_tail_distributions.png")

    def compare_tail_vs_average(self, df: pd.DataFrame):
        """
        Create visualization comparing extreme proportion vs average correlations.
        """
        features = ['toxicity', 'scalar_eigensign', 'sentiment', 'perplexity']

        extreme_corrs = []
        average_corrs = []
        feature_names = []

        for feature in features:
            extreme_col = f'{feature}_extreme_prop'
            avg_col = f'{feature}_mean'

            if extreme_col in df.columns and 'polarization' in df.columns:
                extreme_r, _ = pearsonr(df[extreme_col], df['polarization'])
                extreme_corrs.append(abs(extreme_r))

                if avg_col in df.columns:
                    avg_r, _ = pearsonr(df[avg_col], df['polarization'])
                    average_corrs.append(abs(avg_r))
                else:
                    average_corrs.append(0)

                feature_names.append(feature.capitalize())

        # Create comparison plot
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(feature_names))
        width = 0.35

        bars1 = ax.bar(x - width/2, extreme_corrs, width, label='Extreme Proportion',
                      color='red', alpha=0.7)
        bars2 = ax.bar(x + width/2, average_corrs, width, label='Average Score',
                      color='blue', alpha=0.7)

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom')

        ax.set_xlabel('Language Feature')
        ax.set_ylabel('|Correlation with Polarization|')
        ax.set_title('Heavy Tail vs Average: Correlation with Polarization')
        ax.set_xticks(x)
        ax.set_xticklabels(feature_names)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('tail_vs_average_correlation.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("\n✓ Comparison plot saved to tail_vs_average_correlation.png")


def analyze_heavy_tails_for_windows(dataloader, compute_window_features_func):
    """
    Compute heavy tail proportions for each window.

    Args:
        dataloader: Brexit dataloader
        compute_window_features_func: Function to compute features for window texts

    Returns:
        DataFrame with heavy tail proportions and polarization
    """
    from correlation_analysis import (
        compute_toxicity_window,
        compute_sentiment_window,
        compute_perplexity_window,
        compute_subjectivity_window
    )
    from scalar_claims import compute_scalar_window, compute_scalar_metrics

    # First pass: collect all scores to determine thresholds
    print("First pass: Collecting all scores to determine thresholds...")
    all_scores = {
        'toxicity': [],
        'sentiment': [],
        'scalar_eigensign': [],
        'perplexity': [],
        'subjectivity': []
    }

    for window in dataloader.windows:
        unique_texts = list(set(window['train_text']))

        # Compute features
        tox_scores = compute_toxicity_window(unique_texts)
        sent_scores = compute_sentiment_window(unique_texts)
        ppl_scores = compute_perplexity_window(unique_texts)
        subj_scores = compute_subjectivity_window(unique_texts)

        # For scalar_eigensign, get intensity scores for each text
        scalar_scores = []
        for text in unique_texts:
            metrics = compute_scalar_metrics(text)
            if metrics['max_intensity'] > 0:
                scalar_scores.append(metrics['max_intensity'])

        # Collect all scores
        all_scores['toxicity'].extend(tox_scores)
        all_scores['sentiment'].extend(sent_scores)
        all_scores['scalar_eigensign'].extend(scalar_scores)
        all_scores['perplexity'].extend(ppl_scores)
        all_scores['subjectivity'].extend(subj_scores)

    # Convert to numpy arrays
    for key in all_scores:
        all_scores[key] = np.array(all_scores[key])

    # Initialize analyzer and compute thresholds
    analyzer = HeavyTailAnalysis()
    analyzer.compute_thresholds(all_scores)

    # Test for power law distributions
    print("\n" + "="*60)
    print("TESTING FOR POWER LAW DISTRIBUTIONS")
    print("="*60)
    for feature, scores in all_scores.items():
        analyzer.test_power_law_distribution(scores, feature)

    # Second pass: compute proportions for each window
    print("\n" + "="*60)
    print("COMPUTING HEAVY TAIL PROPORTIONS PER WINDOW")
    print("="*60)

    records = []
    for i, window in enumerate(dataloader.windows):
        unique_texts = list(set(window['train_text']))

        # Compute features again for this window
        window_scores = {
            'toxicity': compute_toxicity_window(unique_texts),
            'sentiment': compute_sentiment_window(unique_texts),
            'perplexity': compute_perplexity_window(unique_texts),
            'subjectivity': compute_subjectivity_window(unique_texts)
        }

        # Scalar scores
        scalar_scores = []
        for text in unique_texts:
            metrics = compute_scalar_metrics(text)
            if metrics['max_intensity'] > 0:
                scalar_scores.append(metrics['max_intensity'])
        window_scores['scalar_eigensign'] = np.array(scalar_scores)

        # Compute heavy tail proportions
        proportions = analyzer.compute_heavy_tail_proportions(window_scores)

        # Add averages for comparison
        record = {
            'window_idx': i,
            'polarization': window['train_polarization'],
            **proportions
        }

        # Also add averages for comparison
        for feature, scores in window_scores.items():
            if len(scores) > 0:
                record[f'{feature}_mean'] = np.mean(scores)

        records.append(record)

    df = pd.DataFrame(records)

    # Analyze correlations
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS: HEAVY TAIL VS AVERAGE")
    print("="*60)

    for feature in ['toxicity', 'scalar_eigensign', 'sentiment', 'perplexity']:
        analyzer.compute_tail_correlation(df, feature)

    # Visualizations
    analyzer.visualize_heavy_tails(all_scores)
    analyzer.compare_tail_vs_average(df)

    # Analyze cumulative impact
    print("\n" + "="*60)
    print("CUMULATIVE IMPACT ANALYSIS")
    print("="*60)

    for feature, scores in all_scores.items():
        if len(scores) > 0:
            impact = analyzer.analyze_cumulative_impact(scores)
            print(f"\n{feature} - Contribution of extreme cases:")
            for key, value in impact.items():
                print(f"  {key}: {value*100:.1f}% of total")

    return df, analyzer


if __name__ == "__main__":
    # Example usage
    print("Heavy Tail Analysis Module")
    print("This module analyzes the impact of extreme cases (heavy tails) on polarization")
    print("\nKey insight: Polarization is driven by extreme discourse, not average behavior")