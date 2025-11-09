"""
Causal inference experiments to test if language features can predict polarization.
Implements multiple causal inference methods including Granger causality,
instrumental variables, and difference-in-differences.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import json
import os
import sys

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from graph_construction.dataloader import BrexitTemporalDataLoader
from linguistic_analysis.scalar_claims import compute_scalar_window
from linguistic_analysis.correlation_analysis import (
    compute_toxicity_window,
    compute_sentiment_window,
    compute_perplexity_window,
    compute_subjectivity_window
)


class CausalInferenceExperiment:
    """Test causal relationships between language features and polarization"""

    def __init__(self, dataloader: BrexitTemporalDataLoader):
        self.dataloader = dataloader
        self.results = {}

    def prepare_time_series_data(self) -> pd.DataFrame:
        """Prepare time series data with language features and polarization"""

        data_records = []

        print("Extracting features for each time window...")
        for i, window in enumerate(self.dataloader.windows):
            # Get unique texts to avoid duplicates
            unique_texts = list(set(window['train_text']))

            # Compute language features
            scalar_metrics = compute_scalar_window(unique_texts)
            toxicity_scores = compute_toxicity_window(unique_texts)
            sentiment_scores = compute_sentiment_window(unique_texts)
            perplexity_scores = compute_perplexity_window(unique_texts)
            subjectivity_scores = compute_subjectivity_window(unique_texts)

            # Create record
            record = {
                'window_idx': i,
                'period': '-'.join([str(m) for m in window['train_period']]),
                'polarization': window['train_polarization'],

                # Scalar features
                'scalar_intensity': scalar_metrics['avg_intensity'],
                'scalar_count': scalar_metrics['avg_scalar_count'],
                'scalar_density': scalar_metrics['avg_scalar_density'],
                'extreme_proportion': scalar_metrics['category_distribution']['extreme'],

                # Other language features
                'toxicity': np.mean(toxicity_scores),
                'sentiment': np.mean(sentiment_scores),
                'sentiment_variance': np.var(sentiment_scores),
                'perplexity': np.mean(perplexity_scores),
                'subjectivity': np.mean(subjectivity_scores),

                # Network features
                'num_edges': window['train_edge_index'].shape[1],
                'num_users': len(set(window['train_edge_index'].flatten().tolist()))
            }

            data_records.append(record)

        df = pd.DataFrame(data_records)

        # Add lagged features for causal analysis
        for feature in ['polarization', 'scalar_intensity', 'toxicity', 'sentiment']:
            df[f'{feature}_lag1'] = df[feature].shift(1)
            df[f'{feature}_lag2'] = df[feature].shift(2)

        # Drop rows with NaN (from lagging)
        df = df.dropna()

        return df

    def granger_causality_test(self, df: pd.DataFrame, maxlag: int = 4) -> Dict:
        """Test Granger causality between language features and polarization"""

        results = {}

        features = ['scalar_intensity', 'extreme_proportion', 'toxicity',
                   'sentiment', 'perplexity', 'subjectivity']

        print("\n=== Granger Causality Tests ===")
        print("H0: Feature does not Granger-cause polarization")

        for feature in features:
            try:
                # Create bivariate series
                data = df[[feature, 'polarization']].values

                # Perform Granger causality test
                gc_results = grangercausalitytests(data, maxlag=maxlag, verbose=False)

                # Extract p-values for each lag
                p_values = {}
                for lag in range(1, maxlag + 1):
                    # Get F-test p-value
                    p_values[lag] = gc_results[lag][0]['ssr_ftest'][1]

                # Find minimum p-value across lags
                min_p = min(p_values.values())
                best_lag = min(p_values, key=p_values.get)

                results[feature] = {
                    'min_p_value': min_p,
                    'best_lag': best_lag,
                    'p_values_by_lag': p_values,
                    'granger_causes': min_p < 0.05
                }

                print(f"\n{feature}:")
                print(f"  Best lag: {best_lag}, p-value: {min_p:.4f}")
                print(f"  Granger causes polarization: {min_p < 0.05}")

            except Exception as e:
                print(f"Error testing {feature}: {e}")
                results[feature] = {'error': str(e)}

        return results

    def instrumental_variable_analysis(self, df: pd.DataFrame) -> Dict:
        """Use lagged features as instruments for causal identification"""

        from statsmodels.sandbox.regression.gmm import IV2SLS

        print("\n=== Instrumental Variable Analysis ===")

        # Use lagged polarization as instrument
        # Endogenous: current language features
        # Instrument: lagged polarization
        # Outcome: future polarization

        results = {}

        # Prepare data
        y = df['polarization'].values[2:]  # Future polarization

        features = ['scalar_intensity', 'toxicity', 'sentiment']

        for feature in features:
            try:
                # Current feature (potentially endogenous)
                X_endog = df[feature].values[1:-1].reshape(-1, 1)

                # Instruments: lagged polarization and lagged feature
                Z = np.column_stack([
                    df['polarization_lag1'].values[1:-1],
                    df[f'{feature}_lag1'].values[1:-1]
                ])

                # Add constant
                X_endog = sm.add_constant(X_endog)
                Z = sm.add_constant(Z)

                # Run 2SLS
                iv_model = IV2SLS(y, X_endog, Z).fit()

                results[feature] = {
                    'coefficient': iv_model.params[1],
                    'std_error': iv_model.bse[1],
                    'p_value': iv_model.pvalues[1],
                    't_stat': iv_model.tvalues[1],
                    'r_squared': iv_model.rsquared
                }

                print(f"\n{feature}:")
                print(f"  Coefficient: {iv_model.params[1]:.4f}")
                print(f"  Std Error: {iv_model.bse[1]:.4f}")
                print(f"  p-value: {iv_model.pvalues[1]:.4f}")
                print(f"  Significant: {iv_model.pvalues[1] < 0.05}")

            except Exception as e:
                print(f"Error with IV analysis for {feature}: {e}")
                results[feature] = {'error': str(e)}

        return results

    def difference_in_differences(self, df: pd.DataFrame,
                                treatment_window: int = None) -> Dict:
        """
        Difference-in-differences analysis using high/low feature periods
        as treatment/control
        """

        print("\n=== Difference-in-Differences Analysis ===")

        if treatment_window is None:
            treatment_window = len(df) // 2

        results = {}

        features = ['scalar_intensity', 'toxicity', 'sentiment']

        for feature in features:
            # Define treatment: above median feature value
            median_val = df[feature].median()
            df['treated'] = (df[feature] > median_val).astype(int)
            df['post'] = (df.index >= treatment_window).astype(int)
            df['did'] = df['treated'] * df['post']

            # Run DiD regression
            X = df[['treated', 'post', 'did']]
            X = sm.add_constant(X)
            y = df['polarization']

            model = sm.OLS(y, X).fit()

            results[feature] = {
                'did_coefficient': model.params['did'],
                'did_p_value': model.pvalues['did'],
                'treatment_effect': model.params['treated'],
                'time_effect': model.params['post'],
                'r_squared': model.rsquared,
                'significant': model.pvalues['did'] < 0.05
            }

            print(f"\n{feature}:")
            print(f"  DiD coefficient: {model.params['did']:.4f}")
            print(f"  p-value: {model.pvalues['did']:.4f}")
            print(f"  Significant treatment effect: {model.pvalues['did'] < 0.05}")

        return results

    def lead_lag_analysis(self, df: pd.DataFrame) -> Dict:
        """Analyze lead-lag relationships between features and polarization"""

        print("\n=== Lead-Lag Correlation Analysis ===")

        results = {}
        features = ['scalar_intensity', 'toxicity', 'sentiment', 'perplexity']

        for feature in features:
            correlations = {}

            # Test different lags and leads
            for lag in range(-3, 4):
                if lag < 0:
                    # Feature leads polarization
                    shifted = df[feature].shift(-lag)
                    label = f"lead_{-lag}"
                else:
                    # Feature lags polarization
                    shifted = df[feature].shift(lag)
                    label = f"lag_{lag}"

                # Calculate correlation
                valid_idx = ~(shifted.isna() | df['polarization'].isna())
                if valid_idx.sum() > 5:
                    corr, p_val = stats.pearsonr(
                        shifted[valid_idx],
                        df['polarization'][valid_idx]
                    )
                    correlations[label] = {'correlation': corr, 'p_value': p_val}

            results[feature] = correlations

            # Find strongest correlation
            max_corr = max(correlations.items(),
                          key=lambda x: abs(x[1]['correlation']))

            print(f"\n{feature}:")
            print(f"  Strongest correlation: {max_corr[0]} = {max_corr[1]['correlation']:.3f}")
            print(f"  p-value: {max_corr[1]['p_value']:.4f}")

        return results

    def run_all_tests(self, save_results: bool = True) -> Dict:
        """Run all causal inference tests"""

        print("Preparing time series data...")
        df = self.prepare_time_series_data()

        # Save prepared data
        if save_results:
            df.to_csv('causal_inference_data.csv', index=False)
            print("Saved time series data to causal_inference_data.csv")

        # Run all tests
        results = {
            'granger_causality': self.granger_causality_test(df),
            'instrumental_variables': self.instrumental_variable_analysis(df),
            'difference_in_differences': self.difference_in_differences(df),
            'lead_lag': self.lead_lag_analysis(df)
        }

        # Create visualization
        self.visualize_results(df, results)

        # Save results
        if save_results:
            with open('causal_inference_results.json', 'w') as f:
                # Convert numpy types to Python types for JSON serialization
                def convert(obj):
                    if isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, dict):
                        return {k: convert(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert(item) for item in obj]
                    return obj

                json.dump(convert(results), f, indent=2)
                print("\nSaved causal inference results to causal_inference_results.json")

        self.results = results
        return results

    def visualize_results(self, df: pd.DataFrame, results: Dict):
        """Create visualizations of causal relationships"""

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Granger causality p-values
        ax = axes[0, 0]
        gc_data = []
        for feat, res in results['granger_causality'].items():
            if 'min_p_value' in res:
                gc_data.append({'feature': feat, 'p_value': res['min_p_value']})

        if gc_data:
            gc_df = pd.DataFrame(gc_data)
            gc_df = gc_df.sort_values('p_value')
            bars = ax.barh(gc_df['feature'], -np.log10(gc_df['p_value']))
            ax.axvline(-np.log10(0.05), color='red', linestyle='--', label='p=0.05')
            ax.set_xlabel('-log10(p-value)')
            ax.set_title('Granger Causality Test Results')
            ax.legend()

        # 2. Lead-lag correlations heatmap
        ax = axes[0, 1]
        lead_lag_matrix = []
        features = list(results['lead_lag'].keys())

        for feature in features:
            row = []
            for lag in ['lag_3', 'lag_2', 'lag_1', 'lag_0', 'lead_1', 'lead_2', 'lead_3']:
                if lag in results['lead_lag'][feature]:
                    row.append(results['lead_lag'][feature][lag]['correlation'])
                else:
                    row.append(0)
            lead_lag_matrix.append(row)

        im = ax.imshow(lead_lag_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(7))
        ax.set_xticklabels(['lag_3', 'lag_2', 'lag_1', 'lag_0', 'lead_1', 'lead_2', 'lead_3'])
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_title('Lead-Lag Correlations with Polarization')
        plt.colorbar(im, ax=ax)

        # 3. Time series plot
        ax = axes[1, 0]
        ax2 = ax.twinx()

        ax.plot(df.index, df['polarization'], 'b-', label='Polarization')
        ax2.plot(df.index, df['scalar_intensity'], 'r-', alpha=0.7, label='Scalar Intensity')

        ax.set_xlabel('Time Window')
        ax.set_ylabel('Polarization', color='b')
        ax2.set_ylabel('Scalar Intensity', color='r')
        ax.set_title('Polarization and Scalar Intensity Over Time')
        ax.tick_params(axis='y', labelcolor='b')
        ax2.tick_params(axis='y', labelcolor='r')

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

        # 4. IV coefficients
        ax = axes[1, 1]
        iv_data = []
        for feat, res in results['instrumental_variables'].items():
            if 'coefficient' in res:
                iv_data.append({
                    'feature': feat,
                    'coefficient': res['coefficient'],
                    'significant': res['p_value'] < 0.05
                })

        if iv_data:
            iv_df = pd.DataFrame(iv_data)
            colors = ['green' if sig else 'gray' for sig in iv_df['significant']]
            ax.bar(iv_df['feature'], iv_df['coefficient'], color=colors)
            ax.set_xlabel('Feature')
            ax.set_ylabel('IV Coefficient')
            ax.set_title('Instrumental Variable Analysis Results')
            ax.axhline(0, color='black', linestyle='-', linewidth=0.5)

            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='green', label='Significant (p<0.05)'),
                Patch(facecolor='gray', label='Not significant')
            ]
            ax.legend(handles=legend_elements)

        plt.suptitle('Causal Inference Analysis Results', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig('causal_inference_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("\nSaved visualization to causal_inference_visualization.png")


# Main execution
if __name__ == "__main__":
    # Load configuration
    with open("configs/llama_config.json", 'r') as f:
        full_config = json.load(f)
    lora_config = full_config["lora"]

    # Initialize dataloader
    print("Initializing dataloader...")
    dataloader = BrexitTemporalDataLoader(
        csv_path='brexit_with_text_fraction_1.csv',
        adapter_path="models/pretrained_adapters/lora",
        llama_prompt_template=lora_config["prompt_template"],
        llama_verbalizer_map=lora_config["label_to_word"],
        text_features_path='text_features.pt',
        train_window=1,
        val_window=0,
        test_window=0,
        use_features=True,
        embed_dim=32,
        random_state=42,
        start_window=20
    )
    dataloader.process()

    # Run causal inference experiments
    print("\n" + "="*50)
    print("Starting Causal Inference Experiments")
    print("="*50)

    experiment = CausalInferenceExperiment(dataloader)
    results = experiment.run_all_tests(save_results=True)

    # Print summary
    print("\n" + "="*50)
    print("SUMMARY OF CAUSAL INFERENCE RESULTS")
    print("="*50)

    print("\n1. Features that Granger-cause polarization:")
    for feat, res in results['granger_causality'].items():
        if 'granger_causes' in res and res['granger_causes']:
            print(f"   - {feat} (p={res['min_p_value']:.4f}, lag={res['best_lag']})")

    print("\n2. Significant IV relationships:")
    for feat, res in results['instrumental_variables'].items():
        if 'p_value' in res and res['p_value'] < 0.05:
            print(f"   - {feat}: coef={res['coefficient']:.3f}, p={res['p_value']:.4f}")

    print("\n3. Significant DiD effects:")
    for feat, res in results['difference_in_differences'].items():
        if res['significant']:
            print(f"   - {feat}: DiD={res['did_coefficient']:.3f}, p={res['did_p_value']:.4f}")