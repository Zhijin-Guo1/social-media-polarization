#!/usr/bin/env python3
"""
Integrated analysis pipeline for social media polarization.
Combines all linguistic analysis methods with causal inference.
"""

import pandas as pd
import numpy as np
import json
import time
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
from typing import Dict, List, Optional, Tuple, Any
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import graph construction modules
from graph_construction.dataloader import BrexitTemporalDataLoader

# Import our enhanced modules
from statistical_models import PolarizationRegressionModels, quick_regression_analysis


class IntegratedPolarizationAnalysis:
    """
    Master class that integrates all analysis methods.
    """

    def __init__(self, dataloader: BrexitTemporalDataLoader = None,
                 config_path: str = "configs/llama_config.json"):
        """
        Initialize integrated analysis.

        Args:
            dataloader: Pre-initialized dataloader (optional)
            config_path: Path to configuration file
        """
        self.dataloader = dataloader
        self.config_path = config_path
        self.results = {}
        self.data = None

    def initialize_dataloader(self, csv_path: str = 'brexit_with_text_fraction_1.csv'):
        """Initialize dataloader if not provided"""
        if self.dataloader is None:
            print("Initializing dataloader...")

            with open(self.config_path, 'r') as f:
                full_config = json.load(f)
            lora_config = full_config["lora"]

            self.dataloader = BrexitTemporalDataLoader(
                csv_path=csv_path,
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
            self.dataloader.process()
            print("✓ Dataloader initialized")

    def prepare_comprehensive_dataset(self) -> pd.DataFrame:
        """
        Prepare comprehensive dataset with heavy tail proportions.
        """
        print("\nPreparing comprehensive dataset with heavy tail analysis...")

        # Import feature computation functions
        from correlation_analysis import (
            compute_toxicity_window,
            compute_sentiment_window,
            compute_perplexity_window,
            compute_subjectivity_window
        )
        from scalar_claims import compute_scalar_window, compute_scalar_metrics
        from heavy_tail_analysis import HeavyTailAnalysis

        # First pass: collect all scores to determine thresholds
        print("  Step 1: Collecting all scores to determine extreme thresholds...")
        all_scores = {
            'toxicity': [],
            'sentiment': [],
            'scalar_eigensign': [],
            'perplexity': [],
            'subjectivity': []
        }

        for window in tqdm(self.dataloader.windows, desc="Collecting scores"):
            unique_texts = list(set(window['train_text']))

            # Compute features
            tox_scores = compute_toxicity_window(unique_texts)
            sent_scores = compute_sentiment_window(unique_texts)
            ppl_scores = compute_perplexity_window(unique_texts)
            subj_scores = compute_subjectivity_window(unique_texts)

            # For scalar_eigensign, get max intensity for each text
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

        # Initialize heavy tail analyzer and compute thresholds
        self.heavy_tail_analyzer = HeavyTailAnalysis()
        self.heavy_tail_analyzer.compute_thresholds(all_scores)

        # Second pass: compute proportions for each window
        print("  Step 2: Computing heavy tail proportions per window...")
        records = []

        for i, window in enumerate(tqdm(self.dataloader.windows, desc="Processing windows")):
            # Get unique texts
            unique_texts = list(set(window['train_text']))

            # Compute features for this window
            toxicity_scores = compute_toxicity_window(unique_texts)
            sentiment_scores = compute_sentiment_window(unique_texts)
            perplexity_scores = compute_perplexity_window(unique_texts)
            subjectivity_scores = compute_subjectivity_window(unique_texts)

            window_scores = {
                'toxicity': toxicity_scores,
                'sentiment': sentiment_scores,
                'perplexity': perplexity_scores,
                'subjectivity': subjectivity_scores
            }

            # Scalar scores
            scalar_scores = []
            scalar_metrics = compute_scalar_window(unique_texts)
            for text in unique_texts:
                metrics = compute_scalar_metrics(text)
                if metrics['max_intensity'] > 0:
                    scalar_scores.append(metrics['max_intensity'])
            window_scores['scalar_eigensign'] = np.array(scalar_scores)

            # Compute heavy tail proportions
            proportions = self.heavy_tail_analyzer.compute_heavy_tail_proportions(window_scores)

            # Create record with PROPORTIONS as primary features
            record = {
                'window_idx': i,
                'polarization': window['train_polarization'],
                **proportions,  # This adds all extreme proportions

                # Keep scalar_eigensign distribution metrics
                'scalar_extreme_count': scalar_metrics['category_distribution']['extreme'],

                # Network features
                'num_edges': window['train_edge_index'].shape[1],
                'num_users': len(set(window['train_edge_index'].flatten().tolist()))
            }

            # Add means for comparison (but not as primary features)
            for feature, scores in window_scores.items():
                if len(scores) > 0:
                    record[f'{feature}_mean'] = np.mean(scores)

            records.append(record)

        self.data = pd.DataFrame(records)

        # Add lagged features for causal analysis
        for feature in ['scalar_intensity', 'toxicity_mean', 'sentiment_mean']:
            self.data[f'{feature}_lag1'] = self.data[feature].shift(1)
            self.data[f'{feature}_lag2'] = self.data[feature].shift(2)

        # Drop rows with NaN from lagging
        self.data = self.data.dropna()

        print(f"✓ Dataset prepared: {len(self.data)} windows, {len(self.data.columns)} features")

        return self.data

    def run_correlation_analysis(self) -> Dict[str, Any]:
        """
        Run correlation analysis focusing on extreme proportions.
        """
        print("\n" + "="*60)
        print("PHASE 1: HEAVY TAIL CORRELATION ANALYSIS")
        print("="*60)

        from scipy.stats import pearsonr, spearmanr

        # PRIMARY features are extreme proportions
        extreme_features = ['toxicity_extreme_prop', 'scalar_extreme_prop',
                          'sentiment_extreme_prop', 'perplexity_extreme_prop',
                          'subjectivity_extreme_prop']

        # Secondary features for comparison
        mean_features = ['toxicity_mean', 'sentiment_mean', 'scalar_mean',
                        'perplexity_mean', 'subjectivity_mean']

        correlations = {}
        significant_features = []

        print("\n1. EXTREME PROPORTIONS vs Polarization:")
        print("   (Proportion of texts in heavy tail)")
        for feature in extreme_features:
            if feature in self.data.columns:
                corr, p_val = pearsonr(self.data[feature], self.data['polarization'])
                correlations[feature] = {
                    'pearson_r': corr,
                    'pearson_p': p_val,
                    'significant': p_val < 0.05
                }

                # Also compute Spearman
                s_corr, s_pval = spearmanr(self.data[feature], self.data['polarization'])
                correlations[feature]['spearman_r'] = s_corr
                correlations[feature]['spearman_p'] = s_pval

                feature_name = feature.replace('_extreme_prop', '').replace('_', ' ')
                print(f"  {feature_name:20s}: r={corr:7.3f} (p={p_val:.4f}) {'***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''}")

                if p_val < 0.05:
                    significant_features.append(feature)

        print("\n2. COMPARISON - Average scores vs Polarization:")
        print("   (For reference only)")
        for feature in mean_features:
            if feature in self.data.columns:
                corr, p_val = pearsonr(self.data[feature], self.data['polarization'])
                feature_name = feature.replace('_mean', '')
                print(f"  {feature_name:20s}: r={corr:7.3f} (p={p_val:.4f})")

        # Compute improvement from using extreme proportions
        print("\n3. IMPROVEMENT from using heavy tails:")
        for base_feature in ['toxicity', 'scalar_eigensign', 'sentiment']:
            extreme_col = f'{base_feature}_extreme_prop'
            mean_col = f'{base_feature}_mean'

            if extreme_col in self.data.columns and mean_col in self.data.columns:
                extreme_r, _ = pearsonr(self.data[extreme_col], self.data['polarization'])
                mean_r, _ = pearsonr(self.data[mean_col], self.data['polarization'])
                improvement = abs(extreme_r) - abs(mean_r)
                print(f"  {base_feature:20s}: {improvement:+.3f} ({improvement/abs(mean_r)*100:+.1f}% relative)")

        self.results['correlations'] = correlations
        self.results['significant_features'] = significant_features

        print(f"\n✓ Found {len(significant_features)} significant correlations")

        return correlations

    def run_causal_analysis(self, features: List[str] = None) -> Dict[str, Any]:
        """
        Run causal inference tests.
        """
        print("\n" + "="*60)
        print("PHASE 2: CAUSAL INFERENCE")
        print("="*60)

        if features is None:
            features = self.results.get('significant_features',
                                       ['scalar_intensity', 'toxicity_mean', 'sentiment_mean'])

        from statsmodels.tsa.stattools import grangercausalitytests

        causal_results = {}

        print("\nGranger Causality Tests:")
        print("H0: Feature does not Granger-cause polarization")

        for feature in features:
            if feature not in self.data.columns:
                continue

            try:
                # Test if feature Granger-causes polarization
                data = self.data[[feature, 'polarization']].values
                gc_results = grangercausalitytests(data, maxlag=3, verbose=False)

                p_values = {lag: gc_results[lag][0]['ssr_ftest'][1] for lag in range(1, 4)}
                min_p = min(p_values.values())
                best_lag = min(p_values, key=p_values.get)

                causal_results[feature] = {
                    'granger_causes': min_p < 0.05,
                    'min_p_value': min_p,
                    'best_lag': best_lag
                }

                print(f"\n  {feature}:")
                print(f"    Best lag: {best_lag}, p-value: {min_p:.4f}")
                print(f"    Causes polarization: {'Yes' if min_p < 0.05 else 'No'}")

                # Test reverse causality
                data_reverse = self.data[['polarization', feature]].values
                gc_reverse = grangercausalitytests(data_reverse, maxlag=3, verbose=False)
                reverse_p = min(gc_reverse[lag][0]['ssr_ftest'][1] for lag in range(1, 4))

                causal_results[feature]['reverse_causality'] = reverse_p < 0.05
                print(f"    Reverse causality: {'Yes' if reverse_p < 0.05 else 'No'}")

            except Exception as e:
                print(f"    Error: {e}")
                causal_results[feature] = {'error': str(e)}

        self.results['causal_analysis'] = causal_results

        # Count features with evidence of causation
        causal_features = [f for f, r in causal_results.items()
                          if r.get('granger_causes', False)]

        print(f"\n✓ Found {len(causal_features)} features with causal evidence")

        return causal_results

    def run_regression_analysis(self) -> Dict[str, Any]:
        """
        Run comprehensive regression analysis.
        """
        print("\n" + "="*60)
        print("PHASE 3: REGRESSION MODELING")
        print("="*60)

        # Use EXTREME PROPORTION features that passed causal tests
        causal_features = [f for f, r in self.results.get('causal_analysis', {}).items()
                          if r.get('granger_causes', False)]

        if not causal_features:
            # Default to extreme proportions, not means
            causal_features = self.results.get('significant_features',
                                              ['toxicity_extreme_prop', 'scalar_extreme_prop',
                                               'sentiment_extreme_prop'])

        print(f"\nUsing features: {', '.join(causal_features)}")

        # Initialize regression models
        reg_models = PolarizationRegressionModels(self.data)

        # Prepare features
        X, y = reg_models.prepare_features(causal_features, 'polarization',
                                          add_interactions=True)

        # Run OLS with diagnostics
        print("\n1. OLS Regression with Diagnostics:")
        ols_results = reg_models.run_ols_with_diagnostics(X, y)

        print(f"   R²: {ols_results['summary']['r_squared']:.4f}")
        print(f"   Adjusted R²: {ols_results['summary']['adj_r_squared']:.4f}")

        print("\n   Diagnostics:")
        for rec in ols_results['recommendations'][:3]:
            print(f"   - {rec}")

        # Run regularized regression
        print("\n2. Regularized Regression (Ridge/Lasso):")
        reg_results = reg_models.run_regularized_regression(X, y, cv=True)

        for method in ['ridge', 'lasso']:
            if method in reg_results:
                print(f"\n   {method.capitalize()}:")
                print(f"     R²: {reg_results[method]['r2']:.4f}")
                print(f"     Alpha: {reg_results[method]['alpha']:.4f}")
                print(f"     Top features:")
                for feat, importance in reg_results[method]['top_features'][:3]:
                    print(f"       - {feat}: {importance:.3f}")

        # Model selection
        print("\n3. Model Selection:")
        selection = reg_models.model_selection(X, y)

        print(f"   Best method: {selection['best_method']}")
        print(f"   Recommendation: {selection['recommendation']}")

        self.results['regression'] = {
            'ols': ols_results,
            'regularized': reg_results,
            'selection': selection,
            'features_used': causal_features
        }

        return self.results['regression']

    def run_validation(self) -> Dict[str, Any]:
        """
        Run cross-validation and robustness checks.
        """
        print("\n" + "="*60)
        print("PHASE 4: VALIDATION & ROBUSTNESS")
        print("="*60)

        # Scalar lexicon consistency
        print("\n1. Scalar Lexicon Consistency Check:")
        from scalar_claims import validate_lexicon_consistency

        sample_texts = []
        for window in self.dataloader.windows[:10]:
            sample_texts.extend(list(set(window['train_text']))[:50])

        consistency = validate_lexicon_consistency(
            n_iterations=3,
            texts_sample=sample_texts[:200],
            polarization_scores=[self.data['polarization'].mean()] * 200
        )

        if 'icc_score' in consistency:
            print(f"   ICC Score: {consistency['icc_score']:.3f}")
            print(f"   Interpretation: {'Good' if consistency['icc_score'] > 0.7 else 'Moderate' if consistency['icc_score'] > 0.4 else 'Poor'} consistency")

        # Cross-validation for final model
        print("\n2. Cross-Validation (5-fold):")
        from sklearn.model_selection import KFold
        import statsmodels.api as sm

        features = self.results['regression']['features_used']
        X = self.data[features]
        y = self.data['polarization']

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []

        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            X_train_c = sm.add_constant(X_train)
            X_test_c = sm.add_constant(X_test)

            model = sm.OLS(y_train, X_train_c).fit()
            y_pred = model.predict(X_test_c)

            r2 = 1 - np.sum((y_test - y_pred)**2) / np.sum((y_test - y_test.mean())**2)
            cv_scores.append(r2)

        print(f"   Mean R²: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
        print(f"   All fold scores: {[f'{s:.3f}' for s in cv_scores]}")

        self.results['validation'] = {
            'lexicon_consistency': consistency,
            'cv_scores': cv_scores,
            'mean_cv_r2': np.mean(cv_scores),
            'std_cv_r2': np.std(cv_scores)
        }

        return self.results['validation']

    def create_visualizations(self):
        """
        Create comprehensive visualizations.
        """
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Feature correlation heatmap (using extreme proportions)
        ax1 = fig.add_subplot(gs[0, :2])
        features = ['polarization']
        # Add extreme proportion columns if they exist
        for f in ['toxicity_extreme_prop', 'scalar_extreme_prop',
                  'sentiment_extreme_prop', 'perplexity_extreme_prop']:
            if f in self.data.columns:
                features.append(f)
        corr_matrix = self.data[features].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                   center=0, ax=ax1, vmin=-1, vmax=1)
        ax1.set_title('Feature Correlation Matrix')

        # 2. Causal relationships
        ax2 = fig.add_subplot(gs[0, 2])
        if 'causal_analysis' in self.results:
            causal_data = []
            for feat, res in self.results['causal_analysis'].items():
                if 'min_p_value' in res:
                    causal_data.append({
                        'feature': feat.replace('_mean', '').replace('_', ' '),
                        'p_value': res['min_p_value'],
                        'causes': res.get('granger_causes', False)
                    })

            if causal_data:
                causal_df = pd.DataFrame(causal_data)
                colors = ['green' if c else 'gray' for c in causal_df['causes']]
                bars = ax2.barh(range(len(causal_df)), -np.log10(causal_df['p_value']), color=colors)
                ax2.set_yticks(range(len(causal_df)))
                ax2.set_yticklabels(causal_df['feature'])
                ax2.axvline(-np.log10(0.05), color='red', linestyle='--', label='p=0.05')
                ax2.set_xlabel('-log10(p-value)')
                ax2.set_title('Granger Causality Tests')
                ax2.legend()

        # 3. Time series of key features
        ax3 = fig.add_subplot(gs[1, :])
        ax3_2 = ax3.twinx()

        ax3.plot(self.data.index, self.data['polarization'], 'b-', label='Polarization', linewidth=2)
        ax3_2.plot(self.data.index, self.data['scalar_intensity'], 'r--', label='Scalar Intensity', alpha=0.7)

        ax3.set_xlabel('Time Window')
        ax3.set_ylabel('Polarization', color='b')
        ax3_2.set_ylabel('Scalar Intensity', color='r')
        ax3.tick_params(axis='y', labelcolor='b')
        ax3_2.tick_params(axis='y', labelcolor='r')
        ax3.set_title('Temporal Evolution')
        ax3.grid(True, alpha=0.3)

        # 4. Regression results
        ax4 = fig.add_subplot(gs[2, 0])
        if 'regression' in self.results and 'ols' in self.results['regression']:
            model = self.results['regression']['ols']['model']
            residuals = model.resid
            fitted = model.fittedvalues

            ax4.scatter(fitted, residuals, alpha=0.5)
            ax4.axhline(0, color='red', linestyle='--')
            ax4.set_xlabel('Fitted Values')
            ax4.set_ylabel('Residuals')
            ax4.set_title('Residual Plot')
            ax4.grid(True, alpha=0.3)

        # 5. Q-Q plot
        ax5 = fig.add_subplot(gs[2, 1])
        if 'regression' in self.results and 'ols' in self.results['regression']:
            from scipy import stats
            model = self.results['regression']['ols']['model']
            stats.probplot(model.resid, dist="norm", plot=ax5)
            ax5.set_title('Q-Q Plot')

        # 6. Model comparison
        ax6 = fig.add_subplot(gs[2, 2])
        if 'regression' in self.results and 'selection' in self.results['regression']:
            if 'cv_results' in self.results['regression']['selection']:
                cv_results = self.results['regression']['selection']['cv_results']
                methods = list(cv_results.keys())
                means = [cv_results[m]['mean_cv_r2'] for m in methods]
                stds = [cv_results[m]['std_cv_r2'] for m in methods]

                x = range(len(methods))
                ax6.bar(x, means, yerr=stds, capsize=5)
                ax6.set_xticks(x)
                ax6.set_xticklabels(methods)
                ax6.set_ylabel('Cross-validation R²')
                ax6.set_title('Model Comparison')
                ax6.grid(True, alpha=0.3)

        plt.suptitle('Integrated Polarization Analysis Results', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig('integrated_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("✓ Visualizations saved to integrated_analysis_results.png")

    def run_complete_analysis(self) -> Dict[str, Any]:
        """
        Run the complete integrated analysis pipeline.
        """
        start_time = time.time()

        print("\n" + "="*80)
        print("INTEGRATED POLARIZATION ANALYSIS PIPELINE")
        print("="*80)

        # 1. Prepare data
        self.prepare_comprehensive_dataset()

        # 2. Correlation analysis (screening)
        self.run_correlation_analysis()

        # 3. Causal analysis (only for significant features)
        if self.results['significant_features']:
            self.run_causal_analysis(self.results['significant_features'])
        else:
            print("\nNo significant correlations found - using all features for causal analysis")
            self.run_causal_analysis()

        # 4. Regression modeling (only with causal features)
        self.run_regression_analysis()

        # 5. Validation
        self.run_validation()

        # 6. Visualizations
        self.create_visualizations()

        # 7. Generate summary report
        self.generate_summary_report()

        elapsed = time.time() - start_time
        print(f"\n✓ Analysis complete in {elapsed:.1f} seconds")

        return self.results

    def generate_summary_report(self):
        """
        Generate comprehensive summary report.
        """
        print("\n" + "="*80)
        print("ANALYSIS SUMMARY REPORT")
        print("="*80)

        # 1. Data summary
        print(f"\n1. DATA SUMMARY:")
        print(f"   - Windows analyzed: {len(self.data)}")
        print(f"   - Features computed: {len(self.data.columns)}")
        print(f"   - Polarization range: [{self.data['polarization'].min():.3f}, {self.data['polarization'].max():.3f}]")

        # 2. Key correlations
        print(f"\n2. KEY CORRELATIONS:")
        if 'correlations' in self.results:
            significant = [(f, r['pearson_r']) for f, r in self.results['correlations'].items()
                          if r['significant']]
            significant.sort(key=lambda x: abs(x[1]), reverse=True)

            for feat, corr in significant[:3]:
                print(f"   - {feat}: r = {corr:.3f}")

        # 3. Causal relationships
        print(f"\n3. CAUSAL RELATIONSHIPS:")
        if 'causal_analysis' in self.results:
            causal = [(f, r['best_lag']) for f, r in self.results['causal_analysis'].items()
                     if r.get('granger_causes', False)]

            if causal:
                for feat, lag in causal:
                    print(f"   - {feat} → polarization (lag {lag})")
            else:
                print("   - No significant Granger causality found")

        # 4. Model performance
        print(f"\n4. MODEL PERFORMANCE:")
        if 'regression' in self.results:
            ols = self.results['regression']['ols']['summary']
            print(f"   - OLS R²: {ols['r_squared']:.4f}")
            print(f"   - Adjusted R²: {ols['adj_r_squared']:.4f}")

            if 'validation' in self.results:
                print(f"   - Cross-validation R²: {self.results['validation']['mean_cv_r2']:.4f} ± {self.results['validation']['std_cv_r2']:.4f}")

        # 5. Key findings
        print(f"\n5. KEY FINDINGS:")
        findings = []

        # Check for strong predictors
        if 'regression' in self.results:
            sig_features = self.results['regression']['ols']['summary']['significant_features']
            if sig_features:
                findings.append(f"Language features explain {self.results['regression']['ols']['summary']['r_squared']*100:.1f}% of polarization variance")

        # Check for causal evidence
        if 'causal_analysis' in self.results:
            causal_count = sum(1 for r in self.results['causal_analysis'].values()
                             if r.get('granger_causes', False))
            if causal_count > 0:
                findings.append(f"{causal_count} features show causal relationship with polarization")

        # Check lexicon consistency
        if 'validation' in self.results and 'lexicon_consistency' in self.results['validation']:
            icc = self.results['validation']['lexicon_consistency'].get('icc_score', 0)
            if icc > 0.7:
                findings.append(f"Scalar lexicon shows good consistency (ICC={icc:.3f})")

        for finding in findings:
            print(f"   • {finding}")

        # Save report to file
        report_path = "integrated_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write("INTEGRATED POLARIZATION ANALYSIS REPORT\n")
            f.write("="*60 + "\n\n")

            # Write detailed results
            f.write(json.dumps(self.results, indent=2, default=str))

        print(f"\n✓ Detailed report saved to {report_path}")


def main():
    """
    Main entry point for integrated analysis.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Integrated polarization analysis")
    parser.add_argument("--config", default="configs/llama_config.json",
                       help="Path to configuration file")
    parser.add_argument("--data", default="brexit_with_text_fraction_1.csv",
                       help="Path to data CSV")
    parser.add_argument("--quick", action="store_true",
                       help="Run quick analysis (fewer windows)")

    args = parser.parse_args()

    # Initialize analysis
    analyzer = IntegratedPolarizationAnalysis(config_path=args.config)

    # Initialize dataloader
    analyzer.initialize_dataloader(csv_path=args.data)

    # Run complete analysis
    results = analyzer.run_complete_analysis()

    return results


if __name__ == "__main__":
    main()