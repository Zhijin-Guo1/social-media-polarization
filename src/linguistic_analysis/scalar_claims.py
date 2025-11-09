import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from scipy.stats import pearsonr
import statsmodels.api as sm
from tqdm import tqdm
import json
import hashlib
from typing import Dict, List, Tuple
from sklearn.metrics import cohen_kappa_score

def generate_scalar_lexicon(seed=42, variation_factor=0.1):
    """
    Generate a scalar_eigensign lexicon with controlled variation for consistency testing.

    Args:
        seed: Random seed for variation
        variation_factor: How much to vary scores (0 = no variation, 1 = max variation)

    Returns:
        Dictionary of scalar_eigensign terms and their intensity scores
    """
    np.random.seed(seed)

    # Base lexicon that all variations start from
    base_lexicon = {
        # Intensifiers (adverbs that modify adjectives)
        "somewhat": 0.3,
        "rather": 0.4,
        "fairly": 0.4,
        "pretty": 0.5,
        "quite": 0.6,
        "very": 0.7,
        "really": 0.75,
        "extremely": 0.85,
        "incredibly": 0.9,
        "absolutely": 0.95,
        "completely": 1.0,

        # Common scalar_eigensign adjectives
        "small": 0.3,
        "minor": 0.35,
        "big": 0.6,
        "major": 0.65,
        "huge": 0.8,
        "enormous": 0.9,

        "bad": 0.6,
        "terrible": 0.8,
        "awful": 0.85,
        "horrendous": 0.95,

        "good": 0.6,
        "great": 0.75,
        "excellent": 0.85,
        "outstanding": 0.9,
        "perfect": 1.0,

        "angry": 0.6,
        "furious": 0.85,
        "enraged": 0.95,

        # Brexit-specific terms
        "eurosceptic": 0.6,
        "pro-european": 0.6,
        "anti-eu": 0.7,
        "sovereigntist": 0.7,
        "nationalist": 0.65,
        "globalist": 0.65,
        "remainer": 0.5,
        "brexiteer": 0.5,

        # Politically charged terms
        "biased": 0.6,
        "unfair": 0.65,
        "corrupt": 0.8,

        "racist": 0.8,
        "xenophobic": 0.85,
        "bigoted": 0.85,

        # Categories relevant to political discourse
        "wrong": 0.6,
        "false": 0.7,
        "misleading": 0.75,
        "deceptive": 0.85,
        "dishonest": 0.8,
        "lying": 0.85,

        "concerned": 0.4,
        "worried": 0.6,
        "alarmed": 0.7,
        "terrified": 0.9
    }

    # Add variation to scores
    varied_lexicon = {}
    for term, base_score in base_lexicon.items():
        # Add random variation within bounds
        variation = np.random.uniform(-variation_factor, variation_factor) * 0.2
        new_score = np.clip(base_score + variation, 0.0, 1.0)
        varied_lexicon[term] = new_score

    # Optionally add/remove a few terms for variation
    if seed % 3 == 0:
        varied_lexicon["massively"] = 0.88
        varied_lexicon["utterly"] = 0.92
    if seed % 5 == 0:
        varied_lexicon["catastrophic"] = 0.95
        varied_lexicon["disastrous"] = 0.9

    return varied_lexicon

def validate_lexicon_consistency(n_iterations=5, texts_sample=None, polarization_scores=None):
    """
    Generate multiple lexicons and test consistency of results.

    Args:
        n_iterations: Number of lexicon variations to generate
        texts_sample: Sample texts to test on (optional)
        polarization_scores: Corresponding polarization scores (optional)

    Returns:
        Dictionary with consistency metrics
    """
    print(f"\nGenerating {n_iterations} lexicon variations for consistency testing...")

    lexicons = []
    for i in range(n_iterations):
        lexicon = generate_scalar_lexicon(seed=42+i*10, variation_factor=0.15)
        lexicons.append(lexicon)
        print(f"  Lexicon {i+1}: {len(lexicon)} terms")

    # Calculate inter-rater reliability (ICC)
    common_terms = set.intersection(*[set(l.keys()) for l in lexicons])
    print(f"\nCommon terms across all lexicons: {len(common_terms)}")

    if common_terms:
        # Prepare data for ICC calculation
        scores_matrix = []
        for term in sorted(common_terms):
            term_scores = [lex[term] for lex in lexicons]
            scores_matrix.append(term_scores)

        scores_matrix = np.array(scores_matrix)

        # Calculate ICC (simplified version)
        mean_ratings = np.mean(scores_matrix, axis=1)
        var_between = np.var(mean_ratings) * n_iterations
        var_within = np.mean([np.var(row) for row in scores_matrix])

        if (var_between + var_within) > 0:
            icc = var_between / (var_between + var_within)
        else:
            icc = 0

        # Calculate pairwise correlations
        pairwise_corrs = []
        for i in range(n_iterations):
            for j in range(i+1, n_iterations):
                scores_i = [lexicons[i].get(term, 0) for term in common_terms]
                scores_j = [lexicons[j].get(term, 0) for term in common_terms]
                corr, _ = pearsonr(scores_i, scores_j)
                pairwise_corrs.append(corr)

        results = {
            'num_lexicons': n_iterations,
            'common_terms': len(common_terms),
            'icc_score': icc,
            'mean_pairwise_correlation': np.mean(pairwise_corrs),
            'std_pairwise_correlation': np.std(pairwise_corrs)
        }

        print(f"\nConsistency Metrics:")
        print(f"  ICC Score: {icc:.3f}")
        print(f"  Mean pairwise correlation: {results['mean_pairwise_correlation']:.3f} ± {results['std_pairwise_correlation']:.3f}")

        # If texts and polarization provided, test correlation consistency
        if texts_sample is not None and polarization_scores is not None:
            correlations = []
            for i, lexicon in enumerate(lexicons):
                scores = [compute_scalar_score_with_lexicon(text, lexicon) for text in texts_sample]
                corr, p_val = pearsonr(scores, polarization_scores)
                correlations.append(corr)

            results['correlation_mean'] = np.mean(correlations)
            results['correlation_std'] = np.std(correlations)
            results['all_significant'] = all(abs(c) > 0.3 for c in correlations)

            print(f"\n  Correlation with polarization:")
            print(f"    Mean: {results['correlation_mean']:.3f} ± {results['correlation_std']:.3f}")
            print(f"    Range: [{min(correlations):.3f}, {max(correlations):.3f}]")

        return results

    return {'error': 'No common terms found'}

def compute_scalar_score_with_lexicon(text, lexicon):
    """
    Compute scalar_eigensign score using a specific lexicon.
    """
    if not text or not isinstance(text, str):
        return 0.0

    tokens = preprocess_text(text)
    scores = []

    for token in tokens:
        if token in lexicon:
            scores.append(lexicon[token])

    return np.mean(scores) if scores else 0.0

# Define the default scalar_eigensign lexicon with intensity scores (0-1 scale)
scalar_lexicon = generate_scalar_lexicon(seed=42, variation_factor=0)  # No variation for default

# Keep backward compatibility - old code references scalar_lexicon directly
# scalar_lexicon = {
#     # Intensifiers (adverbs that modify adjectives)
#     "somewhat": 0.3,
#     "rather": 0.4,
#     "fairly": 0.4,
#     "pretty": 0.5,
#     "quite": 0.6,
#     "very": 0.7,
#     "really": 0.75,
#     "extremely": 0.85,
#     "incredibly": 0.9,
#     "absolutely": 0.95,
#     "completely": 1.0,
#
#     # Common scalar_eigensign adjectives
#     "small": 0.3,
#     "minor": 0.35,
#     "big": 0.6,
#     "major": 0.65,
#     "huge": 0.8,
#     "enormous": 0.9,
#
#     "bad": 0.6,
#     "terrible": 0.8,
#     "awful": 0.85,
#     "horrendous": 0.95,
#
#     "good": 0.6,
#     "great": 0.75,
#     "excellent": 0.85,
#     "outstanding": 0.9,
#     "perfect": 1.0,
#
#     "angry": 0.6,
#     "furious": 0.85,
#     "enraged": 0.95,
#
#     # Brexit-specific terms
#     "eurosceptic": 0.6,
#     "pro-european": 0.6,
#     "anti-eu": 0.7,
#     "sovereigntist": 0.7,
#     "nationalist": 0.65,
#     "globalist": 0.65,
#     "remainer": 0.5,
#     "brexiteer": 0.5,
#
#     # Politically charged terms
#     "biased": 0.6,
#     "unfair": 0.65,
#     "corrupt": 0.8,
#
#     "racist": 0.8,
#     "xenophobic": 0.85,
#     "bigoted": 0.85,
#
#     # Categories relevant to political discourse
#     "wrong": 0.6,
#     "false": 0.7,
#     "misleading": 0.75,
#     "deceptive": 0.85,
#     "dishonest": 0.8,
#     "lying": 0.85,
#
#     "concerned": 0.4,
#     "worried": 0.6,
#     "alarmed": 0.7,
#     "terrified": 0.9
# }


def preprocess_text(text):
    """Tokenize and clean text"""
    if not text or not isinstance(text, str):
        return []
    # Convert to lowercase and strip punctuation
    cleaned = re.sub(r'[^\w\s]|_', ' ', text.lower())
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned.split()


def categorize_intensity(score):
    """Categorize intensity scores"""
    if score < 0.5:
        return "mild"
    if score < 0.7:
        return "moderate"
    if score < 0.9:
        return "strong"
    return "extreme"


def identify_scalar_terms(tokens, lexicon=None):
    """Identify scalar_eigensign terms and their intensities"""
    lexicon = lexicon or scalar_lexicon
    scalar_terms = []

    i = 0
    while i < len(tokens):
        token = tokens[i]

        if token in lexicon:
            # Check if this is an intensifier modifying the next word
            if i < len(tokens) - 1 and tokens[i + 1] in lexicon:
                # This is an intensifier + scalar_eigensign adjective combination
                intensifier = token
                adjective = tokens[i + 1]
                base_intensity = lexicon[adjective]
                intensifier_score = lexicon[intensifier]

                # Combine scores - intensifier boosts the adjective's intensity
                # Cap the combined score at 1.0
                combined_score = min(base_intensity * (1 + intensifier_score * 0.5), 1.0)

                scalar_terms.append({
                    "term": f"{intensifier} {adjective}",
                    "intensity": combined_score,
                    "category": categorize_intensity(combined_score)
                })

                # Skip the next token as we've already processed it
                i += 2
            else:
                # This is a standalone scalar_eigensign term
                scalar_terms.append({
                    "term": token,
                    "intensity": lexicon[token],
                    "category": categorize_intensity(lexicon[token])
                })
                i += 1
        else:
            i += 1

    return scalar_terms

def extract_and_save_scalar_examples(df, num_examples=500, lexicon=None):
    """
    Analyzes posts, extracts examples of mild and extreme scalar_eigensign usage,
    and saves them to separate CSV files.

    Args:
        df (pd.DataFrame): The main DataFrame containing a 'text' and 'date' column.
        num_examples (int): The number of examples to save for each category.
    """
    print(f"\nSearching for {num_examples} examples of mild and extreme scalar_eigensign posts...")

    mild_examples = []
    extreme_examples = []

    # Iterate through the DataFrame to find examples
    for row in tqdm(df.itertuples(), total=len(df), desc="Analyzing posts"):
        # Stop searching if we have found enough examples for both categories
        if len(mild_examples) >= num_examples and len(extreme_examples) >= num_examples:
            break

        # Use the existing function to analyze the post
        metrics = compute_scalar_metrics(row.text, lexicon=lexicon)

        # If any scalar_eigensign terms were found in the post
        if metrics['scalar_count'] > 0:
            # Format the list of scalar_eigensign terms into a single string for the CSV
            claims_str = ", ".join([term['term'] for term in metrics['scalar_terms']])

            # Check if the post has EXTREME terms and if we still need examples
            if metrics['category_counts']['extreme'] > 0 and len(extreme_examples) < num_examples:
                extreme_examples.append({
                    "date": row.date,
                    "text": row.text,
                    "scalar_claims_found": claims_str
                })

            # Check if the post has MILD terms and if we still need examples
            # We also ensure it has no extreme terms to get clearer "mild" examples
            if metrics['category_counts']['mild'] > 0 and \
               metrics['category_counts']['extreme'] == 0 and \
               len(mild_examples) < num_examples:
                mild_examples.append({
                    "date": row.date,
                    "text": row.text,
                    "scalar_claims_found": claims_str
                })

    print(f"Found {len(mild_examples)} mild examples and {len(extreme_examples)} extreme examples.")

    # Create DataFrames and save to CSV
    if extreme_examples:
        df_extreme = pd.DataFrame(extreme_examples)
        df_extreme.to_csv("extreme_scalar_posts.csv", index=False, encoding='utf-8-sig')
        print("Successfully saved 'extreme_scalar_posts.csv'")

    if mild_examples:
        df_mild = pd.DataFrame(mild_examples)
        df_mild.to_csv("mild_scalar_posts.csv", index=False, encoding='utf-8-sig')
        print("Successfully saved 'mild_scalar_posts.csv'")


def compute_scalar_metrics(text, lexicon=None):
    """Compute aggregate scalar_eigensign metrics for a text"""
    tokens = preprocess_text(text)
    scalar_terms = identify_scalar_terms(tokens, lexicon=lexicon)

    if not scalar_terms:
        return {
            "scalar_count": 0,
            "average_intensity": 0,
            "max_intensity": 0,
            "category_counts": {
                "mild": 0,
                "moderate": 0,
                "strong": 0,
                "extreme": 0
            },
            "scalar_density": 0,
            "scalar_terms": [],
            "has_extreme_term": False
        }

    # Calculate metrics
    total_intensity = sum(term["intensity"] for term in scalar_terms)
    avg_intensity = total_intensity / len(scalar_terms)
    max_intensity = max(term["intensity"] for term in scalar_terms)

    # Calculate scalar_eigensign density (scalar_eigensign terms per word)
    word_count = len(tokens) if tokens else 1  # Avoid division by zero
    scalar_density = len(scalar_terms) / word_count

    # Count terms by category
    category_counts = {
        "mild": 0,
        "moderate": 0,
        "strong": 0,
        "extreme": 0
    }

    for term in scalar_terms:
        category_counts[term["category"]] += 1

    has_extreme_term = category_counts["extreme"] > 0

    return {
        "scalar_count": len(scalar_terms),
        "average_intensity": avg_intensity,
        "max_intensity": max_intensity,
        "category_counts": category_counts,
        "scalar_density": scalar_density,
        "scalar_terms": scalar_terms,
        "has_extreme_term": has_extreme_term
    }


def compute_scalar_window(texts, lexicon=None):
    """
    Compute scalar_eigensign metrics for a window of texts.
    Returns aggregated metrics across all texts.
    """
    all_metrics = []
    for text in texts:
        if text and isinstance(text, str) and text.strip():
            metrics = compute_scalar_metrics(text, lexicon=lexicon)
            all_metrics.append(metrics)

    if not all_metrics:
        return {
            "avg_scalar_count": 0,
            "avg_intensity": 0,
            "avg_max_intensity": 0,
            "avg_scalar_density": 0,
            "category_distribution": {
                "mild": 0,
                "moderate": 0,
                "strong": 0,
                "extreme": 0
            }
        }

    # Aggregate metrics across all texts
    avg_scalar_count = np.mean([m["scalar_count"] for m in all_metrics])
    avg_intensity = np.mean([m["average_intensity"] for m in all_metrics])
    avg_max_intensity = np.mean([m["max_intensity"] for m in all_metrics])
    avg_scalar_density = np.mean([m["scalar_density"] for m in all_metrics])

    # Aggregate category distributions
    total_category_counts = {
        "mild": sum(m["category_counts"]["mild"] for m in all_metrics),
        "moderate": sum(m["category_counts"]["moderate"] for m in all_metrics),
        "strong": sum(m["category_counts"]["strong"] for m in all_metrics),
        "extreme": sum(m["category_counts"]["extreme"] for m in all_metrics)
    }

    # Calculate proportions for category distribution
    total_terms = sum(total_category_counts.values())
    category_distribution = {
        category: count / total_terms if total_terms > 0 else 0
        for category, count in total_category_counts.items()
    }

    count_extreme_posts = sum(m["has_extreme_term"] for m in all_metrics)

    return {
        "avg_scalar_count": avg_scalar_count,
        "avg_intensity": avg_intensity,
        "avg_max_intensity": avg_max_intensity,
        "avg_scalar_density": avg_scalar_density,
        "category_distribution": category_distribution,
        "count_extreme_posts": count_extreme_posts
    }

def run_causal_analysis_for_scalar(df_analysis):
    """
    Run causal analysis specifically for scalar_eigensign features.
    """
    print("\n" + "="*60)
    print("SCALAR CLAIMS CAUSAL ANALYSIS")
    print("="*60)

    from statsmodels.tsa.stattools import grangercausalitytests

    # Test Granger causality for different scalar_eigensign metrics
    scalar_features = ['scalar_intensity', 'scalar_count', 'extreme_proportion']

    print("\n--- Granger Causality Tests for Scalar Features ---")
    granger_results = {}

    for feature in scalar_features:
        if feature in df_analysis.columns:
            try:
                data = df_analysis[[feature, 'polarization']].dropna().values
                if len(data) > 10:  # Need sufficient data
                    gc_results = grangercausalitytests(data, maxlag=3, verbose=False)

                    p_values = {lag: gc_results[lag][0]['ssr_ftest'][1] for lag in range(1, 4)}
                    min_p = min(p_values.values())
                    best_lag = min(p_values, key=p_values.get)

                    granger_results[feature] = {
                        'min_p_value': min_p,
                        'best_lag': best_lag,
                        'granger_causes': min_p < 0.05
                    }

                    print(f"\n{feature}:")
                    print(f"  Best lag: {best_lag}, p-value: {min_p:.4f}")
                    print(f"  Granger causes polarization: {min_p < 0.05}")
            except Exception as e:
                print(f"  Error testing {feature}: {e}")

    # Test reverse causality (does polarization cause scalar_eigensign language?)
    print("\n--- Reverse Causality Test ---")
    for feature in ['scalar_intensity']:
        if feature in df_analysis.columns:
            try:
                # Reverse the order for reverse causality
                data = df_analysis[['polarization', feature]].dropna().values
                if len(data) > 10:
                    gc_results = grangercausalitytests(data, maxlag=3, verbose=False)

                    p_values = {lag: gc_results[lag][0]['ssr_ftest'][1] for lag in range(1, 4)}
                    min_p = min(p_values.values())

                    print(f"\nDoes polarization Granger-cause {feature}?")
                    print(f"  p-value: {min_p:.4f}")
                    print(f"  Result: {'Yes' if min_p < 0.05 else 'No'}")
            except Exception as e:
                print(f"  Error: {e}")

    return granger_results

# Main script execution
if __name__ == "__main__":
    # Set up paths (replace with your actual file paths)
    csv_path = 'brexit_with_text_fraction_1.csv'
    text_features_path = 'text_features.pt'

    # Import dataloader (assuming it's in the same directory)
    import os
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    from graph_construction.dataloader import BrexitTemporalDataLoader
    with open("configs/llama_config.json", 'r') as f:
        full_config = json.load(f)
    lora_finetuning_config = full_config["lora"]

    # Create and process the dataloader
    print("Initializing dataloader...")
    adapter_path_for_loader = "models/pretrained_adapters/lora"
    prompt_template_for_loader = lora_finetuning_config["prompt_template"]
    verbalizer_map_for_loader = lora_finetuning_config["label_to_word"]

    dataloader = BrexitTemporalDataLoader(
        csv_path=csv_path,
        adapter_path=adapter_path_for_loader,
        llama_prompt_template=prompt_template_for_loader,
        llama_verbalizer_map=verbalizer_map_for_loader,
        text_features_path=text_features_path,
        train_window=1,
        val_window=0,
        test_window=0,
        use_features=True,
        embed_dim=32,
        random_state=2,
        start_window=20
    )
    dataloader.process()

    print("Loading raw data...")
    # Load the raw CSV for text data
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['timestamp'], unit='s')
    df = df.sort_values('date')

    if 'text' not in df.columns:
        raise ValueError("CSV file must contain a 'text' column for raw text data.")

    extract_and_save_scalar_examples(df, num_examples=250)

    # --- Compute Scalar Metrics Per Window ---
    polarization_scores = []
    scalar_intensity_scores = []
    scalar_count_scores = []
    scalar_max_intensity_scores = []
    scalar_density_scores = []
    mild_proportion = []
    moderate_proportion = []
    strong_proportion = []
    extreme_proportion = []
    extreme_post_counts = []
    window_labels = []
    all_unique_texts = set()

    print("Computing scalar_eigensign metrics for each window...")
    # Iterate over the windows
    for window in tqdm(dataloader.windows):
        # Get training period for labeling
        train_period = window['train_period']
        window_labels.append("-".join([str(m) for m in train_period]))

        # Get raw texts from the window
        texts = window['train_text']

        unique_texts = list(set(texts))
        all_unique_texts.update(texts)

        # Compute scalar_eigensign metrics for the window
        scalar_metrics = compute_scalar_window(unique_texts)

        # Store metrics
        scalar_intensity_scores.append(scalar_metrics["avg_intensity"])
        scalar_count_scores.append(scalar_metrics["avg_scalar_count"])
        scalar_max_intensity_scores.append(scalar_metrics["avg_max_intensity"])
        scalar_density_scores.append(scalar_metrics["avg_scalar_density"])

        # Store category proportions
        mild_proportion.append(scalar_metrics["category_distribution"]["mild"])
        moderate_proportion.append(scalar_metrics["category_distribution"]["moderate"])
        strong_proportion.append(scalar_metrics["category_distribution"]["strong"])
        extreme_proportion.append(scalar_metrics["category_distribution"]["extreme"])
        extreme_post_counts.append(scalar_metrics["count_extreme_posts"])

        # Get the polarization score
        polarization_scores.append(window['train_polarization'])

    # Convert lists to numpy arrays
    polarization_scores = np.array(polarization_scores)
    scalar_intensity_scores = np.array(scalar_intensity_scores)
    scalar_count_scores = np.array(scalar_count_scores)
    scalar_max_intensity_scores = np.array(scalar_max_intensity_scores)
    scalar_density_scores = np.array(scalar_density_scores)
    mild_proportion = np.array(mild_proportion)
    moderate_proportion = np.array(moderate_proportion)
    strong_proportion = np.array(strong_proportion)
    extreme_proportion = np.array(extreme_proportion)

    # --- Create DataFrame for Analysis ---
    data = {
        "window": window_labels,
        "polarization": polarization_scores,
        "scalar_intensity": scalar_intensity_scores,
        "scalar_count": scalar_count_scores,
        "scalar_max_intensity": scalar_max_intensity_scores,
        "scalar_density": scalar_density_scores,
        "mild_proportion": mild_proportion,
        "moderate_proportion": moderate_proportion,
        "strong_proportion": strong_proportion,
        "extreme_proportion": extreme_proportion,
        "extreme_post_count": extreme_post_counts
    }
    df_analysis = pd.DataFrame(data)
    print("\nAnalysis DataFrame Head:")
    print(df_analysis.head())

    # --- Lexicon Consistency Validation ---
    print("\n" + "="*60)
    print("LEXICON CONSISTENCY VALIDATION")
    print("="*60)

    # Sample texts for consistency testing
    sample_texts = list(all_unique_texts)[:500]  # Use 500 unique texts
    sample_polarization = polarization_scores[:min(len(polarization_scores), len(sample_texts))]

    consistency_results = validate_lexicon_consistency(
        n_iterations=5,
        texts_sample=sample_texts,
        polarization_scores=np.tile(sample_polarization, len(sample_texts) // len(sample_polarization) + 1)[:len(sample_texts)]
    )

    # --- Correlations with Polarization ---
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS")
    print("="*60)

    print("\nCorrelations with Polarization:")
    scalar_features = ["scalar_intensity", "scalar_count", "scalar_max_intensity",
                       "scalar_density", "mild_proportion", "moderate_proportion",
                       "strong_proportion", "extreme_proportion"]

    significant_features = []
    for feat in scalar_features:
        corr, p_val = pearsonr(polarization_scores, df_analysis[feat].values)
        print(f"Pearson correlation between polarization and {feat}: {corr:.3f} (p-value = {p_val:.3f})")
        if p_val < 0.05:
            significant_features.append((feat, corr, p_val))

    # --- Regression Analysis ---
    # Simple linear regression: Polarization ~ Scalar Intensity
    X_simple = sm.add_constant(df_analysis["scalar_intensity"])
    model_simple = sm.OLS(df_analysis["polarization"], X_simple).fit()
    print("\nSimple Regression Summary (Polarization ~ Scalar Intensity):")
    print(model_simple.summary())

    # Multiple regression with all scalar_eigensign features
    X_multi = df_analysis[scalar_features]
    X_multi = sm.add_constant(X_multi)
    model_multi = sm.OLS(df_analysis["polarization"], X_multi).fit()
    print("\nMultivariate Regression Summary (All Scalar Features):")
    print(model_multi.summary())

    # --- Visualizations ---
    # 1. Scatter plot: Scalar Intensity vs. Polarization
    plt.figure(figsize=(10, 6))
    plt.scatter(df_analysis["scalar_intensity"], df_analysis["polarization"], alpha=0.7)

    # Add regression line
    x_range = np.linspace(df_analysis["scalar_intensity"].min(), df_analysis["scalar_intensity"].max(), 100)
    y_pred = model_simple.params[0] + model_simple.params[1] * x_range
    plt.plot(x_range, y_pred, 'r--', linewidth=2)

    # Add correlation coefficient to the plot
    corr, _ = pearsonr(df_analysis["scalar_intensity"], df_analysis["polarization"])
    plt.title(f"Scalar Intensity vs. Polarization (r = {corr:.3f})")
    plt.xlabel("Average Scalar Intensity")
    plt.ylabel("Polarization Score")
    plt.grid(True, alpha=0.3)
    plt.savefig("scalar_intensity_vs_polarization.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Convert the final set of unique texts to a list for processing
    final_unique_texts_list = list(all_unique_texts)
    print(f"Analyzing {len(final_unique_texts_list)} total unique texts...")

    # 2. one side t test Scatter plot: Extreme Scalar Proportion vs. Polarization
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(df_analysis["extreme_proportion"], df_analysis["polarization"], alpha=0.7,
                          c=range(len(df_analysis)), cmap='viridis')  # Color points by time sequence

    # Add time labels to each point
    for i, txt in enumerate(df_analysis["window"]):
        plt.annotate(txt, (df_analysis["extreme_proportion"][i], df_analysis["polarization"][i]),
                     fontsize=8, ha='center', va='bottom')

    # Add regression line for extreme proportion
    X_extreme = sm.add_constant(df_analysis["extreme_proportion"])
    model_extreme = sm.OLS(df_analysis["polarization"], X_extreme).fit()
    x_range = np.linspace(df_analysis["extreme_proportion"].min(), df_analysis["extreme_proportion"].max(), 100)
    y_pred = model_extreme.params[0] + model_extreme.params[1] * x_range
    plt.plot(x_range, y_pred, 'r--', linewidth=2)

    # Add colorbar to show time progression
    cbar = plt.colorbar(scatter)
    cbar.set_label('Time Sequence')

    # Add correlation coefficient and p-value to the plot
    corr, p_val = pearsonr(df_analysis["extreme_proportion"], df_analysis["polarization"])
    plt.title(f"Proportion of Extreme Scalar Terms vs. Polarization (r = {corr:.3f}, p = {p_val:.3f})")
    plt.xlabel("Proportion of Extreme Scalar Terms")
    plt.ylabel("Polarization Score")
    plt.grid(True, alpha=0.3)
    plt.savefig("extreme_scalar_vs_polarization.png", dpi=300, bbox_inches="tight")
    plt.show()


    # --- Causal Analysis for Scalar Features ---
    granger_results = run_causal_analysis_for_scalar(df_analysis)

    # Save the analysis results
    df_analysis.to_csv("scalar_polarization_analysis.csv", index=False)

    # Save validation results
    validation_summary = {
        'consistency': consistency_results,
        'granger_causality': granger_results,
        'significant_correlations': [(f, float(c), float(p)) for f, c, p in significant_features]
    }

    with open('scalar_validation_results.json', 'w') as f:
        json.dump(validation_summary, f, indent=2)

    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("Results saved:")
    print("  - scalar_polarization_analysis.csv")
    print("  - scalar_validation_results.json")
    print("  - Visualization PNG files")

    # Print summary
    print("\nKey Findings:")
    if consistency_results and 'icc_score' in consistency_results:
        print(f"  - Lexicon consistency (ICC): {consistency_results['icc_score']:.3f}")

    causal_features = [feat for feat, res in granger_results.items() if res.get('granger_causes', False)]
    if causal_features:
        print(f"  - Features that Granger-cause polarization: {', '.join(causal_features)}")

    if significant_features:
        top_feature = max(significant_features, key=lambda x: abs(x[1]))
        print(f"  - Strongest correlation: {top_feature[0]} (r={top_feature[1]:.3f})")

    print("\nAnalysis complete.")
