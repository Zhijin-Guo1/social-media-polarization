# Linguistic Analysis Module

## Overview
This module tests the hypothesis that **extreme language events (heavy tails)** drive network polarization, not average discourse patterns.

## Core Files

### 1. `integrated_analysis.py`
**Main entry point** - Orchestrates the complete analysis pipeline:
- Two-pass processing: First determines extreme thresholds, then computes proportions
- Progressive filtering: Correlation → Causation → Prediction
- Only advances features that pass each validation stage

### 2. `heavy_tail_analysis.py`
Analyzes extreme cases in language features:
- Computes thresholds (e.g., 90th percentile) for defining "extreme"
- Calculates proportion of extreme cases per time window
- Tests for power-law distributions
- Shows cumulative impact (e.g., "top 5% contribute 40% of toxicity")

### 3. `correlation_analysis.py`
Enhanced with causal inference methods:
- Basic correlations between features and polarization
- **Granger causality tests** - Does feature at t-1 predict polarization at t?
- **Lead-lag analysis** - Which comes first?
- Regression diagnostics and cross-validation

### 4. `scalar_claims.py`
Analyzes intensity of scalar language:
- Identifies scalar terms (e.g., "extremely", "absolutely")
- **Lexicon validation** - Tests consistency across multiple generations
- Focuses on extreme scalar usage in political discourse

### 5. `statistical_models.py`
Consolidated regression framework:
- OLS with comprehensive diagnostics
- Automatic model selection based on diagnostic failures
- Robust and regularized regression options
- Instrumental variables for causal inference

## Usage

```python
# Run complete analysis
python integrated_analysis.py

# Or import for custom analysis
from integrated_analysis import IntegratedPolarizationAnalysis
analyzer = IntegratedPolarizationAnalysis()
results = analyzer.run_complete_analysis()
```

## Key Metrics

- **Toxicity extreme proportion**: % of posts above 90th percentile toxicity
- **Scalar extreme proportion**: % of posts with extreme intensity language
- **Sentiment extreme proportion**: % of posts with extremely negative sentiment
- **Perplexity extreme proportion**: % of highly complex/unusual texts

## Main Finding

Proportion of extreme cases (top 5-10% most toxic/intense) better predicts polarization than average scores, supporting the heavy-tail hypothesis of polarization dynamics.