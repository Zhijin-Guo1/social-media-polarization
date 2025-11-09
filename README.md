# Social Media Polarization Analysis

## Overview
Implementation of "Bridging Social Structure and Discourse: Quantifying Polarization and Its Relation to Language Use in Signed Networks"

## Key Features
- **Signed Network Construction**: Fine-tuning LLaMA to predict continuous agreement/disagreement scores
- **Two-step Polarization Measurement**: Network partitioning + quantification metrics
- **Language Feature Analysis**: Toxicity, sentiment, scalar claims, perplexity correlation
- **Synthetic & Real-world Support**: Works with both synthetic networks and Reddit data

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## Project Structure
```
social-media-polarization/
├── src/
│   ├── graph_construction/     # Network building from text
│   ├── polarization_metrics/   # Polarization measurement
│   ├── linguistic_analysis/    # Language feature analysis
│   └── utils/                  # Core utilities
├── data/                       # Dataset files
├── models/                     # Pretrained models
└── configs/                    # Configuration files
```

## Quick Start

```python
from src.linguistic_analysis.main_analysis import plot_polarization_scores

# Run analysis
plot_polarization_scores(
    csv_path='data/raw/labeled_data.csv',
    text_features_path='data/processed/text_features.pt'
)
```

## Language Feature Experiments

The unified driver `src/linguistic_analysis/run_analysis_with_models.py` can reproduce the scalar-claim and toxicity studies with either polarization metric:

```bash
# Scalar claims – frustration index (default)
python src/linguistic_analysis/run_analysis_with_models.py \
    --scalar_claims \
    --csv_path data/raw/brexit_with_text_fraction_1.csv \
    --llama_device cpu \
    --start_window 20 \
    --polarization_metric frustration \
    --output_dir outputs/local_scalar_frustration

# Scalar claims – eigensign
python src/linguistic_analysis/run_analysis_with_models.py \
    --scalar_claims \
    --csv_path data/raw/brexit_with_text_fraction_1.csv \
    --llama_device cpu \
    --start_window 20 \
    --polarization_metric eigensign \
    --output_dir outputs/local_scalar_eigensign

# Toxicity – frustration index (threshold 0.85)
python src/linguistic_analysis/run_analysis_with_models.py \
    --toxicity \
    --csv_path data/raw/brexit_with_text_fraction_1.csv \
    --llama_device cpu \
    --start_window 20 \
    --toxicity_extreme_threshold 0.85 \
    --polarization_metric frustration \
    --output_dir outputs/local_toxicity_frustration

# Toxicity – eigensign (threshold 0.85)
python src/linguistic_analysis/run_analysis_with_models.py \
    --toxicity \
    --csv_path data/raw/brexit_with_text_fraction_1.csv \
    --llama_device cpu \
    --start_window 20 \
    --toxicity_extreme_threshold 0.85 \
    --polarization_metric eigensign \
    --output_dir outputs/local_toxicity_eigensign
```

> **Note**: The toxicity pipeline downloads `unitary/toxic-bert`. Run `huggingface-cli login` beforehand if the machine has not been authenticated for that model.
