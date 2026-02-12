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
│   ├── graph_construction/     # Network building from text and synthetic benchmarks
│   ├── linguistic_analysis/    # Language feature analysis
│   └── utils/                  # Core utilities
├── data/                       # Dataset files
├── models/                     # Pretrained models
└── configs/                    # Configuration files
```

## Running the Main Experiments

The project is organized around three stages: (1) build signed networks (discrete and continuous weights), (2) analyze language–polarization associations, and (3) run downstream benchmarks such as forecasting and synthetic validation. All commands below assume the Reddit Brexit dataset at `data/raw/brexit_with_text_fraction_1.csv` and a LoRA adapter directory at `models/pretrained_adapters/lora` (created via the fine-tuning step).

### 1. Continuous vs. Discrete Signed Edges
1. **(Optional) Fine-tune LoRA adapters**
   ```bash
   python src/graph_construction/llama_finetuning/fine_tune.py \
       --model_type lora \
       --config configs/llama_config.json \
       --data_path data/raw/brexit_with_text_fraction_1.csv \
       --output_dir models/pretrained_adapters/lora
   ```
   This trains only the LoRA adapters attached to `meta-llama/Llama-3.2-1B` using the prompt template and label verbalizers from `configs/llama_config.json`.
2. **(Optional) Regenerate continuous stance weights**
   ```bash
   python src/graph_construction/llama_finetuning/predict_weights.py
   ```
   The script loads the adapters from `models/pretrained_adapters/lora`, scores all conversation pairs, and writes the cached logits/weights consumed later by `BrexitTemporalDataLoader`. In most cases the cache shipped with the repository (`text_features.pt`, `my_llama_weights.json`) is sufficient, so you can skip these steps unless you re-train the adapters. Pass a different adapter directory by editing the `adapter_path` variable or setting the `LLAMA_LORA_PATH` environment variable before invoking the script.

### 2. Language–Polarization Association Studies
The driver `src/linguistic_analysis/run_analysis_with_models.py` produces scalar-claim, toxicity, and perplexity outputs together with the polarization correlations. Set `--polarization_metric` to either `eigensign` (normalized Rayleigh quotient) or `frustration` (flipped frustration index).

```bash
# Continuous (default) language package using flipped frustration
python src/linguistic_analysis/run_analysis_with_models.py \
    --all \
    --csv_path data/raw/brexit_with_text_fraction_1.csv \
    --start_window 20 \
    --polarization_metric frustration \
    --output_dir outputs/paper_language_frustration

# Repeat with Eigen-Sign
python src/linguistic_analysis/run_analysis_with_models.py \
    --all \
    --csv_path data/raw/brexit_with_text_fraction_1.csv \
    --start_window 20 \
    --polarization_metric eigensign \
    --output_dir outputs/paper_language_eigensign
```

> **Note**: The toxicity pipeline downloads the `unitary/toxic-bert` model. Run `huggingface-cli login` if the machine is not already authenticated to Hugging Face.

### 3. Lagged Polarization Forecasting (Random Forest)
Evaluates whether lagged language signals improve one-step-ahead polarization prediction. The script rebuilds the monthly features under both continuous and discrete edge weights.

```bash
# Predict normalized Eigen-Sign (continuous + discrete internally)
python src/experiments/polarization_lagged_rf.py \
    --polarization_metric eigensign

# Predict flipped frustration index
python src/experiments/polarization_lagged_rf.py \
    --polarization_metric frustration
```

Key outputs live in `outputs/lagged_polarization_rf/<metric>/<weight_type>/`:

- `leaderboard.csv`: baseline vs. augmented MSE and fractional gain.
- `feature_importances.csv`: RandomForest feature importances.
- `partial_dependence_slopes.csv`: slopes of partial dependence curves for each predictor.

### 4. Synthetic Benchmarks (Eigen vs. Frustration ARI)
Measures partition agreement between Eigen-Sign and frustration minimization on controlled signed networks.

```bash
python src/experiments/ARI_comparison.py \
    --sbm_edge_probability 0.2 \
    --sbm_eta_points 10 \
    --ba_noise_points 10 \
    --ba_m_attach 2,4,6 \
    --num_nodes 110
```

This produces:

- `outputs/ari_experiments/sbm_density_0p200/ari_results.csv` and `ari_vs_polarization_sbm.png`.
- `outputs/ari_experiments/ba_m2_4_6/ari_results.csv` and `ari_vs_polarization_ba.png`.

### 5. LLaMA Attention Probe (Optional Diagnostic)
Quantifies how much attention the stance model pays to scalar and toxicity lexicons.

```bash
python src/experiments/attention_analysis.py \
    --llama_model_path models/pretrained_adapters/lora \
    --dataset_path data/raw/brexit_with_text_fraction_1.csv \
    --output_dir outputs/attention_analysis
```

### 6. Continuous vs. Discrete Ablation Notes
Most scripts automatically process both continuous and discrete settings (e.g., `polarization_lagged_rf.py`). To force discrete-only analyses, set `--use_features False` in dataloader-based scripts or post-filter the outputs located in `outputs/.../discrete/`.

## Tips & Troubleshooting
- **GPU vs. CPU**: All commands run on CPU by default. Use `--llama_device cuda` for GPU-backed scoring if available.
- **Hugging Face models**: Ensure the machine has access to `meta-llama/Llama-3.2-1B` (for the base model) and `unitary/toxic-bert` (for toxicity scoring).
- **Intermediate caches**: The dataloader writes LLaMA logits and window dumps to `my_llama_weights.json` and `text_features.pt`. Delete them if you fine-tune a new adapter and want to rebuild from scratch.
