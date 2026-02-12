"""Measure attention mass devoted to custom lexicons in the fine-tuned LLaMA model."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"

import sys
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from linguistic_analysis.scalar_claims import scalar_lexicon  # type: ignore

# Default lexicons -----------------------------------------------------------
TOXIC_WORDS = tuple(
    word.lower()
    for word in [
        "idiot",
        "stupid",
        "hate",
        "disgusting",
        "racist",
        "bigot",
        "moron",
        "trash",
        "nazi",
        "scum",
    ]
)

CONTROL_WORDS = tuple(
    word.lower()
    for word in [
        "sometimes",
        "often",
        "many",
        "however",
        "said",
        "thought",
        "table",
        "people",
        "maybe",
        "perhaps",
    ]
)


@dataclass
class AttentionConfig:
    llama_model_path: Path
    dataset_path: Path
    sample_size: int = 10_000
    random_seed: int = 42
    output_dir: Path = PROJECT_ROOT / "outputs" / "attention_analysis"
    scalar_words: Sequence[str] = ()
    toxic_words: Sequence[str] = TOXIC_WORDS
    control_words: Sequence[str] = CONTROL_WORDS
    max_length: int = 512
    prompt_template: str = (
        "sentence1: {sentence1} sentence2: {sentence2}. "
        "The relationship between these two sentences is:"
    )


@dataclass
class AttentionResult:
    category: str
    attention_sum: float
    token_count: int

    def average(self) -> float:
        return self.attention_sum / self.token_count if self.token_count > 0 else 0.0


def load_dataset(csv_path: Path) -> List[str]:
    import csv

    rows: List[str] = []
    with csv_path.open() as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            text = row.get("text")
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if stripped:
                rows.append(stripped)
    return rows


def build_prompt(text: str, template: str) -> str:
    lower = text.lower()
    parent_marker = "parent_text:"
    child_marker = "child_text:"
    if parent_marker in lower and child_marker in lower:
        try:
            parent_start = lower.index(parent_marker) + len(parent_marker)
            child_start = lower.index(child_marker)
            parent_text = text[parent_start:child_start].strip()
            child_text = text[child_start + len(child_marker) :].strip()
            if parent_text or child_text:
                return template.format(
                    sentence1=parent_text,
                    sentence2=child_text,
                )
        except ValueError:
            pass
    return template.format(sentence1=text, sentence2="")


def build_token_sets(tokenizer: AutoTokenizer, words: Sequence[str]) -> List[List[int]]:
    token_sets: List[List[int]] = []
    for word in words:
        variants = {word, " " + word}
        for variant in variants:
            tokens = tokenizer.encode(variant, add_special_tokens=False)
            if tokens:
                token_sets.append(tokens)
    return token_sets


def find_token_indices(input_ids: torch.Tensor, token_sets: List[List[int]]) -> List[int]:
    if not token_sets:
        return []
    seq = input_ids.tolist()
    matches: List[int] = []
    for token_seq in token_sets:
        k = len(token_seq)
        if k == 1:
            token = token_seq[0]
            matches.extend([idx for idx, val in enumerate(seq) if val == token])
        else:
            for i in range(len(seq) - k + 1):
                if seq[i : i + k] == token_seq:
                    matches.append(i)
    return sorted(set(matches))


def compute_attention_mass(
    attention_matrix: torch.Tensor,
    target_indices: Sequence[int],
    final_index: int,
) -> float:
    if not target_indices:
        return 0.0
    attention_row = attention_matrix[final_index]
    mass = attention_row[target_indices].sum().item()
    return mass


def _final_token_index(input_ids: Sequence[int], tokenizer: AutoTokenizer) -> int:
    if not input_ids:
        return 0
    eos_id = tokenizer.eos_token_id
    final_idx = len(input_ids) - 1
    if eos_id is not None and len(input_ids) > 1 and input_ids[-1] == eos_id:
        final_idx -= 1
    return max(final_idx, 0)


def filter_texts(texts: Sequence[str], patterns: Sequence[re.Pattern[str]]) -> List[str]:
    if not patterns:
        return list(texts)
    filtered: List[str] = []
    for text in texts:
        lowered = text.lower()
        if any(p.search(lowered) for p in patterns):
            filtered.append(text)
    return filtered


def build_regex(words: Sequence[str]) -> List[re.Pattern[str]]:
    return [re.compile(r"\\b{}\\b".format(re.escape(word))) for word in words]


def measure_attention(
    cfg: AttentionConfig,
) -> Tuple[
    float,
    float,
    float,
    Dict[str, Tuple[str, str, np.ndarray, np.ndarray, List[int], int]],
]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.llama_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg.llama_model_path, output_attentions=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    if not cfg.scalar_words:
        extreme_scalar_words = [
            word.lower()
            for word, score in scalar_lexicon.items()
            if isinstance(score, (int, float)) and score >= 0.9
        ]
    else:
        extreme_scalar_words = [word.lower() for word in cfg.scalar_words]

    scalar_token_sets = build_token_sets(tokenizer, extreme_scalar_words)
    toxic_token_sets = build_token_sets(tokenizer, cfg.toxic_words)
    control_token_sets = build_token_sets(tokenizer, cfg.control_words)

    texts = load_dataset(cfg.dataset_path)
    scalar_patterns = build_regex(extreme_scalar_words)
    toxic_patterns = build_regex(cfg.toxic_words)
    control_patterns = build_regex(cfg.control_words)

    filtered_texts = [
        text
        for text in texts
        if any(
            p.search(text.lower())
            for p in (scalar_patterns + toxic_patterns + control_patterns)
        )
    ]
    if not filtered_texts:
        filtered_texts = list(texts)
    rng = random.Random(cfg.random_seed)
    rng.shuffle(filtered_texts)
    sample_texts = filtered_texts[: cfg.sample_size]

    device = next(model.parameters()).device
    total_scalar = AttentionResult("scalar", 0.0, 0)
    total_toxic = AttentionResult("toxic", 0.0, 0)
    total_control = AttentionResult("control", 0.0, 0)

    example_records: Dict[str, Tuple[str, str, np.ndarray, np.ndarray, List[int], int]] = {}

    for text in tqdm(sample_texts, desc="Measuring attention"):
        prompt_text = build_prompt(text, cfg.prompt_template)
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=True,
            max_length=cfg.max_length,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
        attentions = outputs.attentions[-1].mean(dim=1)[0].detach().cpu()

        input_ids = inputs["input_ids"][0].cpu()
        scalar_indices = find_token_indices(input_ids, scalar_token_sets)
        toxic_indices = find_token_indices(input_ids, toxic_token_sets)
        control_indices = find_token_indices(input_ids, control_token_sets)

        final_idx = _final_token_index(input_ids.tolist(), tokenizer)

        seq_len = input_ids.numel()

        if scalar_indices:
            mass = compute_attention_mass(attentions, scalar_indices, final_idx)
            total_scalar.attention_sum += mass / len(scalar_indices)
            total_scalar.token_count += 1
            if "scalar" not in example_records and seq_len <= 40:
                example_records["scalar"] = (
                    text,
                    prompt_text,
                    input_ids.numpy(),
                    attentions.numpy(),
                    scalar_indices,
                    final_idx,
                )
        if toxic_indices:
            mass = compute_attention_mass(attentions, toxic_indices, final_idx)
            total_toxic.attention_sum += mass / len(toxic_indices)
            total_toxic.token_count += 1
            if "toxic" not in example_records and seq_len <= 40:
                example_records["toxic"] = (
                    text,
                    prompt_text,
                    input_ids.numpy(),
                    attentions.numpy(),
                    toxic_indices,
                    final_idx,
                )
        if control_indices:
            mass = compute_attention_mass(attentions, control_indices, final_idx)
            total_control.attention_sum += mass / len(control_indices)
            total_control.token_count += 1
            if "control" not in example_records and seq_len <= 40:
                example_records["control"] = (
                    text,
                    prompt_text,
                    input_ids.numpy(),
                    attentions.numpy(),
                    control_indices,
                    final_idx,
                )

    return (
        total_scalar.average(),
        total_toxic.average(),
        total_control.average(),
        example_records,
    )


def plot_results(results: Tuple[float, float, float], output_dir: Path) -> None:
    categories = ["Scalar", "Toxic", "Control"]
    values = list(results)

    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.bar(categories, values, color=["tab:blue", "tab:red", "tab:gray"])
    plt.ylabel("Average Attention Mass")
    plt.title("LLaMA Attention to Custom Lexicons")
    plt.tight_layout()
    plt.savefig(output_dir / "attention_bar_chart.png", dpi=300)
    plt.close()

    with (output_dir / "attention_summary.json").open("w") as fh:
        json.dump({cat: val for cat, val in zip(categories, values)}, fh, indent=2)


def plot_heatmap(
    tokenizer: AutoTokenizer,
    record: Tuple[str, str, np.ndarray, np.ndarray, List[int], int],
    output_path: Path,
) -> None:
    raw_text, prompt_text, input_ids, attention_matrix, indices, final_idx = record
    if hasattr(input_ids, "tolist"):
        id_list = input_ids.tolist()
    else:
        id_list = list(input_ids)
    tokens = tokenizer.convert_ids_to_tokens(id_list)
    cleaned_tokens = []
    for token in tokens:
        cleaned = token.replace("▁", " ").replace("Ġ", " ").strip()
        cleaned_tokens.append(cleaned or token)

    weights = attention_matrix[final_idx]
    fig, ax = plt.subplots(figsize=(max(8, len(tokens) * 0.35), 3.5))
    cax = ax.imshow(weights.reshape(1, -1), aspect="auto", cmap="viridis")
    ax.set_yticks([])
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(cleaned_tokens, rotation=90, fontsize=8)
    for idx in indices:
        ax.axvline(idx, color="white", linestyle="--", alpha=0.6)
    ax.axvline(final_idx, color="red", linestyle="-", linewidth=1.0, alpha=0.8)
    final_token_str = cleaned_tokens[final_idx] if 0 <= final_idx < len(cleaned_tokens) else "(unknown)"
    ax.set_title(f"Attention from final token '{final_token_str}'")
    fig.colorbar(cax, orientation="vertical", pad=0.02, fraction=0.08)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    with output_path.with_suffix(".txt").open("w") as fh:
        fh.write("RAW:\n" + raw_text + "\n\nPROMPT:\n" + prompt_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure LLaMA attention on custom lexicons")
    parser.add_argument("--model", type=str, required=True, help="Path to fine-tuned LLaMA model")
    parser.add_argument("--dataset", type=str, required=True, help="CSV file containing 'text' column")
    parser.add_argument("--sample_size", type=int, default=2_000, help="Number of posts to sample")
    parser.add_argument("--output_dir", type=str, default=str(AttentionConfig.output_dir), help="Output directory")
    args = parser.parse_args()

    cfg = AttentionConfig(
        llama_model_path=Path(args.model),
        dataset_path=Path(args.dataset),
        sample_size=args.sample_size,
        output_dir=Path(args.output_dir),
    )

    scalar_avg, toxic_avg, control_avg, example_records = measure_attention(cfg)
    plot_results((scalar_avg, toxic_avg, control_avg), cfg.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(cfg.llama_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for category, filename in (
        ("scalar", "example_scalar_heatmap.png"),
        ("toxic", "example_toxic_heatmap.png"),
        ("control", "example_control_heatmap.png"),
    ):
        record = example_records.get(category)
        if record is not None:
            plot_heatmap(tokenizer, record, cfg.output_dir / filename)

    print("Average attention (scalar):", scalar_avg)
    print("Average attention (toxic):", toxic_avg)
    print("Average attention (control):", control_avg)


if __name__ == "__main__":
    main()
