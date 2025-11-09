#!/usr/bin/env python3
"""Post-hoc comparison between GPT-generated scalar_eigensign lexicons and psycholinguistic norms."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent / "scalar_eigensign"
DEFAULT_OUTPUT_DIR = DEFAULT_LEXICON_DIR / "norms_analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare GPT-generated scalar_eigensign lexicons against psycholinguistic norms.")
    parser.add_argument(
        "--norms_path",
        required=True,
        help="Path to CSV containing psycholinguistic norms for scalar_eigensign/intensity words.",
    )
    parser.add_argument(
        "--norms_word_column",
        default="word",
        help="Column in the norms CSV that contains the lexical item (default: word).",
    )
    parser.add_argument(
        "--norms_score_column",
        default="intensity",
        help="Column in the norms CSV that contains the intensity/strength score (default: intensity).",
    )
    parser.add_argument(
        "--lexicon_dir",
        type=Path,
        default=DEFAULT_LEXICON_DIR,
        help="Directory containing run_* lexicon folders (default: scalar_eigensign).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to store comparison reports/plots (default: scalar_eigensign/norms_analysis).",
    )
    parser.add_argument(
        "--min_overlap",
        type=int,
        default=5,
        help="Minimum overlap size required to compute statistics (default: 5).",
    )
    parser.add_argument(
        "--scatter",
        action="store_true",
        help="Generate scatter plots for each run.",
    )
    return parser.parse_args()


@dataclass
class ComparisonResult:
    run_label: str
    overlap: int
    pearson_r: Optional[float]
    pearson_p: Optional[float]
    spearman_r: Optional[float]
    spearman_p: Optional[float]
    rmse: Optional[float]
    mae: Optional[float]
    slope: Optional[float]
    intercept: Optional[float]


def load_norms(path: Path | str, word_col: str, score_col: str) -> pd.DataFrame:
    norms = pd.read_csv(path)
    missing_columns = {word_col, score_col} - set(norms.columns)
    if missing_columns:
        raise ValueError(
            f"Norms file {path} missing required columns: {', '.join(sorted(missing_columns))}")

    norms = norms[[word_col, score_col]].copy()
    norms[word_col] = norms[word_col].astype(str).str.strip().str.lower()
    norms = norms.dropna(subset=[word_col, score_col])
    norms = norms.drop_duplicates(subset=word_col)
    norms.rename(columns={word_col: "word", score_col: "norm_score"}, inplace=True)
    return norms


def load_lexicon(path: Path) -> pd.DataFrame:
    with path.open() as fh:
        data: Dict[str, float] = json.load(fh)
    df = pd.DataFrame(
        {
            "word": [w.lower().strip() for w in data.keys()],
            "gpt_score": list(data.values()),
        }
    )
    df = df.dropna(subset=["word", "gpt_score"])
    df = df.drop_duplicates(subset="word")
    return df


def describe_overlap(df: pd.DataFrame, min_overlap: int) -> ComparisonResult:
    overlap = len(df)
    if overlap < min_overlap:
        return ComparisonResult(df.attrs.get("run_label", "unknown"), overlap, None, None, None,
                                None, None, None, None, None)

    pearson_r, pearson_p = stats.pearsonr(df["gpt_score"], df["norm_score"])
    spearman_r, spearman_p = stats.spearmanr(df["gpt_score"], df["norm_score"])
    rmse = float(np.sqrt(np.mean((df["gpt_score"] - df["norm_score"]) ** 2)))
    mae = float(np.mean(np.abs(df["gpt_score"] - df["norm_score"])))

    slope, intercept, _, _, _ = stats.linregress(df["norm_score"], df["gpt_score"])

    return ComparisonResult(
        df.attrs.get("run_label", "unknown"),
        overlap,
        pearson_r,
        pearson_p,
        spearman_r,
        spearman_p,
        rmse,
        mae,
        slope,
        intercept,
    )


def maybe_plot(df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(df["norm_score"], df["gpt_score"], alpha=0.7)
    min_val = min(df["norm_score"].min(), df["gpt_score"].min())
    max_val = max(df["norm_score"].max(), df["gpt_score"].max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Norm = GPT")
    plt.xlabel("Norm intensity")
    plt.ylabel("GPT intensity")
    plt.title(f"GPT vs norms ({df.attrs.get('run_label', 'run')})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    lexicon_dir: Path = args.lexicon_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    norms = load_norms(args.norms_path, args.norms_word_column, args.norms_score_column)

    results: List[ComparisonResult] = []
    detailed_frames: List[pd.DataFrame] = []

    run_dirs = sorted(
        p for p in lexicon_dir.iterdir()
        if p.is_dir() and p.name.startswith("run_") and (p / "lexicon.json").exists()
    )

    if not run_dirs:
        raise RuntimeError(f"No run_* directories found in {lexicon_dir}")

    for run_dir in run_dirs:
        lex_df = load_lexicon(run_dir / "lexicon.json")
        merged = pd.merge(lex_df, norms, on="word", how="inner")
        merged.attrs["run_label"] = run_dir.name

        merged_path = output_dir / f"{run_dir.name}_norms_comparison.csv"
        merged.to_csv(merged_path, index=False)
        detailed_frames.append(merged.assign(run_label=run_dir.name))

        result = describe_overlap(merged, args.min_overlap)
        results.append(result)

        if args.scatter and result.overlap >= args.min_overlap:
            plot_path = output_dir / f"{run_dir.name}_scatter.png"
            maybe_plot(merged, plot_path)

        # Also persist non-overlapping GPT-only terms for auditing.
        gpt_only = lex_df[~lex_df["word"].isin(merged["word"])]
        gpt_only_path = output_dir / f"{run_dir.name}_gpt_only_terms.csv"
        gpt_only.to_csv(gpt_only_path, index=False)

    summary_df = pd.DataFrame([r.__dict__ for r in results])
    summary_path = output_dir / "norms_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    combined_path = output_dir / "norms_overlap_combined.csv"
    if detailed_frames:
        pd.concat(detailed_frames, ignore_index=True).to_csv(combined_path, index=False)

    print(f"Comparison complete. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
