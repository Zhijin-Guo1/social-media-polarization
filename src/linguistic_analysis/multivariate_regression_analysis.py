"""Run multivariate regressions linking eigensign polarization to language features."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import pandas as pd
import statsmodels.formula.api as smf


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_SCALAR_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "scalar_eigensign",
    "run_04",
    "scalar_polarization_analysis.csv",
)
DEFAULT_TOXICITY_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "toxicity_eigensign",
    "toxicity",
    "toxicity_analysis.csv",
)
DEFAULT_PERPLEXITY_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "perplexity_gpu_eigensign",
    "perplexity",
    "perplexity_analysis.csv",
)


@dataclass
class RegressionResult:
    formula: str
    summary_text: str


def load_scalar_features(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "polarization_metric" in df.columns:
        df = df[df["polarization_metric"] == "eigensign"]
    keep = {
        "window_label",
        "polarization",
        "scalar_intensity",
        "scalar_count",
        "scalar_max_intensity",
        "scalar_density",
        "extreme_proportion",
    }
    missing = keep - set(df.columns)
    if missing:
        raise ValueError(f"Scalar CSV missing columns: {missing}")
    df = df[list(keep)].copy()
    df.rename(
        columns={
            "polarization": "polarization_scalar",
            "extreme_proportion": "scalar_extreme_prop",
            "scalar_intensity": "scalar_intensity_mean",
        },
        inplace=True,
    )
    return df


def load_toxicity_features(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "polarization_metric" in df.columns:
        df = df[df["polarization_metric"] == "eigensign"]
    keep = {
        "window_label",
        "polarization",
        "toxicity_mean",
        "extreme_proportion",
    }
    missing = keep - set(df.columns)
    if missing:
        raise ValueError(f"Toxicity CSV missing columns: {missing}")
    df = df[list(keep)].copy()
    df.rename(
        columns={
            "polarization": "polarization_toxicity",
            "extreme_proportion": "toxicity_extreme_prop",
        },
        inplace=True,
    )
    return df


def load_perplexity_features(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "polarization_metric" in df.columns:
        df = df[df["polarization_metric"] == "eigensign"]
    keep = {
        "window_label",
        "polarization",
        "perplexity_mean",
        "perplexity_median",
        "perplexity_std",
        "perplexity_max",
        "extreme_proportion",
    }
    missing = keep - set(df.columns)
    if missing:
        raise ValueError(f"Perplexity CSV missing columns: {missing}")
    df = df[list(keep)].copy()
    df.rename(
        columns={
            "polarization": "polarization_perplexity",
            "extreme_proportion": "perplexity_extreme_prop",
        },
        inplace=True,
    )
    return df


def merge_features(
    scalar_csv: str = DEFAULT_SCALAR_PATH,
    toxicity_csv: str = DEFAULT_TOXICITY_PATH,
    perplexity_csv: str = DEFAULT_PERPLEXITY_PATH,
) -> pd.DataFrame:
    scalar_df = load_scalar_features(scalar_csv)
    toxicity_df = load_toxicity_features(toxicity_csv)
    perplexity_df = load_perplexity_features(perplexity_csv)

    merged = scalar_df.merge(toxicity_df, on="window_label", how="inner")
    merged = merged.merge(perplexity_df, on="window_label", how="inner")

    merged["polarization"] = merged["polarization_scalar"]
   
    cols_to_keep = [
        "window_label",
        "polarization",
        "scalar_extreme_prop",
        "scalar_intensity_mean",
        "scalar_count",
        "scalar_max_intensity",
        "scalar_density",
        "toxicity_extreme_prop",
        "toxicity_mean",
        "perplexity_mean",
        "perplexity_median",
        "perplexity_std",
        "perplexity_max",
        "perplexity_extreme_prop",
    ]

    for col in cols_to_keep:
        if col not in merged.columns:
            merged[col] = pd.NA
    return merged[cols_to_keep].dropna(subset=["polarization"])


def run_models(df: pd.DataFrame) -> List[RegressionResult]:
    df = df.dropna(subset=[
        "polarization",
        "scalar_extreme_prop",
        "toxicity_extreme_prop",
        "perplexity_extreme_prop",
    ])

    df = df.reset_index(drop=True)

    models = {
        "Model 1": "polarization ~ scalar_extreme_prop",
        "Model 2": "polarization ~ scalar_extreme_prop + toxicity_extreme_prop",
        "Model 3": "polarization ~ scalar_extreme_prop + toxicity_extreme_prop + perplexity_extreme_prop",
        "Model 4": "polarization ~ scalar_extreme_prop + toxicity_extreme_prop + perplexity_extreme_prop + scalar_intensity_mean",
        "Model 5": "polarization ~ scalar_extreme_prop + toxicity_extreme_prop + perplexity_extreme_prop + scalar_intensity_mean + toxicity_mean",
    }

    results: List[RegressionResult] = []
    for name, formula in models.items():
        model = smf.ols(formula, data=df).fit(cov_type="HC3")
        summary = model.summary(title=name).as_text()
        results.append(RegressionResult(formula=formula, summary_text=summary))
    return results


def main() -> None:
    df = merge_features()
    if df.empty:
        raise RuntimeError("Merged dataframe is empty; verify the CSV paths and contents.")
    results = run_models(df)
    for res in results:
        print("\n" + "=" * 80)
        print(res.summary_text)


if __name__ == "__main__":
    main()
