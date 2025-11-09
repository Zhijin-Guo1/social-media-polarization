"""Utilities for computing GPT-2 perplexity scores and window summaries."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from typing import Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import numpy as np

try:  # transformers/torch might be optional in certain test environments
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
except ImportError:  # pragma: no cover - runtime dependency
    torch = None  # type: ignore
    GPT2LMHeadModel = None  # type: ignore
    GPT2TokenizerFast = None  # type: ignore


GPT2_MODEL_NAME = "gpt2"
MAX_SEQUENCE_LENGTH = 512


class PerplexityModelNotAvailable(RuntimeError):
    """Raised when GPT-2 resources are unavailable."""


def _get_device() -> torch.device:
    if torch is None:
        raise PerplexityModelNotAvailable("PyTorch is required for perplexity computation.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def get_gpt2_model() -> Tuple[GPT2TokenizerFast, GPT2LMHeadModel, torch.device]:
    if torch is None or GPT2LMHeadModel is None or GPT2TokenizerFast is None:
        raise PerplexityModelNotAvailable("transformers is required for perplexity computation.")

    device = _get_device()
    tokenizer = GPT2TokenizerFast.from_pretrained(GPT2_MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(GPT2_MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def score_texts(texts: Sequence[str]) -> np.ndarray:
    """Compute perplexity for each text, returning NaN for empty inputs."""

    scores = np.full(len(texts), np.nan, dtype=np.float32)
    if not texts:
        return scores

    tokenizer, model, device = get_gpt2_model()

    for idx, text in enumerate(texts):
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        if not stripped:
            continue
        try:
            encodings = tokenizer(
                stripped,
                return_tensors='pt',
                truncation=True,
                max_length=MAX_SEQUENCE_LENGTH,
            )
            if encodings.input_ids.size(-1) == 0:
                continue
            encodings = {k: v.to(device) for k, v in encodings.items()}
            with torch.no_grad():
                outputs = model(**encodings, labels=encodings['input_ids'])
                loss = outputs.loss
            scores[idx] = float(torch.exp(loss).detach().cpu())
        except Exception:  # pragma: no cover - defensive
            scores[idx] = np.nan

    return scores


@dataclass
class PerplexitySummary:
    mean: float
    median: float
    std: float
    maximum: float
    p90_threshold: float
    extreme_proportion: float
    extreme_count: int
    n_valid: int
    n_total: int


def _canonicalize_texts(texts: Iterable[str]) -> List[str]:
    """Deduplicate texts while preserving order and removing blanks."""

    seen = set()
    ordered: List[str] = []
    for text in texts:
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        if not stripped:
            continue
        if stripped in seen:
            continue
        seen.add(stripped)
        ordered.append(stripped)
    return ordered


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def _load_cached_scores(cache_path: str) -> Optional[pd.DataFrame]:
    try:
        if not os.path.exists(cache_path):
            return None
        df = pd.read_csv(cache_path)
        if {'text', 'perplexity'}.issubset(df.columns):
            return df
    except Exception:
        return None
    return None


def _save_scores(cache_path: str, texts: Sequence[str], scores: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            'text': list(texts),
            'text_hash': [_hash_text(t) for t in texts],
            'perplexity': scores.astype(np.float64),
        }
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def compute_scores_with_cache(
    texts: Iterable[str],
    cache_path: Optional[str] = None,
    force_recompute: bool = False,
) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    canonical_texts = _canonicalize_texts(texts)
    if not canonical_texts:
        empty_scores = np.array([], dtype=np.float32)
        empty_df = pd.DataFrame(columns=['text', 'text_hash', 'perplexity'])
        return empty_scores, canonical_texts, empty_df

    if cache_path and not force_recompute:
        cached = _load_cached_scores(cache_path)
        if cached is not None:
            cached_texts = cached['text'].astype(str).tolist()
            if len(cached_texts) == len(canonical_texts) and set(cached_texts) == set(canonical_texts):
                scores = cached['perplexity'].astype(np.float32).to_numpy()
                return scores, cached_texts, cached

    scores = score_texts(canonical_texts)
    if cache_path:
        df = _save_scores(cache_path, canonical_texts, scores)
    else:
        df = pd.DataFrame(
            {
                'text': canonical_texts,
                'text_hash': [_hash_text(t) for t in canonical_texts],
                'perplexity': scores.astype(np.float64),
            }
        )
    return scores, canonical_texts, df


def summarize_scores(scores: np.ndarray, extreme_percentile: float = 90.0) -> PerplexitySummary:
    valid = scores[~np.isnan(scores)]
    if valid.size == 0:
        return PerplexitySummary(
            mean=0.0,
            median=0.0,
            std=0.0,
            maximum=0.0,
            p90_threshold=0.0,
            extreme_proportion=0.0,
            extreme_count=0,
            n_valid=0,
            n_total=len(scores),
        )

    percentile_threshold = float(np.percentile(valid, extreme_percentile))
    extreme_mask = valid >= percentile_threshold
    extreme_count = int(extreme_mask.sum())
    extreme_prop = float(extreme_count / valid.size) if valid.size else 0.0

    return PerplexitySummary(
        mean=float(valid.mean()),
        median=float(np.median(valid)),
        std=float(valid.std(ddof=0)),
        maximum=float(valid.max()),
        p90_threshold=percentile_threshold,
        extreme_proportion=extreme_prop,
        extreme_count=extreme_count,
        n_valid=int(valid.size),
        n_total=len(scores),
    )


def compute_perplexity_window(
    texts: Iterable[str],
    extreme_percentile: float = 90.0,
    cache_path: Optional[str] = None,
    force_recompute: bool = False,
    return_scores: bool = False,
) -> PerplexitySummary | Tuple[PerplexitySummary, pd.DataFrame]:
    scores, ordered_texts, df = compute_scores_with_cache(
        texts,
        cache_path=cache_path,
        force_recompute=force_recompute,
    )
    summary = summarize_scores(scores, extreme_percentile=extreme_percentile)
    if return_scores:
        if not df.empty and 'text' not in df.columns:
            df['text'] = ordered_texts
        return summary, df
    return summary
