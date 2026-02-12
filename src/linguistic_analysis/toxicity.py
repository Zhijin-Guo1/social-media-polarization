"""Utilities for computing toxicity scores and window-level summaries."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, List, Sequence

import numpy as np

try:  # transformers is an optional dependency during tests
    from transformers import pipeline
    import torch
except ImportError:  # pragma: no cover - module import tested in runtime environment
    pipeline = None  # type: ignore
    torch = None  # type: ignore

try:  # tqdm is only required when showing progress
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is unavailable
    tqdm = None


TOXIC_MODEL_NAME = "unitary/toxic-bert"
MAX_SEQUENCE_LENGTH = 512
TOXIC_LABEL_KEYWORD = "TOXIC"


class ToxicityModelNotAvailable(RuntimeError):
    """Raised when the toxicity pipeline cannot be constructed."""


def _infer_device() -> int:
    if torch is None or not hasattr(torch, "cuda"):
        return -1
    return 0 if torch.cuda.is_available() else -1


@lru_cache(maxsize=1)
def get_toxicity_classifier():
    """Lazy loader for the HuggingFace toxicity pipeline."""
    if pipeline is None:
        raise ToxicityModelNotAvailable("transformers is not installed; toxicity scoring is unavailable.")

    device = _infer_device()
    return pipeline(
        task="text-classification",
        model=TOXIC_MODEL_NAME,
        device=device,
        truncation=True,
    )


def _prepare_texts(texts: Sequence[str]) -> List[str]:
    prepared: List[str] = []
    for text in texts:
        if isinstance(text, str):
            stripped = text.strip()
            if stripped:
                prepared.append(stripped)
    return prepared


def score_texts(
    texts: Sequence[str],
    batch_size: int = 32,
    show_progress: bool = False,
) -> np.ndarray:
    """Return per-text toxicity confidence scores.

    Empty or whitespace-only entries yield NaN. Non-toxic labels map to 0.0.
    When ``show_progress`` is true (and ``tqdm`` is available) the scoring loop
    displays a progress bar—useful when running the experiment on CPU.
    """

    scores = np.full(len(texts), np.nan, dtype=np.float32)
    if not texts:
        return scores

    classifier = get_toxicity_classifier()

    valid_indices: List[int] = []
    valid_texts: List[str] = []
    for idx, text in enumerate(texts):
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        if not stripped:
            continue
        valid_indices.append(idx)
        valid_texts.append(stripped)

    if not valid_texts:
        return scores

    safe_batch_size = max(1, int(batch_size)) if batch_size else len(valid_texts)
    iterator = range(0, len(valid_texts), safe_batch_size)
    use_progress = bool(show_progress and tqdm is not None and len(valid_texts) > 0)
    if use_progress:
        iterator = tqdm(iterator, desc="Scoring toxicity", leave=False)

    results: List[dict] = []
    for start in iterator:
        batch = valid_texts[start:start + safe_batch_size]
        if not batch:
            continue
        batch_results = classifier(batch, truncation=True, max_length=MAX_SEQUENCE_LENGTH)
        if isinstance(batch_results, list):
            results.extend(batch_results)
        else:  # pragma: no cover - defensive guard for unexpected pipeline output
            results.extend([batch_results])

    for idx, res in zip(valid_indices, results):
        try:
            label = str(res.get("label", "")).upper()
            score = float(res.get("score", 0.0))
        except (AttributeError, TypeError, ValueError):  # pragma: no cover - defensive guard
            scores[idx] = np.nan
            continue

        if TOXIC_LABEL_KEYWORD in label:
            scores[idx] = score
        else:
            scores[idx] = 0.0

    return scores


@dataclass
class ToxicitySummary:
    mean: float
    median: float
    std: float
    maximum: float
    extreme_proportion: float
    extreme_count: int
    n_valid: int
    n_total: int


def summarize_scores(scores: np.ndarray, extreme_threshold: float = 0.9) -> ToxicitySummary:
    valid = scores[~np.isnan(scores)]
    if valid.size == 0:
        return ToxicitySummary(
            mean=0.0,
            median=0.0,
            std=0.0,
            maximum=0.0,
            extreme_proportion=0.0,
            extreme_count=0,
            n_valid=0,
            n_total=len(scores),
        )

    extreme_mask = valid >= extreme_threshold
    extreme_count = int(extreme_mask.sum())
    extreme_prop = float(extreme_count / valid.size)

    return ToxicitySummary(
        mean=float(valid.mean()),
        median=float(np.median(valid)),
        std=float(valid.std(ddof=0)),
        maximum=float(valid.max()),
        extreme_proportion=extreme_prop,
        extreme_count=extreme_count,
        n_valid=int(valid.size),
        n_total=len(scores),
    )


def compute_toxicity_window(
    texts: Iterable[str],
    extreme_threshold: float = 0.9,
    batch_size: int = 32,
    show_progress: bool = False,
) -> ToxicitySummary:
    """Convenience wrapper: score texts and summarise the window."""
    texts = list(texts)
    scores = score_texts(texts, batch_size=batch_size, show_progress=show_progress)
    return summarize_scores(scores, extreme_threshold=extreme_threshold)
