#!/usr/bin/env python3
"""Scalar claim analysis using continuous edge weights from the fine-tuned LLaMA model."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import random
import time
from scipy.stats import pearsonr
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from openai import BadRequestError, NotFoundError, OpenAI, OpenAIError
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

load_dotenv()

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))
SRC_ROOT = os.path.join(PROJECT_ROOT, 'src')
for path in (PROJECT_ROOT, SRC_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from graph_construction.dataloader import BrexitTemporalDataLoader
try:
    from .scalar_claims import (
        scalar_lexicon,
        compute_scalar_metrics,
        compute_scalar_window,
        generate_scalar_lexicon,
    )
    from .toxicity import compute_toxicity_window
    from .perplexity import compute_perplexity_window
except ImportError:
    from scalar_claims import (  # type: ignore
        scalar_lexicon,
        compute_scalar_metrics,
        compute_scalar_window,
        generate_scalar_lexicon,
    )
    from toxicity import compute_toxicity_window  # type: ignore
    from perplexity import compute_perplexity_window  # type: ignore

try:
    from ..utils.graph_utils import compute_eigensign, find_largest_connected_component, compute_frustration_index
except ImportError:
    from src.utils.graph_utils import compute_eigensign, find_largest_connected_component, compute_frustration_index


LABEL_TO_SIGN: Dict[int, float] = {0: -1.0, 1: 0.0, 2: 1.0}
POLARIZATION_METRICS = {'frustration', 'frustration_flipped', 'eigensign'}
SINGLE_WORD_PATTERN = re.compile(r"^[a-z]+$")

DEFAULT_LEXICON_PROMPTS = [
    (
        "You are curating a Brexit scalar_eigensign lexicon for political-discourse analysis. "
        "Return only a JSON object mapping lowercase single words to floats in [0,1]. Target about 100 entries spanning intensifiers (somewhat -> 0.3 up to utterly -> 0.95), positive outcome adjectives (manageable ... revolutionary), negative outcome adjectives (risky ... catastrophic), Brexit-aligned actors (brexiteer, remainer, sovereigntist), and politically charged descriptors (corrupt, treacherous, patriotic). "
        "Distribute scores between mild (~0.3) and extreme (~0.95). No explanations, no markdown."
    ),
    (
        "You are curating a Brexit scalar_eigensign lexicon for political-discourse analysis. "
        "Return only a JSON object mapping lowercase single words to floats in [0,1]. Target about 100 entries spanning intensifiers (somewhat -> 0.3 up to utterly -> 0.95), positive outcome adjectives (manageable ... revolutionary), negative outcome adjectives (risky ... catastrophic), Brexit-aligned actors (brexiteer, remainer, sovereigntist), and politically charged descriptors (corrupt, treacherous, patriotic). "
        "Distribute scores between mild (~0.3) and extreme (~0.95). No explanations, no markdown."
    ),
    (
        "You are curating a Brexit scalar_eigensign lexicon for political-discourse analysis. "
        "Return only a JSON object mapping lowercase single words to floats in [0,1]. Target about 100 entries spanning intensifiers (somewhat -> 0.3 up to utterly -> 0.95), positive outcome adjectives (manageable ... revolutionary), negative outcome adjectives (risky ... catastrophic), Brexit-aligned actors (brexiteer, remainer, sovereigntist), and politically charged descriptors (corrupt, treacherous, patriotic). "
        "Distribute scores between mild (~0.3) and extreme (~0.95). No explanations, no markdown."
    ),
    (
        "You are curating a Brexit scalar_eigensign lexicon for political-discourse analysis. "
        "Return only a JSON object mapping lowercase single words to floats in [0,1]. Target about 100 entries spanning intensifiers (somewhat -> 0.3 up to utterly -> 0.95), positive outcome adjectives (manageable ... revolutionary), negative outcome adjectives (risky ... catastrophic), Brexit-aligned actors (brexiteer, remainer, sovereigntist), and politically charged descriptors (corrupt, treacherous, patriotic). "
        "Distribute scores between mild (~0.3) and extreme (~0.95). No explanations, no markdown."
    ),
]

DEFAULT_OPENAI_SYSTEM_PROMPT = (
    "You are assisting with linguistic analysis of Brexit debates. "
    "Return only a JSON object mapping scalar_eigensign terms to floating-point intensities between 0 and 1, "
    "with no additional commentary."
)

BASE_LEXICON_VALUES = {
    term.replace('-', ''): value
    for term, value in scalar_lexicon.items()
}

CATEGORY_TEMPLATES: Dict[str, List[str]] = {
    "intensifiers": [
        "somewhat","rather","fairly","pretty","quite","very","really","extremely","incredibly","absolutely"
    ],
    "positive_scalars": [
        "small","big","major","huge","enormous","good","great","excellent","outstanding","perfect"
    ],
    "negative_sentiment": [
        "bad","terrible","awful","horrendous","angry","furious","enraged","alarmed","terrified","worried"
    ],
    "brexit_specific": [
        "eurosceptic","proeuropean","antieu","sovereigntist","nationalist","globalist","remainer","brexiteer"
    ],
    "politically_charged": [
        "biased","unfair","corrupt","racist","xenophobic","bigoted"
    ],
    "discourse_descriptors": [
        "wrong","false","misleading","deceptive","dishonest","lying"
    ],
}


EXTRA_TERMS_PER_CATEGORY = 20
MAX_OPENAI_LEXICON_TOKENS = 8192


LEXICON_THEMES: List[Dict[str, object]] = [
    {
        "label": "Trade and jobs",
        "instructions": [
            "Highlight terms about trade, exports, employment, and investment.",
            "Introduce at least 6 economic descriptors that do not appear in other runs.",
        ],
    },
    {
        "label": "Sovereignty and identity",
        "instructions": [
            "Stress sovereignty, national identity, immigration, and borders.",
            "Add several descriptors tied to national pride or betrayal.",
        ],
    },
    {
        "label": "Institutions and governance",
        "instructions": [
            "Cover EU institutions, Westminster politics, procedural fairness, and bureaucracy.",
            "Include technocratic praise/critique terms (e.g., 'competent', 'inept').",
        ],
    },
    {
        "label": "Public sentiment",
        "instructions": [
            "Balance hopeful and fearful emotional language used by citizens and campaigners.",
            "Ensure at least 8 emotion-centric words spanning mild to extreme intensity.",
        ],
    },
]


CURATED_SINGLE_WORD_TERMS: List[Tuple[str, float]] = []
for terms in CATEGORY_TEMPLATES.values():
    for term in terms:
        base_key = term.replace('-', '')
        CURATED_SINGLE_WORD_TERMS.append((term, BASE_LEXICON_VALUES.get(base_key, 0.5)))

TARGET_LEXICON_SIZE = len(CURATED_SINGLE_WORD_TERMS)



@dataclass
class ScalarWindowResult:
    """Structured container for per-window scalar_eigensign statistics."""

    window_index: int
    window_label: str
    polarization: float
    scalar_intensity: float
    scalar_count: float
    scalar_max_intensity: float
    scalar_density: float
    mild_proportion: float
    moderate_proportion: float
    strong_proportion: float
    extreme_proportion: float
    extreme_post_count: int
    n_posts: int


@dataclass
class ToxicityWindowResult:
    window_index: int
    window_label: str
    polarization: float
    toxicity_mean: float
    toxicity_median: float
    toxicity_std: float
    toxicity_max: float
    extreme_proportion: float
    extreme_post_count: int
    n_valid_posts: int
    n_posts: int


@dataclass
class PerplexityWindowResult:
    window_index: int
    window_label: str
    polarization: float
    perplexity_mean: float
    perplexity_median: float
    perplexity_std: float
    perplexity_max: float
    extreme_threshold: float
    extreme_proportion: float
    extreme_post_count: int
    n_valid_posts: int
    n_posts: int
    raw_scores_path: Optional[str] = None


def normalize_openai_model_name(model_name: Optional[str]) -> Optional[str]:
    if not model_name:
        return model_name
    normalized = model_name
    if model_name.startswith("gpt-5.0"):
        normalized = model_name.replace("gpt-5.0", "gpt-5", 1)
    return normalized


def augment_prompt(base_prompt: str, seed: int) -> str:
    prompt_core = base_prompt.strip()
    theme = LEXICON_THEMES[seed % len(LEXICON_THEMES)]
    guidance = [
        f"Run seed {seed}: emphasise {theme['label'].lower()}.",
        *theme['instructions'],
        "Guarantee at least 5 lexicon entries that are uncommon in standard Brexit vocabularies (invent fresh single-word descriptors if needed).",
        "Keep the answer as one JSON object with no surrounding commentary.",
    ]
    return f"{prompt_core}\n\n" + "\n".join(f"- {line}" for line in guidance)


def _to_serializable_dict(obj) -> Dict[str, object]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, 'model_dump') and callable(getattr(obj, 'model_dump')):
        try:
            return obj.model_dump()
        except TypeError:
            return obj.model_dump(exclude_none=True)
    if hasattr(obj, 'dict') and callable(getattr(obj, 'dict')):
        return obj.dict()
    return {}


def extract_openai_response_payload(response) -> Tuple[str, Dict[str, object]]:
    try:
        raw_dump = response.model_dump()
    except Exception:  # pragma: no cover - defensive fallback
        raw_dump = {}

    text_segments: List[str] = []

    output_text = getattr(response, 'output_text', None)
    if output_text:
        text_segments.append(str(output_text))

    parsed_payload = getattr(response, 'output_parsed', None)
    if parsed_payload:
        try:
            text_segments.append(json.dumps(parsed_payload))
        except TypeError:
            pass

    output_blocks = getattr(response, 'output', None)
    if output_blocks:
        for block in output_blocks:
            block_dict = _to_serializable_dict(block)
            for content in block_dict.get('content', []) or []:
                content_dict = _to_serializable_dict(content)
                if not content_dict:
                    continue
                if 'text' in content_dict and content_dict['text']:
                    text_segments.append(str(content_dict['text']))
                elif 'output_text' in content_dict and content_dict['output_text']:
                    text_segments.append(str(content_dict['output_text']))
                elif 'parsed' in content_dict and content_dict['parsed'] is not None:
                    try:
                        text_segments.append(json.dumps(content_dict['parsed']))
                    except TypeError:
                        pass
                elif 'json' in content_dict and content_dict['json']:
                    try:
                        text_segments.append(json.dumps(content_dict['json']))
                    except TypeError:
                        pass
                elif 'output_json' in content_dict and content_dict['output_json']:
                    try:
                        text_segments.append(json.dumps(content_dict['output_json']))
                    except TypeError:
                        pass

    if not text_segments and raw_dump:
        for block in raw_dump.get('output', []) or []:
            for content in block.get('content', []) or []:
                if isinstance(content, dict):
                    if content.get('text'):
                        text_segments.append(str(content['text']))
                    elif content.get('parsed') is not None:
                        try:
                            text_segments.append(json.dumps(content['parsed']))
                        except TypeError:
                            continue
                    else:
                        for key, value in content.items():
                            if isinstance(value, str) and value.strip():
                                text_segments.append(value)
                            elif isinstance(value, (dict, list)):
                                try:
                                    text_segments.append(json.dumps(value))
                                except TypeError:
                                    continue

    combined = '\n'.join(segment.strip() for segment in text_segments if segment and segment.strip())
    return combined.strip(), raw_dump


def build_openai_text_config(args: argparse.Namespace) -> Dict[str, object]:
    schema = {
        "type": "object",
        "description": "Dictionary mapping scalar_eigensign terms to intensity scores in [0, 1]",
        "minProperties": 80,
        "maxProperties": 160,
        "propertyNames": {"pattern": r"^[a-z]+$"},
        "additionalProperties": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
    }

    text_config: Dict[str, object] = {
        "format": {
            "type": "json_schema",
            "name": "scalar_lexicon",
            "schema": schema,
        }
    }

    if getattr(args, 'lexicon_openai_verbosity', None):
        text_config["verbosity"] = args.lexicon_openai_verbosity

    return text_config


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Analyze language features vs polarization')
    parser.add_argument('--scalar_claims', action='store_true', help='Analyze scalar_eigensign claims')
    parser.add_argument('--toxicity', action='store_true', help='Analyze toxicity (requires models)')
    parser.add_argument('--sentiment', action='store_true', help='Analyze sentiment (requires models)')
    parser.add_argument('--perplexity', action='store_true', help='Analyze perplexity (requires models)')
    parser.add_argument('--all', action='store_true', help='Run all analyses')

    parser.add_argument('--csv_path', type=str,
                        default=os.path.join(PROJECT_ROOT, 'data', 'raw', 'filtered_data.csv'),
                        help='Path to the Reddit interaction CSV')
    parser.add_argument('--llama_config', type=str,
                        default=os.path.join(PROJECT_ROOT, 'configs', 'llama_config.json'),
                        help='Path to LoRA LLaMA configuration JSON')
    parser.add_argument('--adapter_path', type=str,
                        default=os.path.join(PROJECT_ROOT, 'models', 'pretrained_adapters', 'lora'),
                        help='Path to the fine-tuned LoRA adapter directory')
    parser.add_argument('--text_features_path', type=str,
                        default=os.path.join(PROJECT_ROOT, 'data', 'processed', 'precomputed_embeddings.pkl'),
                        help='Path to torch tensor of precomputed text features')
    parser.add_argument('--train_window', type=int, default=1, help='Training window size (months)')
    parser.add_argument('--val_window', type=int, default=0, help='Validation window size (months)')
    parser.add_argument('--test_window', type=int, default=0, help='Test window size (months)')
    parser.add_argument('--start_window', type=int, default=20, help='Starting window index')
    parser.add_argument('--embed_dim', type=int, default=32, help='Embedding dimension for graph features')
    parser.add_argument('--llama_device', type=str, default=None,
                        help='Device for LLaMA inference (e.g., "cuda" or "cpu")')
    parser.add_argument('--lexicon_runs', type=int, default=1,
                        help='Number of lexicon variants to evaluate (default: 1)')
    parser.add_argument('--lexicon_seed', type=int, default=42,
                        help='Base random seed for lexicon generation')
    parser.add_argument('--lexicon_seed_step', type=int, default=1,
                        help='Seed increment between lexicon runs')
    parser.add_argument('--skip_examples', action='store_true',
                        help='Skip saving mild/extreme scalar_eigensign example CSVs')
    parser.add_argument('--lexicon_prompts_file', type=str, default=None,
                        help='Path to file containing custom prompts (one per line or JSON array)')
    parser.add_argument('--lexicon_model', type=str, default='meta-llama/Llama-3.2-1B',
                        help='HF model name for lexicon generation (default: meta-llama/Llama-3.2-1B)')
    parser.add_argument('--lexicon_gpt_model', type=str, default=None,
                        help='OpenAI model (e.g., gpt-5.0) for lexicon generation; overrides --lexicon_model')
    parser.add_argument('--lexicon_temperature', type=float, default=0.7,
                        help='Sampling temperature when generating lexicons')
    parser.add_argument('--lexicon_max_new_tokens', type=int, default=1024,
                        help='Maximum new tokens for lexicon generation prompts')
    parser.add_argument('--lexicon_request_timeout', type=float, default=120.0,
                        help='Timeout (seconds) for OpenAI lexicon requests (default: 120)')
    parser.add_argument('--lexicon_use_schema', action='store_true',
                        help='Ask OpenAI for JSON schema-constrained output (defaults to off for speed)')
    parser.add_argument('--lexicon_system_prompt', type=str, default=DEFAULT_OPENAI_SYSTEM_PROMPT,
                        help='System prompt used when querying OpenAI Responses API for lexicon variants')
    parser.add_argument('--lexicon_openai_verbosity', type=str,
                        choices=['low', 'medium', 'high'], default='medium',
                        help='Verbosity constraint for OpenAI Responses text output (latest-model guidance)')
    parser.add_argument('--toxicity_extreme_threshold', type=float, default=0.9,
                        help='Toxicity score threshold defining extreme posts (default: 0.9)')
    parser.add_argument('--toxicity_batch_size', type=int, default=32,
                        help='Batch size for HuggingFace toxicity scoring (default: 32)')
    parser.add_argument('--toxicity_progress', dest='toxicity_progress', action='store_true',
                        help='Show tqdm progress while scoring toxicity (default: on)')
    parser.add_argument('--no-toxicity_progress', dest='toxicity_progress', action='store_false',
                        help='Disable the toxicity scoring progress bar')
    parser.set_defaults(toxicity_progress=True)
    parser.add_argument('--perplexity_extreme_percentile', type=float, default=90.0,
                        help='Percentile threshold for defining extreme perplexity within a window (default: 90)')
    parser.add_argument('--perplexity_raw_dir', type=str, default=None,
                        help='Directory to save and load per-post perplexity scores. Defaults to <output>/per_post_scores.')
    parser.add_argument('--perplexity_force_recompute', action='store_true',
                        help='Recompute perplexity scores even if cached files are present.')
    parser.add_argument('--polarization_metric', type=str, default='frustration', choices=sorted(POLARIZATION_METRICS),
                        help='Metric used to quantify polarization (default: frustration).')

    default_output = os.path.join(CURRENT_DIR, 'output')
    parser.add_argument('--output_dir', type=str, default=default_output, help='Directory for outputs')
    return parser.parse_args()


def prepare_csv_for_dataloader(csv_path: str) -> str:
    df = pd.read_csv(csv_path)
    modified = False

    if 'text' not in df.columns and {'body_parent', 'body_child'}.issubset(df.columns):
        df['text'] = 'parent_text: ' + df['body_parent'].astype(str) + ' child_text: ' + df['body_child'].astype(str)
        modified = True

    if 'timestamp' not in df.columns:
        if 'exact_time' in df.columns:
            df['timestamp'] = df['exact_time']
            modified = True
        elif 'datetime' in df.columns:
            df['timestamp'] = pd.to_datetime(df['datetime']).astype('int64') // 10**9
            modified = True

    if 'user_id' not in df.columns or 'item_id' not in df.columns:
        if {'author_parent', 'author_child'}.issubset(df.columns):
            authors = pd.unique(pd.concat([df['author_parent'].astype(str), df['author_child'].astype(str)], ignore_index=True))
            author_to_idx = {author: idx for idx, author in enumerate(authors)}
            df['user_id'] = df['author_parent'].astype(str).map(author_to_idx)
            df['item_id'] = df['author_child'].astype(str).map(author_to_idx)
            modified = True
        else:
            raise ValueError("CSV must contain 'user_id'/'item_id' or 'author_parent'/'author_child' columns")

    if modified:
        processed_dir = os.path.join(PROJECT_ROOT, 'data', 'processed')
        os.makedirs(processed_dir, exist_ok=True)
        prepared_path = os.path.join(processed_dir, 'prepared_filtered_data.csv')
        df.to_csv(prepared_path, index=False)
        return prepared_path

    return csv_path


def build_dataloader(args: argparse.Namespace) -> BrexitTemporalDataLoader:
    prepared_csv = prepare_csv_for_dataloader(args.csv_path)

    with open(args.llama_config, 'r') as fh:
        config = json.load(fh)
    lora_cfg = config.get('lora', {})

    loader = BrexitTemporalDataLoader(
        csv_path=prepared_csv,
        adapter_path=args.adapter_path,
        llama_prompt_template=lora_cfg.get('prompt_template'),
        llama_verbalizer_map=lora_cfg.get('label_to_word'),
        llama_device=args.llama_device,
        text_features_path=args.text_features_path,
        train_window=args.train_window,
        val_window=args.val_window,
        test_window=args.test_window,
        use_features=False,
        embed_dim=args.embed_dim,
        random_state=42,
        start_window=args.start_window,
    )

    loader.process()
    return loader


def _normalize_polarization_value(value: Optional[object]) -> Optional[float]:
    """Convert a potential polarization value to float if possible, else ``None``."""

    if value is None:
        return None

    if hasattr(value, 'item'):
        try:
            value = value.item()  # type: ignore[assignment]
        except Exception:
            pass

    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None

    if pd.isna(numeric):
        return None
    return numeric


def compute_polarization_eigensign(edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int) -> float:
    if (
        edge_index is None
        or edge_attr is None
        or num_nodes <= 1
        or edge_index.numel() == 0
        or edge_attr.numel() == 0
    ):
        return 0.0

    try:
        component_edge_index, component_edge_attr, _, component_size = find_largest_connected_component(
            edge_index, edge_attr, num_nodes
        )
        if component_edge_index.numel() == 0 or component_size <= 1:
            return 0.0
        value, _ = compute_eigensign(component_edge_index, component_edge_attr, component_size)
        return float(value)
    except Exception as exc:  # pragma: no cover - defensive guard
        warnings.warn(f"Polarization computation failed: {exc}")
        return 0.0


def compute_polarization_eigensign_normalized(edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int) -> float:
    """Volume-normalize the eigensign score so months with more activity are comparable."""
    if (
        edge_index is None
        or edge_attr is None
        or num_nodes <= 1
        or edge_index.numel() == 0
        or edge_attr.numel() == 0
    ):
        return 0.0

    total_abs_weight = torch.abs(edge_attr).sum().item()
    if total_abs_weight <= 0.0:
        return 0.0

    scaled_attr = edge_attr.clone().to(torch.float32) / total_abs_weight
    normalized_value = compute_polarization_eigensign(edge_index, scaled_attr, num_nodes)
    normalized_value = float(normalized_value)
    print(
        f"[EigenSign] normalized score: {normalized_value:.6f} (total_abs_weight={total_abs_weight:.2f})"
    )
    return normalized_value


def compute_polarization_frustration(edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int) -> float:
    if (
        edge_index is None
        or edge_attr is None
        or num_nodes <= 1
        or edge_index.numel() == 0
        or edge_attr.numel() == 0
    ):
        return 0.0

    try:
        _, _, _, _, _, meta = compute_frustration_index(edge_index.cpu(), edge_attr.cpu(), num_nodes)
        value = meta.get('frustration_index') if isinstance(meta, dict) else None
        if value is None:
            return 0.0
        if hasattr(value, 'item'):
            value = value.item()
        value = float(value)
        if not np.isfinite(value):
            return 0.0
        return float(np.clip(value, 0.0, 1.0))
    except Exception as exc:  # pragma: no cover - defensive guard
        warnings.warn(f"Frustration index computation failed: {exc}")
        return 0.0


def compute_polarization(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    num_nodes: int,
    metric: str,
) -> float:
    if metric == 'eigensign':
        return compute_polarization_eigensign_normalized(edge_index, edge_attr, num_nodes)
    if metric == 'frustration':
        return compute_polarization_frustration(edge_index, edge_attr, num_nodes)
    if metric == 'frustration_flipped':
        raw = compute_polarization_frustration(edge_index, edge_attr, num_nodes)
        return float(np.clip(1.0 - 2.0 * raw, 0.0, 1.0))
    raise ValueError(f"Unsupported polarization metric: {metric}")


def extract_window_polarization(
    window: Dict,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    num_nodes: int,

    metric: str,
) -> float:
    """Use precomputed polarization when compatible, otherwise recompute."""

    if metric in {'frustration', 'frustration_flipped'}:
        precomputed = _normalize_polarization_value(window.get('train_polarization'))
        if precomputed is not None:
            if metric == 'frustration_flipped':
                return float(np.clip(1.0 - precomputed, 0.0, 1.0))
            return float(precomputed)

    return compute_polarization(edge_index, edge_attr, num_nodes, metric)


def format_window_label(train_period: Sequence) -> str:
    if not train_period:
        return 'unknown'
    return '-'.join(str(period) for period in train_period)


def load_lexicon_prompts(args: argparse.Namespace, runs: int) -> List[str]:
    prompts: List[str]
    if args.lexicon_prompts_file:
        path = os.path.abspath(args.lexicon_prompts_file)
        if not os.path.exists(path):
            raise FileNotFoundError(f"lexicon_prompts_file not found: {path}")
        with open(path, 'r') as fh:
            raw = fh.read().strip()
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                prompts = [str(item) for item in loaded if str(item).strip()]
            else:
                prompts = [str(loaded)]
        except json.JSONDecodeError:
            prompts = [line.strip() for line in raw.splitlines() if line.strip()]
    else:
        prompts = DEFAULT_LEXICON_PROMPTS.copy()

    if not prompts:
        return []
    if runs <= len(prompts):
        return prompts[:runs]
    # Repeat prompts if fewer than runs requested
    extended = []
    while len(extended) < runs:
        extended.extend(prompts)
    return extended[:runs]


def setup_prompt_generator(args: argparse.Namespace):
    if args.lexicon_gpt_model:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set. Create a .env file or export the variable before running.")
        client = OpenAI(api_key=api_key)
        return client

    device_str = args.llama_device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model_dtype = torch.float16 if 'cuda' in device_str else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.lexicon_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.lexicon_model, torch_dtype=model_dtype)
    device_idx = 0 if 'cuda' in device_str else -1
    gen_pipe = pipeline('text-generation', model=model, tokenizer=tokenizer, device=device_idx)
    return gen_pipe


def parse_generated_lexicon(text: str) -> Dict[str, float]:
    import re

    def to_float(val):
        try:
            return float(val)
        except Exception:
            return None

    best: Dict[str, float] = {}
    for match in re.finditer(r"\{[\s\S]*?\}", text):
        snippet = match.group(0)
        try:
            data = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        cleaned = {}
        for term, score in data.items():
            val = to_float(score)
            if val is None:
                continue
            cleaned[str(term).strip()] = max(0.0, min(1.0, val))
        if len(cleaned) > len(best):
            best = cleaned

    if best:
        return best

    fallback: Dict[str, float] = {}
    for raw_line in text.splitlines():
        if ':' not in raw_line:
            continue
        term, value = raw_line.split(':', 1)
        value = value.strip().rstrip(',')
        val = to_float(value)
        if val is None:
            continue
        term = term.strip().strip('-*"')
        term = term.lower()
        if term:
            fallback[term] = max(0.0, min(1.0, val))

    return fallback


def build_categorized_lexicon(
    generated: Dict[str, float],
    seed: int,
    jitter_scale: float = 0.06,
    extra_terms_per_category: int = EXTRA_TERMS_PER_CATEGORY,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    normalized: Dict[str, float] = {}
    for term, value in generated.items():
        term_lower = term.lower().strip()
        if not SINGLE_WORD_PATTERN.match(term_lower):
            continue
        try:
            normalized[term_lower] = float(value)
        except (TypeError, ValueError):  # pragma: no cover - defensive casting
            continue

    base_terms: Set[str] = {
        term
        for category_words in CATEGORY_TEMPLATES.values()
        for term in category_words
    }
    extra_pool = [
        (term, normalized[term])
        for term in normalized
        if term not in base_terms
    ]
    rng.shuffle(extra_pool)

    categorized: Dict[str, Dict[str, float]] = {}
    consumed_terms: Set[str] = set()
    category_items = list(CATEGORY_TEMPLATES.items())
    for idx, (category, words) in enumerate(category_items):
        cat_dict: Dict[str, float] = {}
        for term in words:
            base_val = BASE_LEXICON_VALUES.get(term, 0.5)
            candidate_val = normalized.get(term, base_val)
            blended = 0.7 * candidate_val + 0.3 * base_val
            jitter = rng.uniform(-jitter_scale, jitter_scale)
            cat_dict[term] = float(np.clip(blended + jitter, 0.0, 1.0))
            consumed_terms.add(term)

        extras_allowed = 0
        if extra_pool:
            remaining_categories = len(category_items) - idx
            extras_allowed = min(extra_terms_per_category, len(extra_pool))
            # ensure leftover extras can still be distributed later
            min_quota = int(np.ceil(len(extra_pool) / max(1, remaining_categories)))
            extras_allowed = max(min_quota, extras_allowed)

        for _ in range(extras_allowed):
            if not extra_pool:
                break
            term, value = extra_pool.pop()
            jitter = rng.uniform(-jitter_scale, jitter_scale)
            cat_dict[term] = float(np.clip(value + jitter, 0.0, 1.0))
            consumed_terms.add(term)
        categorized[category] = cat_dict

    additional_terms = {
        term: val
        for term, val in normalized.items()
        if term not in base_terms and term not in consumed_terms
    }

    if additional_terms:
        extras: Dict[str, float] = {}
        for term, value in additional_terms.items():
            jitter = rng.uniform(-jitter_scale, jitter_scale)
            extras[term] = float(np.clip(value + jitter, 0.0, 1.0))
        categorized["additional"] = extras

    return categorized


def generate_lexicon_from_prompt(
    prompt: str,
    generator,
    seed: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, float], str, Dict[str, Dict[str, float]], Optional[Dict[str, object]]]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if isinstance(generator, OpenAI):
        model_name = normalize_openai_model_name(args.lexicon_gpt_model)
        if model_name != args.lexicon_gpt_model:
            print(
                f"Note: remapping OpenAI model '{args.lexicon_gpt_model}' to '{model_name}' for compatibility."
            )

        request_kwargs: Dict[str, object] = {
            "model": model_name,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": args.lexicon_system_prompt.strip()}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt.strip()}],
                },
            ],
        }

        if getattr(args, 'lexicon_use_schema', False):
            text_config = build_openai_text_config(args)
            if text_config:
                cfg = dict(text_config)
                verbosity_setting = cfg.pop('verbosity', None)
                if cfg:
                    request_kwargs['text'] = cfg
                if verbosity_setting:
                    request_kwargs['verbosity'] = verbosity_setting

        configured_max = min(args.lexicon_max_new_tokens or 0, MAX_OPENAI_LEXICON_TOKENS)
        if configured_max <= 0:
            configured_max = min(1024, MAX_OPENAI_LEXICON_TOKENS)
        request_kwargs["max_output_tokens"] = configured_max
        request_kwargs["reasoning"] = {"effort": "low"}

        include_temperature = args.lexicon_temperature is not None
        max_attempts = 6
        backoff_seconds = 1.0
        request_timeout = getattr(args, 'lexicon_request_timeout', None)
        response = None
        raw_dump: Optional[Dict[str, object]] = None

        for attempt in range(1, max_attempts + 1):
            current_kwargs = dict(request_kwargs)
            if include_temperature and args.lexicon_temperature is not None:
                current_kwargs["temperature"] = args.lexicon_temperature

            try:
                if request_timeout is not None:
                    response = generator.responses.create(timeout=request_timeout, **current_kwargs)
                else:
                    response = generator.responses.create(**current_kwargs)
            except BadRequestError as exc:
                message = str(exc)
                lowered = message.lower()
                if "temperature" in lowered and include_temperature:
                    include_temperature = False
                    continue
                raise RuntimeError(f"OpenAI rejected lexicon request: {message}") from exc
            except NotFoundError as exc:
                raise RuntimeError(
                    f"OpenAI model '{model_name}' was not found. "
                    "Update --lexicon_gpt_model to a model available to your account."
                ) from exc
            except OpenAIError as exc:
                if attempt == max_attempts:
                    raise RuntimeError(f"OpenAI API error while generating lexicon: {exc}") from exc
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 8)
                continue

            generated_text, raw_dump = extract_openai_response_payload(response)
            status = raw_dump.get('status') if isinstance(raw_dump, dict) else None
            reason = (raw_dump.get('incomplete_details') or {}).get('reason') if isinstance(raw_dump, dict) else None

            if (
                (not generated_text)
                and status == 'incomplete'
                and reason == 'max_output_tokens'
                and current_kwargs.get('max_output_tokens', 0) < MAX_OPENAI_LEXICON_TOKENS
            ):
                current_limit = current_kwargs.get('max_output_tokens', configured_max)
                next_limit = min(MAX_OPENAI_LEXICON_TOKENS, max(current_limit * 2, current_limit + 512))
                request_kwargs["max_output_tokens"] = next_limit
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 8)
                continue

            if generated_text:
                break

            if attempt == max_attempts:
                raise RuntimeError("OpenAI did not return a usable lexicon completion after multiple attempts.")

            time.sleep(backoff_seconds)
            backoff_seconds = min(backoff_seconds * 2, 8)
        else:  # pragma: no cover - loop safety
            raise RuntimeError("Failed to obtain lexicon from OpenAI after multiple attempts.")

    else:
        response = None
        raw_dump = None
        output = generator(
            prompt,
            max_new_tokens=args.lexicon_max_new_tokens,
            do_sample=True,
            temperature=args.lexicon_temperature,
            top_p=0.9,
            return_full_text=False,
        )
        generated_text = output[0]['generated_text'] if output else ''

    if not generated_text:
        raise RuntimeError("Lexicon generation produced no output; check OpenAI response logs.")

    lexicon = parse_generated_lexicon(generated_text)
    cleaned = {k: v for k, v in lexicon.items() if 0.0 <= v <= 1.0}
    categorized = build_categorized_lexicon(cleaned, seed)
    flat_lexicon = {
        term: value
        for category_terms in categorized.values()
        for term, value in category_terms.items()
    }
    return flat_lexicon, generated_text, categorized, raw_dump


def analyze_scalar_claims(
    windows: Sequence[Dict],
    output_dir: str,
    lexicon: Dict[str, float],
    run_label: Optional[str] = None,
    save_examples: bool = True,
    prompt_text: Optional[str] = None,
    polarization_metric: str = 'frustration',
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("SCALAR CLAIMS ANALYSIS")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    window_results: List[ScalarWindowResult] = []
    unique_texts: Set[str] = set()

    for idx, window in enumerate(tqdm(windows, desc="Processing windows")):
        texts = list(dict.fromkeys(window.get('train_text', [])))
        unique_texts.update(texts)

        scalar_stats = compute_scalar_window(texts, lexicon=lexicon)

        edge_index = window.get('train_edges')
        edge_attr = window.get('train_labels')
        graph = window.get('graph')
        num_nodes = int(getattr(graph, 'num_nodes', 0)) if graph is not None else 0
        polarization = extract_window_polarization(
            window,
            edge_index,
            edge_attr,
            num_nodes,
            polarization_metric,
        )

        category_dist = scalar_stats.get('category_distribution', {}) or {}

        result = ScalarWindowResult(
            window_index=idx,
            window_label=format_window_label(window.get('train_period', [])),
            polarization=polarization,
            scalar_intensity=float(scalar_stats.get('avg_intensity', 0.0)),
            scalar_count=float(scalar_stats.get('avg_scalar_count', 0.0)),
            scalar_max_intensity=float(scalar_stats.get('avg_max_intensity', 0.0)),
            scalar_density=float(scalar_stats.get('avg_scalar_density', 0.0)),
            mild_proportion=float(category_dist.get('mild', 0.0)),
            moderate_proportion=float(category_dist.get('moderate', 0.0)),
            strong_proportion=float(category_dist.get('strong', 0.0)),
            extreme_proportion=float(category_dist.get('extreme', 0.0)),
            extreme_post_count=int(scalar_stats.get('count_extreme_posts', 0) or 0),
            n_posts=len(texts)
        )
        window_results.append(result)

    if not window_results:
        raise RuntimeError("No windows produced by dataloader; ensure LLaMA preprocessing succeeded.")

    df_analysis = pd.DataFrame(asdict(item) for item in window_results)
    df_analysis['polarization_metric'] = polarization_metric
    if run_label:
        df_analysis['run_label'] = run_label
    if prompt_text is not None:
        df_analysis['prompt'] = prompt_text

    scalar_features = [
        'scalar_intensity',
        'scalar_count',
        'scalar_max_intensity',
        'scalar_density',
        'mild_proportion',
        'moderate_proportion',
        'strong_proportion',
        'extreme_proportion'
    ]

    print("\n" + "-" * 50)
    print("CORRELATIONS WITH POLARIZATION:")
    print("-" * 50)

    correlation_rows: List[Dict[str, float]] = []
    for feature in scalar_features:
        subset = df_analysis[[feature, 'polarization']].dropna()
        if len(subset) <= 3:
            continue
        corr, p_val = pearsonr(subset[feature], subset['polarization'])
        correlation_rows.append({
            'feature': feature,
            'pearson_r': corr,
            'p_value': p_val,
        })
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
        print(f"{feature:30s}: r = {corr:+.3f} (p = {p_val:.4f}) {sig}")

    corr_df = pd.DataFrame(correlation_rows)
    corr_df['polarization_metric'] = polarization_metric
    if run_label:
        corr_df['run_label'] = run_label
    if prompt_text is not None:
        corr_df['prompt'] = prompt_text
    corr_df.to_csv(os.path.join(output_dir, 'correlation_summary.csv'), index=False)

    X_simple = sm.add_constant(df_analysis['extreme_proportion'])
    model_simple = sm.OLS(df_analysis['polarization'], X_simple).fit()
    print("\nPolarization ~ Extreme Scalar Proportion")
    print(f"  R-squared: {model_simple.rsquared:.3f}")
    print(f"  Coefficient: {model_simple.params['extreme_proportion']:.4f}")
    print(f"  P-value: {model_simple.pvalues['extreme_proportion']:.4f}")

    create_scalar_visualizations(df_analysis, model_simple, output_dir, run_label=run_label)
    df_analysis.to_csv(os.path.join(output_dir, 'scalar_polarization_analysis.csv'), index=False)
    if save_examples:
        extract_scalar_examples(unique_texts, output_dir, lexicon=lexicon)

    return df_analysis, corr_df


def analyze_toxicity(
    windows: Sequence[Dict],
    output_dir: str,
    extreme_threshold: float = 0.9,
    polarization_metric: str = 'frustration',
    toxicity_batch_size: int = 32,
    toxicity_progress: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("TOXICITY ANALYSIS")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    window_results: List[ToxicityWindowResult] = []

    for idx, window in enumerate(tqdm(windows, desc="Processing windows")):
        texts = list(set(window.get('train_text', [])))
        summary = compute_toxicity_window(
            texts,
            extreme_threshold=extreme_threshold,
            batch_size=toxicity_batch_size,
            show_progress=toxicity_progress,
        )

        edge_index = window.get('train_edges')
        edge_attr = window.get('train_labels')
        graph = window.get('graph')
        num_nodes = int(getattr(graph, 'num_nodes', 0)) if graph is not None else 0
        polarization = extract_window_polarization(
            window,
            edge_index,
            edge_attr,
            num_nodes,
            polarization_metric,
        )

        result = ToxicityWindowResult(
            window_index=idx,
            window_label=format_window_label(window.get('train_period', [])),
            polarization=polarization,
            toxicity_mean=summary.mean,
            toxicity_median=summary.median,
            toxicity_std=summary.std,
            toxicity_max=summary.maximum,
            extreme_proportion=summary.extreme_proportion,
            extreme_post_count=summary.extreme_count,
            n_valid_posts=summary.n_valid,
            n_posts=len(texts)
        )
        window_results.append(result)

    if not window_results:
        raise RuntimeError("No windows produced by dataloader; ensure preprocessing succeeded.")

    df_analysis = pd.DataFrame(asdict(item) for item in window_results)
    df_analysis['polarization_metric'] = polarization_metric

    features = [
        'toxicity_mean',
        'toxicity_median',
        'toxicity_std',
        'toxicity_max',
        'extreme_proportion'
    ]

    print("\n" + "-" * 50)
    print("CORRELATIONS WITH POLARIZATION (TOXICITY):")
    print("-" * 50)

    correlation_rows: List[Dict[str, float]] = []
    for feature in features:
        subset = df_analysis[[feature, 'polarization']].dropna()
        if len(subset) <= 3:
            continue
        corr, p_val = pearsonr(subset[feature], subset['polarization'])
        correlation_rows.append({
            'feature': feature,
            'pearson_r': corr,
            'p_value': p_val,
        })
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
        print(f"{feature:30s}: r = {corr:+.3f} (p = {p_val:.4f}) {sig}")

    corr_df = pd.DataFrame(correlation_rows)
    corr_df['polarization_metric'] = polarization_metric
    corr_df.to_csv(os.path.join(output_dir, 'toxicity_correlation_summary.csv'), index=False)

    X_mean = sm.add_constant(df_analysis['toxicity_mean'])
    model_mean = sm.OLS(df_analysis['polarization'], X_mean).fit()
    print("\nPolarization ~ Toxicity Mean")
    print(f"  R-squared: {model_mean.rsquared:.3f}")
    print(f"  Coefficient: {model_mean.params['toxicity_mean']:.4f}")
    print(f"  P-value: {model_mean.pvalues['toxicity_mean']:.4f}")

    X_extreme = sm.add_constant(df_analysis['extreme_proportion'])
    model_extreme = sm.OLS(df_analysis['polarization'], X_extreme).fit()
    print("\nPolarization ~ Toxicity Extreme Proportion")
    print(f"  R-squared: {model_extreme.rsquared:.3f}")
    print(f"  Coefficient: {model_extreme.params['extreme_proportion']:.4f}")
    print(f"  P-value: {model_extreme.pvalues['extreme_proportion']:.4f}")

    create_toxicity_visualizations(df_analysis, model_mean, model_extreme, output_dir)
    df_analysis.to_csv(os.path.join(output_dir, 'toxicity_analysis.csv'), index=False)

    return df_analysis, corr_df


def analyze_perplexity(
    windows: Sequence[Dict],
    output_dir: str,
    extreme_percentile: float = 90.0,
    raw_scores_dir: Optional[str] = None,
    force_recompute: bool = False,
    polarization_metric: str = 'frustration',
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("PERPLEXITY ANALYSIS")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    raw_dir = raw_scores_dir or os.path.join(output_dir, 'per_post_scores')
    os.makedirs(raw_dir, exist_ok=True)

    window_results: List[PerplexityWindowResult] = []
    raw_frames: List[pd.DataFrame] = []

    for idx, window in enumerate(tqdm(windows, desc="Processing windows")):
        texts = window.get('train_text', [])
        cache_path = os.path.join(raw_dir, f'window_{idx:03d}.csv')
        summary, scores_df = compute_perplexity_window(
            texts,
            extreme_percentile=extreme_percentile,
            cache_path=cache_path,
            force_recompute=force_recompute,
            return_scores=True,
        )

        if not isinstance(scores_df, pd.DataFrame):  # defensive fallback
            scores_df = pd.DataFrame(columns=['text', 'text_hash', 'perplexity'])

        scores_df = scores_df.copy()
        scores_df['window_index'] = idx
        scores_df['window_label'] = format_window_label(window.get('train_period', []))
        scores_df['raw_scores_path'] = os.path.relpath(cache_path, output_dir) if cache_path else ''
        scores_df['polarization_metric'] = polarization_metric
        raw_frames.append(scores_df)

        edge_index = window.get('train_edges')
        edge_attr = window.get('train_labels')
        graph = window.get('graph')
        num_nodes = int(getattr(graph, 'num_nodes', 0)) if graph is not None else 0
        polarization = extract_window_polarization(
            window,
            edge_index,
            edge_attr,
            num_nodes,
            polarization_metric,
        )

        result = PerplexityWindowResult(
            window_index=idx,
            window_label=format_window_label(window.get('train_period', [])),
            polarization=polarization,
            perplexity_mean=summary.mean,
            perplexity_median=summary.median,
            perplexity_std=summary.std,
            perplexity_max=summary.maximum,
            extreme_threshold=summary.p90_threshold,
            extreme_proportion=summary.extreme_proportion,
            extreme_post_count=summary.extreme_count,
            n_valid_posts=summary.n_valid,
            n_posts=summary.n_total,
            raw_scores_path=os.path.relpath(cache_path, output_dir) if cache_path else None,
        )
        window_results.append(result)

    if not window_results:
        raise RuntimeError("No windows produced by dataloader; ensure preprocessing succeeded.")

    df_analysis = pd.DataFrame(asdict(item) for item in window_results)
    df_analysis['polarization_metric'] = polarization_metric

    if raw_frames:
        combined_raw = pd.concat(raw_frames, ignore_index=True)
        combined_raw.to_csv(os.path.join(output_dir, 'perplexity_raw_scores.csv'), index=False)

    features = [
        'perplexity_mean',
        'perplexity_median',
        'perplexity_std',
        'perplexity_max',
        'extreme_proportion'
    ]

    print("\n" + "-" * 50)
    print("CORRELATIONS WITH POLARIZATION (PERPLEXITY):")
    print("-" * 50)

    correlation_rows: List[Dict[str, float]] = []
    for feature in features:
        subset = df_analysis[[feature, 'polarization']].dropna()
        if len(subset) <= 3:
            continue
        corr, p_val = pearsonr(subset[feature], subset['polarization'])
        correlation_rows.append({
            'feature': feature,
            'pearson_r': corr,
            'p_value': p_val,
        })
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
        print(f"{feature:30s}: r = {corr:+.3f} (p = {p_val:.4f}) {sig}")

    corr_df = pd.DataFrame(correlation_rows)
    corr_df['polarization_metric'] = polarization_metric
    corr_df.to_csv(os.path.join(output_dir, 'perplexity_correlation_summary.csv'), index=False)

    X_mean = sm.add_constant(df_analysis['perplexity_mean'])
    model_mean = sm.OLS(df_analysis['polarization'], X_mean).fit()
    print("\nPolarization ~ Perplexity Mean")
    print(f"  R-squared: {model_mean.rsquared:.3f}")
    print(f"  Coefficient: {model_mean.params['perplexity_mean']:.4f}")
    print(f"  P-value: {model_mean.pvalues['perplexity_mean']:.4f}")

    X_extreme = sm.add_constant(df_analysis['extreme_proportion'])
    model_extreme = sm.OLS(df_analysis['polarization'], X_extreme).fit()
    print("\nPolarization ~ Perplexity Extreme Proportion")
    print(f"  R-squared: {model_extreme.rsquared:.3f}")
    print(f"  Coefficient: {model_extreme.params['extreme_proportion']:.4f}")
    print(f"  P-value: {model_extreme.pvalues['extreme_proportion']:.4f}")

    create_perplexity_visualizations(df_analysis, model_mean, model_extreme, output_dir)
    df_analysis.to_csv(os.path.join(output_dir, 'perplexity_analysis.csv'), index=False)

    return df_analysis, corr_df


def create_perplexity_visualizations(
    df_analysis: pd.DataFrame,
    model_mean,
    model_extreme,
    output_dir: str
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update({
        'font.size': 13,
        'axes.titlesize': 15,
        'axes.labelsize': 14,
        'legend.fontsize': 12,
    })

    def scatter_plot(x, y, model, title, xlabel, filename):
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(
            x,
            y,
            alpha=0.7,
            c=df_analysis['window_index'],
            cmap='viridis',
            s=np.clip(df_analysis['n_valid_posts'], a_min=1, a_max=None) * 2
        )
        x_range = np.linspace(x.min(), x.max(), 100)
        y_pred = model.params[0] + model.params[1] * x_range
        plt.plot(x_range, y_pred, 'r--', linewidth=2, label='Regression line')
        cbar = plt.colorbar(scatter)
        cbar.set_label('Window index')
        corr, p_val = pearsonr(x, y)
        plt.title(f"{title}\n(r = {corr:.3f}, p = {p_val:.3f})")
        plt.xlabel(xlabel)
        plt.ylabel("Polarization score")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()

    scatter_plot(
        df_analysis['perplexity_mean'],
        df_analysis['polarization'],
        model_mean,
        "Perplexity Mean vs. Polarization",
        "Mean perplexity",
        'perplexity_mean_vs_polarization.png'
    )

    scatter_plot(
        df_analysis['extreme_proportion'],
        df_analysis['polarization'],
        model_extreme,
        "Proportion of Extreme Perplexity vs. Polarization",
        "Proportion of extreme perplexity",
        'extreme_perplexity_vs_polarization.png'
    )

    df_sorted = df_analysis.sort_values('window_index')
    x_idx = range(len(df_sorted))
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(x_idx, df_sorted['polarization'], color='tab:blue', marker='o', linewidth=2)
    ax1.set_xlabel('Window index')
    ax1.set_ylabel('Polarization', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)
    ticks = x_idx[::max(1, len(df_sorted) // 10)]
    labels = df_sorted['window_label'].iloc[ticks]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, rotation=45, ha='right')

    ax2 = ax1.twinx()
    ax2.plot(x_idx, df_sorted['extreme_proportion'], color='tab:red', marker='s', linewidth=2, linestyle='--')
    ax2.set_ylabel('Extreme perplexity proportion', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    plt.title('Temporal evolution of polarization and extreme perplexity proportion')
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_extreme_perplexity_polarization.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(df_analysis['perplexity_mean'], bins=15, color='slateblue', alpha=0.8)
    plt.xlabel('Mean perplexity per window')
    plt.ylabel('Frequency')
    plt.title('Distribution of window-level perplexity means')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'perplexity_mean_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def create_toxicity_visualizations(
    df_analysis: pd.DataFrame,
    model_mean,
    model_extreme,
    output_dir: str
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update({
        'font.size': 13,
        'axes.titlesize': 15,
        'axes.labelsize': 14,
        'legend.fontsize': 12,
    })

    def scatter_plot(x, y, model, title, xlabel, filename):
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(
            x,
            y,
            alpha=0.7,
            c=df_analysis['window_index'],
            cmap='plasma',
            s=np.clip(df_analysis['n_valid_posts'], a_min=1, a_max=None) * 2
        )
        x_range = np.linspace(x.min(), x.max(), 100)
        y_pred = model.params[0] + model.params[1] * x_range
        plt.plot(x_range, y_pred, 'r--', linewidth=2, label='Regression line')
        cbar = plt.colorbar(scatter)
        cbar.set_label('Window index')
        corr, p_val = pearsonr(x, y)
        plt.title(f"{title}\n(r = {corr:.3f}, p = {p_val:.3f})")
        plt.xlabel(xlabel)
        plt.ylabel("Polarization score")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()

    scatter_plot(
        df_analysis['toxicity_mean'],
        df_analysis['polarization'],
        model_mean,
        "Toxicity Mean vs. Polarization",
        "Mean toxicity score",
        'toxicity_mean_vs_polarization.png'
    )

    scatter_plot(
        df_analysis['extreme_proportion'],
        df_analysis['polarization'],
        model_extreme,
        "Proportion of Extreme Toxicity vs. Polarization",
        "Proportion of extreme toxicity",
        'extreme_toxicity_vs_polarization.png'
    )

    df_sorted = df_analysis.sort_values('window_index')
    x_idx = range(len(df_sorted))
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(x_idx, df_sorted['polarization'], color='tab:blue', marker='o', linewidth=2)
    ax1.set_xlabel('Window index')
    ax1.set_ylabel('Polarization', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)
    ticks = x_idx[::max(1, len(df_sorted) // 10)]
    labels = df_sorted['window_label'].iloc[ticks]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, rotation=45, ha='right')

    ax2 = ax1.twinx()
    ax2.plot(x_idx, df_sorted['extreme_proportion'], color='tab:red', marker='s', linewidth=2, linestyle='--')
    ax2.set_ylabel('Extreme toxicity proportion', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    plt.title('Temporal evolution of polarization and extreme toxicity proportion')
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_extreme_toxicity_polarization.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(df_analysis['toxicity_mean'], bins=15, color='mediumseagreen', alpha=0.8)
    plt.xlabel('Mean toxicity per window')
    plt.ylabel('Frequency')
    plt.title('Distribution of window-level toxicity means')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'toxicity_mean_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def create_scalar_visualizations(df_analysis: pd.DataFrame, model, output_dir: str, run_label: Optional[str] = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update({
        'font.size': 13,
        'axes.titlesize': 15,
        'axes.labelsize': 14,
        'legend.fontsize': 12,
    })

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        df_analysis['extreme_proportion'],
        df_analysis['polarization'],
        alpha=0.7,
        c=df_analysis['window_index'],
        cmap='viridis',
        s=np.clip(df_analysis['n_posts'], a_min=1, a_max=None) * 2
    )
    x_range = np.linspace(df_analysis['extreme_proportion'].min(), df_analysis['extreme_proportion'].max(), 100)
    y_pred = model.params[0] + model.params[1] * x_range
    plt.plot(x_range, y_pred, 'r--', linewidth=2, label='Regression line')
    cbar = plt.colorbar(scatter)
    cbar.set_label('Window index')
    corr, p_val = pearsonr(df_analysis['extreme_proportion'], df_analysis['polarization'])
    run_suffix = f" [{run_label}]" if run_label else ''
    plt.title(f"Proportion of Extreme Scalar Terms vs. Polarization{run_suffix}\n(r = {corr:.3f}, p = {p_val:.3f})")
    plt.xlabel("Proportion of extreme scalar_eigensign terms")
    plt.ylabel("Polarization score")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'extreme_scalar_vs_polarization.png'), dpi=300, bbox_inches='tight')
    plt.close()

    df_sorted = df_analysis.sort_values('window_index')
    x_range = range(len(df_sorted))
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(x_range, df_sorted['polarization'], color='tab:blue', marker='o', linewidth=2)
    ax1.set_xlabel('Window index')
    ax1.set_ylabel('Polarization', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)
    ticks = x_range[::max(1, len(df_sorted) // 10)]
    labels = df_sorted['window_label'].iloc[ticks]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, rotation=45, ha='right')

    ax2 = ax1.twinx()
    ax2.plot(x_range, df_sorted['extreme_proportion'], color='tab:red', marker='s', linewidth=2, linestyle='--')
    ax2.set_ylabel('Extreme scalar_eigensign proportion', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    plt.title(f'Temporal evolution of polarization and extreme scalar_eigensign usage{run_suffix}')
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_scalar_polarization.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    categories = ['mild_proportion', 'moderate_proportion', 'strong_proportion', 'extreme_proportion']
    means = [df_analysis[cat].mean() for cat in categories]
    bars = plt.bar(['Mild', 'Moderate', 'Strong', 'Extreme'], means,
                   color=['lightgreen', 'gold', 'orange', 'red'], alpha=0.8)
    for bar, val in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{val:.3f}', ha='center')
    plt.xlabel('Scalar intensity category')
    plt.ylabel('Average proportion')
    plt.title('Distribution of scalar_eigensign intensity categories across windows')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scalar_category_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def extract_scalar_examples(texts: Iterable[str], output_dir: str, lexicon=None, num_examples: int = 100) -> None:
    text_list = list(texts)
    print(f"\nExtracting scalar_eigensign examples from {len(text_list)} unique texts...")

    mild_examples: List[Dict[str, object]] = []
    extreme_examples: List[Dict[str, object]] = []

    for text in tqdm(text_list[:1000], desc="Collecting examples"):
        if len(mild_examples) >= num_examples and len(extreme_examples) >= num_examples:
            break

        metrics = compute_scalar_metrics(text, lexicon=lexicon)
        if metrics['scalar_count'] == 0:
            continue

        scalar_terms = ', '.join(f"{term['term']} ({term['intensity']:.2f})" for term in metrics['scalar_terms'])

        if metrics['category_counts']['extreme'] > 0 and len(extreme_examples) < num_examples:
            extreme_examples.append({
                'text': text[:500],
                'scalar_terms': scalar_terms,
                'avg_intensity': metrics['average_intensity'],
                'max_intensity': metrics['max_intensity'],
                'extreme_count': metrics['category_counts']['extreme']
            })
        elif metrics['category_counts']['mild'] > 0 and metrics['category_counts']['extreme'] == 0 and len(mild_examples) < num_examples:
            mild_examples.append({
                'text': text[:500],
                'scalar_terms': scalar_terms,
                'avg_intensity': metrics['average_intensity'],
                'max_intensity': metrics['max_intensity'],
                'mild_count': metrics['category_counts']['mild']
            })

    if extreme_examples:
        df_extreme = pd.DataFrame(extreme_examples).sort_values('max_intensity', ascending=False)
        df_extreme.to_csv(os.path.join(output_dir, 'extreme_scalar_posts.csv'), index=False, encoding='utf-8-sig')
        print(f"✓ Saved {len(df_extreme)} extreme scalar_eigensign examples")

    if mild_examples:
        df_mild = pd.DataFrame(mild_examples).sort_values('avg_intensity', ascending=True)
        df_mild.to_csv(os.path.join(output_dir, 'mild_scalar_posts.csv'), index=False, encoding='utf-8-sig')
        print(f"✓ Saved {len(df_mild)} mild scalar_eigensign examples")

    scalar_usage: Dict[str, int] = {}
    for text in text_list[:1000]:
        metrics = compute_scalar_metrics(text)
        for term in metrics['scalar_terms']:
            scalar_usage[term['term']] = scalar_usage.get(term['term'], 0) + 1

    print("\n" + "=" * 60)
    print("SCALAR LEXICON USAGE SUMMARY")
    print("=" * 60)
    for term, count in sorted(scalar_usage.items(), key=lambda x: x[1], reverse=True)[:20]:
        intensity = scalar_lexicon.get(term.split()[0], 0.0)
        print(f"  {term:20s}: {count:4d} occurrences (intensity: {intensity:.2f})")


def main():
    args = parse_arguments()

    run_scalar = args.scalar_claims or args.all
    run_toxicity = args.toxicity or args.all
    run_sentiment = args.sentiment or args.all
    run_perplexity = args.perplexity or args.all

    if not any([run_scalar, run_toxicity, run_sentiment, run_perplexity]):
        print("No analysis specified; defaulting to scalar_eigensign claims.")
        run_scalar = True

    loader = build_dataloader(args)

    scalar_results_frames: List[pd.DataFrame] = []
    correlation_frames: List[pd.DataFrame] = []

    if run_scalar:
        os.makedirs(args.output_dir, exist_ok=True)
        runs = max(1, args.lexicon_runs)
        seeds = [args.lexicon_seed + i * args.lexicon_seed_step for i in range(runs)]
        use_prompts = (
            args.lexicon_gpt_model is not None
            or args.lexicon_prompts_file is not None
            or args.lexicon_runs > 1
        )
        prompts: List[str] = load_lexicon_prompts(args, runs) if use_prompts else []
        generator = setup_prompt_generator(args) if prompts else None

        for run_idx, seed in enumerate(seeds):
            run_name = f"run_{run_idx:02d}" if runs > 1 else "run_00"
            run_dir = args.output_dir if runs == 1 else os.path.join(args.output_dir, run_name)
            os.makedirs(run_dir, exist_ok=True)

            prompt_text = None
            raw_completion = None
            categorized_terms: Optional[Dict[str, Dict[str, float]]] = None
            raw_openai_dump: Optional[Dict[str, object]] = None

            if prompts:
                prompt_text = augment_prompt(prompts[run_idx], seed)
                if generator is None:
                    generator = setup_prompt_generator(args)
                lexicon, raw_completion, categorized_terms, raw_openai_dump = generate_lexicon_from_prompt(
                    prompt_text,
                    generator,
                    seed,
                    args,
                )
                with open(os.path.join(run_dir, 'prompt.txt'), 'w') as fh:
                    fh.write(prompt_text.strip() + '\n')
                with open(os.path.join(run_dir, 'completion.txt'), 'w') as fh:
                    fh.write((raw_completion or '').strip() + '\n')
                if raw_openai_dump is not None:
                    raw_path = os.path.join(run_dir, 'completion_raw.json')
                    with open(raw_path, 'w') as fh:
                        json.dump(raw_openai_dump, fh, indent=2)
            else:
                categorized_terms = build_categorized_lexicon({}, seed)
                lexicon = {
                    term: value
                    for category_terms in categorized_terms.values()
                    for term, value in category_terms.items()
                }

            lexicon_path = os.path.join(run_dir, 'lexicon.json')
            with open(lexicon_path, 'w') as fh:
                json.dump(lexicon, fh, indent=2, sort_keys=True)

            if categorized_terms is not None:
                categorized_path = os.path.join(run_dir, 'lexicon_by_category.json')
                with open(categorized_path, 'w') as fh:
                    json.dump(categorized_terms, fh, indent=2, sort_keys=True)

            df_analysis, corr_df = analyze_scalar_claims(
                loader.windows,
                run_dir,
                lexicon=lexicon,
                run_label=run_name,
                save_examples=not args.skip_examples,
                prompt_text=prompt_text,
                polarization_metric=args.polarization_metric,
            )

            df_analysis['lexicon_seed'] = seed
            corr_df['lexicon_seed'] = seed
            if prompt_text is not None:
                df_analysis['prompt'] = prompt_text
                corr_df['prompt'] = prompt_text
            if raw_completion is not None:
                df_analysis['completion_tokens'] = len(raw_completion.split()) if raw_completion else 0

            scalar_results_frames.append(df_analysis)
            correlation_frames.append(corr_df)

        if correlation_frames:
            summary_path = os.path.join(args.output_dir, 'lexicon_correlation_summary.csv')
            pd.concat(correlation_frames, ignore_index=True).to_csv(summary_path, index=False)
        if scalar_results_frames:
            results_path = os.path.join(args.output_dir, 'lexicon_scalar_summary.csv')
            pd.concat(scalar_results_frames, ignore_index=True).to_csv(results_path, index=False)

    toxicity_results_frames: List[pd.DataFrame] = []
    toxicity_correlation_frames: List[pd.DataFrame] = []
    perplexity_results_frames: List[pd.DataFrame] = []
    perplexity_correlation_frames: List[pd.DataFrame] = []

    if run_toxicity:
        toxicity_dir = os.path.join(args.output_dir, 'toxicity')
        df_toxicity, corr_toxicity = analyze_toxicity(
            loader.windows,
            toxicity_dir,
            extreme_threshold=args.toxicity_extreme_threshold,
            polarization_metric=args.polarization_metric,
            toxicity_batch_size=args.toxicity_batch_size,
            toxicity_progress=args.toxicity_progress,
        )
        toxicity_results_frames.append(df_toxicity)
        toxicity_correlation_frames.append(corr_toxicity)

    if run_perplexity:
        perplexity_dir = os.path.join(args.output_dir, 'perplexity')
        df_perplexity, corr_perplexity = analyze_perplexity(
            loader.windows,
            perplexity_dir,
            extreme_percentile=args.perplexity_extreme_percentile,
            raw_scores_dir=args.perplexity_raw_dir,
            force_recompute=args.perplexity_force_recompute,
            polarization_metric=args.polarization_metric,
        )
        perplexity_results_frames.append(df_perplexity)
        perplexity_correlation_frames.append(corr_perplexity)

    if run_sentiment:
        print("Sentiment analysis requires additional models; skipping.")

    print("\nAnalysis complete. Outputs stored in:", args.output_dir)
    return scalar_results_frames, toxicity_results_frames, perplexity_results_frames


if __name__ == '__main__':
    main()
