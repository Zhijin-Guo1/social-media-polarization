import pandas as pd
import torch
from torch_geometric.data import Data
import torch.nn.functional as F
# import torch_geometric.utils as utils # Not directly used in this snippet
import torch.nn as nn
import os
import sys
import json
import numpy as np  # Not directly used in these specific methods but often useful
import pickle
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from typing import Dict, Optional, List, Tuple

# Add parent directory to Python path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    # Try relative import first (for PyCharm)
    from ..utils.graph_utils import (
        find_largest_connected_component, compute_eigensign,
        compute_graph_polarity_unsigned_alignment_p_n_separation, compute_frustration_index,
        compute_signed_assortativity_for_lcc, compute_weighted_triadic_degree_of_balance,
        get_largest_component_signed_laplacian_partition
    )
except ImportError:
    # Fallback to absolute import (for direct script execution)
    from utils.graph_utils import (
        find_largest_connected_component, compute_eigensign,
        compute_graph_polarity_unsigned_alignment_p_n_separation, compute_frustration_index,
        compute_signed_assortativity_for_lcc, compute_weighted_triadic_degree_of_balance,
        get_largest_component_signed_laplacian_partition
    )



class BrexitTemporalDataLoader:
    def __init__(
            self,
            csv_path: str,
            adapter_path: str,
            llama_prompt_template: str,
            llama_verbalizer_map: Dict[str, str],  # e.g., {"0": "deny", "1": "neutral", "2": "agree"}
            llama_device: Optional[str] = None,
            text_features_path: Optional[str] = None,
            train_window: int = 3,
            val_window: int = 2,
            test_window: int = 2,
            use_features: bool = True,
            embed_dim: int = 32,
            random_state: int = 2,
            start_window: int = 0,
            llama_cache_path: Optional[str] = "my_llama_weights.json"
    ):
        # Initial setup
        self.csv_path = csv_path
        self.adapter_path = adapter_path
        self.llama_prompt_template = llama_prompt_template
        self.llama_verbalizer_map = llama_verbalizer_map
        self.train_window = train_window
        self.val_window = val_window
        self.test_window = test_window
        self.embed_dim = embed_dim
        self.random_state = random_state
        self.start_window = start_window
        self.processed = False
        self.current_window = start_window
        self.total_windows = 0
        self.windows = []
        self.use_features = use_features
        self.text_features_path = text_features_path
        self.text_features = None

        # Cache attributes
        self.llama_cache_path = llama_cache_path
        self.llama_weights_cache: Dict[str, float] = {}

        # --- Determine and Store Llama Device ---
        if llama_device:
            self.device_llama = torch.device(llama_device)
        else:
            self.device_llama = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Llama model operations will use device: {self.device_llama}")

        # --- Load Llama Model and Tokenizer ---
        try:
            # Default to pretrained adapter if no path specified
            if not os.path.exists(self.adapter_path):
                self.adapter_path = os.path.join(os.path.dirname(__file__), 'pretrained_adapters', 'lora')
                print(f"Using default adapter path: {self.adapter_path}")
            
            adapter_config_file = os.path.join(self.adapter_path, "adapter_config.json")
            with open(adapter_config_file, 'r') as f:
                adapter_config = json.load(f)
            base_model_name = adapter_config.get("base_model_name_or_path")
            if not base_model_name:
                raise ValueError("base_model_name_or_path not found in adapter_config.json")
            print(f"Loading base Llama model: {base_model_name}")

            model_dtype = torch.float16 if self.device_llama.type == 'cuda' else torch.float32

            base_llama_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=model_dtype
            )

            print(f"Loading LoRA adapter from: {self.adapter_path}")
            self.llama_model = PeftModel.from_pretrained(base_llama_model, self.adapter_path)
            self.llama_model.to(self.device_llama)
            self.llama_model.eval()
            print(f"Fine-tuned Llama LoRA model loaded, moved to {self.device_llama}, and set to evaluation mode.")

            # Optional: torch.compile for PyTorch 2.0+
            # if hasattr(torch, 'compile'):
            #     print("Attempting to compile Llama model with torch.compile...")
            #     try:
            #         self.llama_model = torch.compile(self.llama_model, mode="reduce-overhead")
            #         print("Llama model compiled successfully.")
            #     except Exception as e_compile:
            #         print(f"Warning: Failed to compile Llama model: {e_compile}. Proceeding with uncompiled model.")

            print(f"Loading Llama tokenizer from: {self.adapter_path}")
            self.llama_tokenizer = AutoTokenizer.from_pretrained(self.adapter_path)
            if self.llama_tokenizer.pad_token is None:
                print("Llama tokenizer missing pad_token, setting to eos_token.")
                self.llama_tokenizer.pad_token = self.llama_tokenizer.eos_token

            label_word_ids_path = os.path.join(self.adapter_path, "label_word_ids.pt")
            if not os.path.exists(label_word_ids_path):
                raise FileNotFoundError(f"label_word_ids.pt not found at {label_word_ids_path}")
            self.llama_label_index_to_token_id = torch.load(label_word_ids_path)
            print(
                f"Loaded label_word_ids (map from original label index to token ID): {self.llama_label_index_to_token_id}")

            num_mapped_labels = len(self.llama_verbalizer_map)
            self.ordered_sentiments = [None] * num_mapped_labels
            for str_label_idx, sentiment_word in self.llama_verbalizer_map.items():
                try:
                    label_idx = int(str_label_idx)
                    if 0 <= label_idx < num_mapped_labels:
                        self.ordered_sentiments[label_idx] = sentiment_word.lower()
                    else:
                        raise ValueError(
                            f"Label index {label_idx} from llama_verbalizer_map is out of bounds for {num_mapped_labels} labels.")
                except ValueError as e_map:
                    raise ValueError(
                        f"Keys in llama_verbalizer_map must be string representations of integers. Found: {str_label_idx}. Error: {e_map}")

            if None in self.ordered_sentiments:
                raise ValueError(
                    f"llama_verbalizer_map did not cover all label indices from 0 to {num_mapped_labels - 1}. Ordered sentiments: {self.ordered_sentiments}")
            print(f"Ordered sentiments for Llama output: {self.ordered_sentiments}")

        except Exception as e:
            print(f"Error during Llama model/tokenizer initialization in __init__: {e}")
            import traceback
            traceback.print_exc()
            raise

        num_sentiments = len(self.ordered_sentiments)
        verbalizer_token_ids_list = [None] * num_sentiments

        for i, sentiment_word in enumerate(self.ordered_sentiments):
            original_label_idx_str = None
            for k, v in self.llama_verbalizer_map.items():
                if v.lower() == sentiment_word:
                    original_label_idx_str = k
                    break
            if original_label_idx_str is None:
                raise ValueError(
                    f"Sentiment '{sentiment_word}' from ordered_sentiments not found in llama_verbalizer_map: {self.llama_verbalizer_map}")

            token_id_for_sentiment = self.llama_label_index_to_token_id.get(int(original_label_idx_str))
            if token_id_for_sentiment is None:
                raise ValueError(
                    f"Token ID for label index {original_label_idx_str} ('{sentiment_word}') not found in loaded label_word_ids: {self.llama_label_index_to_token_id}")
            verbalizer_token_ids_list[i] = token_id_for_sentiment

        self.llama_verbalizer_token_id_tensor = torch.tensor(verbalizer_token_ids_list, dtype=torch.long).to(
            self.device_llama)
        print(
            f"Llama verbalizer token ID tensor for logit extraction: {self.llama_verbalizer_token_id_tensor} on device {self.llama_verbalizer_token_id_tensor.device}")

        df = self.load_data(csv_path)
        if 'user_id' not in df.columns or 'item_id' not in df.columns:
            raise ValueError("'user_id' and 'item_id' columns are required in the CSV.")
        self.num_nodes = max(df['user_id'].max(), df['item_id'].max()) + 1

        if use_features:
            if text_features_path is None:
                raise ValueError("text_features_path must be provided when use_features=True")
            if not os.path.exists(text_features_path):
                raise FileNotFoundError(f"text_features_path {text_features_path} not found.")
            self.text_features = self._load_text_features(text_features_path)
            if not isinstance(self.text_features, torch.Tensor):
                raise TypeError(f"Loaded text_features from {text_features_path} is not a torch.Tensor.")
            self.embedding = nn.Parameter(self.text_features.clone())
            print(f"Initialized embeddings from text features with shape: {self.embedding.shape}")
        else:
            self.embedding = nn.Parameter(torch.eye(self.num_nodes))
            print(f"Initialized embeddings as identity matrix with shape: {self.embedding.shape}")

        self._load_llama_weights_cache()  # Load cache at the end of __init__

    def _load_llama_weights_cache(self):
        if self.llama_cache_path and os.path.exists(self.llama_cache_path):
            try:
                with open(self.llama_cache_path, 'r') as f:
                    self.llama_weights_cache = json.load(f)
                print(f"Loaded {len(self.llama_weights_cache)} items from Llama weights cache: {self.llama_cache_path}")
            except (json.JSONDecodeError, IOError) as e:
                print(
                    f"Warning: Could not load Llama weights cache from {self.llama_cache_path}: {e}. Starting with an empty cache.")
                self.llama_weights_cache = {}
        else:
            if self.llama_cache_path:
                print(f"Llama weights cache file not found: {self.llama_cache_path}. Starting with an empty cache.")
            else:
                print("No Llama weights cache file specified. Starting with an empty cache.")
            self.llama_weights_cache = {}

    def _save_llama_weights_cache(self):
        if self.llama_cache_path:
            try:
                with open(self.llama_cache_path, 'w') as f:
                    json.dump(self.llama_weights_cache, f, indent=4)
                print(f"Saved {len(self.llama_weights_cache)} items to Llama weights cache: {self.llama_cache_path}")
            except IOError as e:
                print(f"Warning: Could not save Llama weights cache to {self.llama_cache_path}: {e}")

    def _load_text_features(self, text_features_path: str) -> torch.Tensor:
        last_error: Optional[Exception] = None

        def convert(obj) -> torch.Tensor:
            if isinstance(obj, torch.Tensor):
                return obj.float()
            if isinstance(obj, pd.DataFrame):
                return torch.tensor(obj.to_numpy(dtype=np.float32, copy=False), dtype=torch.float32)
            if isinstance(obj, pd.Series):
                return torch.tensor(obj.to_numpy(dtype=np.float32), dtype=torch.float32)
            if isinstance(obj, np.ndarray):
                return torch.tensor(obj.astype(np.float32, copy=False), dtype=torch.float32)
            if isinstance(obj, (list, tuple)):
                return torch.tensor(np.asarray(obj, dtype=np.float32), dtype=torch.float32)
            return torch.tensor(np.asarray(obj, dtype=np.float32), dtype=torch.float32)

        def load_with_pickle(path: str):
            with open(path, 'rb') as fh:
                return pickle.load(fh)

        loaders = (
            ("pandas.read_pickle", lambda: pd.read_pickle(text_features_path)),
            ("pickle.load", lambda: load_with_pickle(text_features_path)),
            ("torch.load(weights_only=False)", lambda: torch.load(text_features_path, weights_only=False)),
            ("torch.load", lambda: torch.load(text_features_path)),
        )

        for name, loader in loaders:
            try:
                obj = loader()
                print(f"Loaded text features using {name}")
                tensor = convert(obj)
                if tensor.ndim == 1:
                    tensor = tensor.unsqueeze(1)
                return tensor.float()
            except Exception as exc:  # pragma: no cover - best effort loaders
                last_error = exc
                print(f"Failed loading text features with {name}: {exc}")

        raise RuntimeError(f"Could not load text features from {text_features_path}: {last_error}")

    @torch.no_grad()
    def _generate_continuous_weights(self, text_list_for_window: List[str], llama_batch_size: int = 8) -> List[float]:
        if not hasattr(self, 'llama_model') or not hasattr(self, 'llama_tokenizer'):
            raise AttributeError("Llama model and tokenizer must be initialized in the dataloader.")
        if not hasattr(self, 'ordered_sentiments') or len(self.ordered_sentiments) != 3:
            raise AttributeError(
                "self.ordered_sentiments must be initialized and have 3 elements (e.g., ['deny', 'neutral', 'agree']).")
        if not hasattr(self, 'llama_verbalizer_token_id_tensor'):
            raise AttributeError("self.llama_verbalizer_token_id_tensor must be initialized in __init__.")

        self.llama_model.eval()

        try:
            deny_idx = self.ordered_sentiments.index("deny")
            neutral_idx = self.ordered_sentiments.index("neutral")
            agree_idx = self.ordered_sentiments.index("agree")
        except ValueError:
            raise ValueError(
                f"self.ordered_sentiments ({self.ordered_sentiments}) must contain 'deny', 'neutral', and 'agree'.")

        num_texts_in_window = len(text_list_for_window)
        all_continuous_weights: List[Optional[float]] = [None] * num_texts_in_window

        prompts_to_process_with_llama: List[str] = []
        original_indices_for_llama_prompts: List[int] = []

        for original_idx, text_item_str in enumerate(text_list_for_window):
            if not isinstance(text_item_str, str):
                all_continuous_weights[original_idx] = 0.0
                continue

            try:
                child_text_marker = " child_text: "
                split_index = text_item_str.find(child_text_marker)
                if split_index == -1:
                    parsed_sentence1 = text_item_str
                    parsed_sentence2 = ""
                else:
                    parent_marker_len = len("parent_text: ")
                    parsed_sentence1 = text_item_str[parent_marker_len:split_index].strip()
                    parsed_sentence2 = text_item_str[split_index + len(child_text_marker):].strip()
            except Exception as e:
                all_continuous_weights[original_idx] = 0.0
                continue

            prompt_str = self.llama_prompt_template.format(
                sentence1=parsed_sentence1,
                sentence2=parsed_sentence2
            )

            if prompt_str in self.llama_weights_cache:
                all_continuous_weights[original_idx] = self.llama_weights_cache[prompt_str]
            else:
                prompts_to_process_with_llama.append(prompt_str)
                original_indices_for_llama_prompts.append(original_idx)

        if prompts_to_process_with_llama:
            num_prompts_for_llama = len(prompts_to_process_with_llama)
            for i in range(0, num_prompts_for_llama, llama_batch_size):
                batch_prompts = prompts_to_process_with_llama[i:i + llama_batch_size]

                if not batch_prompts:
                    continue

                inputs = self.llama_tokenizer(
                    batch_prompts,
                    return_tensors="pt", padding=True, truncation=True,
                    max_length=self.llama_tokenizer.model_max_length or 512
                ).to(self.device_llama)

                prompt_end_idx_batch = inputs['attention_mask'].sum(dim=1) - 1
                prompt_end_idx_batch = torch.clamp(prompt_end_idx_batch, min=0)

                model_outputs = self.llama_model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']
                )
                all_token_logits = model_outputs.logits
                current_batch_size_for_llama = inputs['input_ids'].size(0)
                prompt_end_idx_batch = prompt_end_idx_batch.to(all_token_logits.device)
                core_logits = all_token_logits[torch.arange(current_batch_size_for_llama), prompt_end_idx_batch]
                verbalizer_logits_batch = core_logits[:, self.llama_verbalizer_token_id_tensor]
                probs_batch = F.softmax(verbalizer_logits_batch, dim=-1)

                for j in range(probs_batch.size(0)):
                    probs_item = probs_batch[j]
                    p_disagreement = probs_item[deny_idx].item()
                    p_neutral = probs_item[neutral_idx].item()
                    p_agreement = probs_item[agree_idx].item()
                    continuous_weight = (p_agreement - p_disagreement) * (1.0 - p_neutral)

                    original_list_idx_of_this_prompt = original_indices_for_llama_prompts[i + j]
                    processed_prompt_str = prompts_to_process_with_llama[i + j]

                    all_continuous_weights[original_list_idx_of_this_prompt] = continuous_weight
                    self.llama_weights_cache[processed_prompt_str] = continuous_weight

        final_weights: List[float] = []
        for idx, weight in enumerate(all_continuous_weights):
            if weight is None:
                print(
                    f"Critical Warning: Weight at index {idx} for text '{text_list_for_window[idx][:50]}...' was not computed or fetched from cache. Defaulting to 0.0.")
                final_weights.append(0.0)
            else:
                final_weights.append(weight)

        if len(final_weights) != num_texts_in_window:
            print(
                f"Critical Warning: Final generated weight count ({len(final_weights)}) "
                f"does not match total input text count ({num_texts_in_window}). "
            )
            if len(final_weights) < num_texts_in_window:
                final_weights.extend([0.0] * (num_texts_in_window - len(final_weights)))
            elif len(final_weights) > num_texts_in_window:
                final_weights = final_weights[:num_texts_in_window]

        return final_weights

    def process(self):
        df = self.load_data(self.csv_path)
        df['date'] = pd.to_datetime(df['timestamp'], unit='s')
        df = df.sort_values('date')

        if 'text' not in df.columns:
            raise ValueError("CSV file must contain a 'text' column for raw text data.")

        unique_months = df['date'].dt.to_period('M').unique()
        total_window_size = self.train_window + self.val_window + self.test_window

        if total_window_size <= 0:
            raise ValueError("Total window size (train+val+test) must be positive.")
        if len(unique_months) < total_window_size:
            print(
                f"Warning: Not enough unique months ({len(unique_months)}) to form even one full window of size {total_window_size}.")
            self.total_windows = 0
        else:
            self.total_windows = len(unique_months) - total_window_size + 1

        if self.start_window >= self.total_windows and self.total_windows > 0:
            raise ValueError(
                f"start_window ({self.start_window}) must be less than total_windows ({self.total_windows})."
            )
        if self.total_windows == 0 and self.start_window > 0:
            raise ValueError(
                f"start_window ({self.start_window}) is > 0 but total_windows is 0. No data to process."
            )
        if self.total_windows == 0 and self.start_window == 0:
            print("Warning: No windows to process based on current settings and data.")
            self.processed = True
            return

        for i in range(self.total_windows):
            current_processing_window_idx = i
            if current_processing_window_idx < self.start_window:
                continue

            train_months = unique_months[
                           current_processing_window_idx: current_processing_window_idx + self.train_window]
            val_start_idx = current_processing_window_idx + self.train_window
            val_months = unique_months[val_start_idx: val_start_idx + self.val_window]
            test_start_idx = val_start_idx + self.val_window
            test_months = unique_months[test_start_idx: test_start_idx + self.test_window]

            print(f"\nProcessing window {i + 1}/{self.total_windows} (Overall index {current_processing_window_idx}):")
            print(f"  Train months: {train_months}")
            if self.val_window > 0: print(f"  Val months: {val_months}")
            if self.test_window > 0: print(f"  Test months: {test_months}")

            train_mask = df['date'].dt.to_period('M').isin(train_months)
            val_mask = df['date'].dt.to_period('M').isin(val_months) if self.val_window > 0 else pd.Series(
                [False] * len(df), index=df.index)
            test_mask = df['date'].dt.to_period('M').isin(test_months) if self.test_window > 0 else pd.Series(
                [False] * len(df), index=df.index)

            train_df = df[train_mask]
            val_df = df[val_mask]
            test_df = df[test_mask]

            if train_df.empty:
                train_text = []
                train_edge_index = torch.empty((2, 0), dtype=torch.long)
                train_edge_attr_discrete = torch.empty((0,), dtype=torch.long)
                train_continuous_labels = torch.empty((0,), dtype=torch.float32)
                if self.train_window > 0: print(
                    f"Warning: Train_df is empty for window {i + 1}. Skipping Llama processing for train split.")
            else:
                train_src_texts_dict = self.prepare_text_with_edges(train_df)
                train_src, train_dst, train_labels_discrete_orig = self.df_to_edges(train_df)
                train_edge_index_orig = torch.stack([train_src, train_dst])
                train_edge_index, train_edge_attr_discrete, train_text = self.to_undirected_with_text(
                    train_edge_index_orig, train_labels_discrete_orig, train_src_texts_dict, self.num_nodes
                )
                print(f"  Generating continuous weights for {len(train_text)} train texts...")
                train_edge_weights_continuous_list = self._generate_continuous_weights(train_text)
                train_continuous_labels = torch.tensor(train_edge_weights_continuous_list, dtype=torch.float32)

            if val_df.empty:
                val_text, val_edge_index, val_edge_attr_discrete, val_continuous_labels = [], torch.empty((2, 0),
                                                                                                          dtype=torch.long), torch.empty(
                    (0,), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
                if self.val_window > 0: print(f"Warning: Val_df is empty for window {i + 1}.")
            else:
                val_src_texts_dict = self.prepare_text_with_edges(val_df)
                val_src, val_dst, val_labels_discrete_orig = self.df_to_edges(val_df)
                val_edge_index_orig = torch.stack([val_src, val_dst])
                val_edge_index, val_edge_attr_discrete, val_text = self.to_undirected_with_text(
                    val_edge_index_orig, val_labels_discrete_orig, val_src_texts_dict, self.num_nodes
                )
                print(f"  Generating continuous weights for {len(val_text)} validation texts...")
                val_edge_weights_continuous_list = self._generate_continuous_weights(val_text)
                val_continuous_labels = torch.tensor(val_edge_weights_continuous_list, dtype=torch.float32)

            if test_df.empty:
                test_text, test_edge_index, test_edge_attr_discrete, test_continuous_labels = [], torch.empty((2, 0),
                                                                                                              dtype=torch.long), torch.empty(
                    (0,), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
                if self.test_window > 0: print(f"Warning: Test_df is empty for window {i + 1}.")
            else:
                test_src_texts_dict = self.prepare_text_with_edges(test_df)
                test_src, test_dst, test_labels_discrete_orig = self.df_to_edges(test_df)
                test_edge_index_orig = torch.stack([test_src, test_dst])
                test_edge_index, test_edge_attr_discrete, test_text = self.to_undirected_with_text(
                    test_edge_index_orig, test_labels_discrete_orig, test_src_texts_dict, self.num_nodes
                )
                print(f"  Generating continuous weights for {len(test_text)} test texts...")
                test_edge_weights_continuous_list = self._generate_continuous_weights(test_text)
                test_continuous_labels = torch.tensor(test_edge_weights_continuous_list, dtype=torch.float32)

            if not (train_edge_index.size(1) == train_continuous_labels.size(0) and \
                    val_edge_index.size(1) == val_continuous_labels.size(0) and \
                    test_edge_index.size(1) == test_continuous_labels.size(0)):
                print("Shapes before error:")
                print(
                    f"Train edges: {train_edge_index.shape}, Train continuous labels: {train_continuous_labels.shape}")
                print(f"Train discrete labels: {train_edge_attr_discrete.shape}, Train text: {len(train_text)}")
                print(f"Val edges: {val_edge_index.shape}, Val continuous labels: {val_continuous_labels.shape}")
                print(f"Test edges: {test_edge_index.shape}, Test continuous labels: {test_continuous_labels.shape}")
                raise ValueError("Mismatch between number of edges and number of generated continuous labels. ")

            train_polarization = self.compute_polarization_score(train_edge_index,
                                                                            train_continuous_labels) if train_edge_index.numel() > 0 else 0.0
            val_polarization = self.compute_polarization_score(val_edge_index,
                                                                          val_edge_attr_discrete) if val_edge_index.numel() > 0 else 0.0
            test_polarization = self.compute_polarization_score(test_edge_index,
                                                                           test_edge_attr_discrete) if test_edge_index.numel() > 0 else 0.0

            graph_data = Data(
                x=self.embedding.clone(),
                edge_index=train_edge_index,
                edge_attr=train_continuous_labels,
                num_nodes=self.num_nodes
            )

            window_data = {
                'graph': graph_data,
                'features': self.embedding.clone(),
                'text_features': self.text_features.clone() if self.text_features is not None else None,
                'train_edges': train_edge_index,
                'train_labels': train_continuous_labels,
                'train_discrete_labels': train_edge_attr_discrete,
                'val_edges': val_edge_index,
                'val_labels': val_continuous_labels,
                'val_discrete_labels': val_edge_attr_discrete,
                'test_edges': test_edge_index,
                'test_labels': test_continuous_labels,
                'test_discrete_labels': test_edge_attr_discrete,
                'train_period': train_months,
                'val_period': val_months,
                'test_period': test_months,
                'train_polarization': train_polarization,
                'val_polarization': val_polarization,
                'test_polarization': test_polarization,
                'train_text': train_text,
                'val_text': val_text,
                'test_text': test_text
            }
            self.windows.append(window_data)

        self._save_llama_weights_cache()  # Save cache after all windows are processed
        self.processed = True
        print("Processing complete.")

    def prepare_text_with_edges(self, df: pd.DataFrame) -> Dict[Tuple[int, int], str]:
        edge_to_text = {}
        for _, row in df.iterrows():
            src = int(row['user_id'])
            dst = int(row['item_id'])
            text = str(row['text'])
            edge_to_text[(src, dst)] = text
        return edge_to_text

    def to_undirected_with_text(self,
                                edge_index: torch.Tensor,
                                edge_attr: torch.Tensor,
                                edge_to_text_dict: Dict[Tuple[int, int], str],
                                num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        src_nodes_orig = edge_index[0].tolist()
        dst_nodes_orig = edge_index[1].tolist()
        attrs_orig = edge_attr.tolist()

        existing_edges_set = set()
        new_src_nodes = []
        new_dst_nodes = []
        new_edge_attributes = []
        new_text_list = []

        for i in range(len(src_nodes_orig)):
            u, v = src_nodes_orig[i], dst_nodes_orig[i]
            original_discrete_attr = attrs_orig[i]
            # The text here is raw text from CSV, not the Llama prompt format
            text_for_uv = edge_to_text_dict.get((u, v), "")

            # Format text for Llama input (parent_text: ..., child_text: ...)
            # This formatting should match what's done in _generate_continuous_weights for prompt creation
            # However, _generate_continuous_weights expects the combined string.
            # Here, new_text_list stores the combined string that will be fed to _generate_continuous_weights.
            # The actual prompt formatting like "parent_text: ... child_text: ..." happens inside _generate_continuous_weights
            # based on the structure of text_item_str.
            # For to_undirected_with_text, the text_for_uv and text_for_vu should be the raw texts
            # which are then combined in the "parent_text: [text1] child_text: [text2]" format
            # by whatever process calls _generate_continuous_weights.
            # Wait, the `train_text` from `process` method, which is the output of this function, *is*
            # `text_list_for_window` in `_generate_continuous_weights`.
            # The `text_item_str` in `_generate_continuous_weights` is directly an element from `new_text_list`.
            # So, `new_text_list` should contain strings like: "parent_text: text_parent child_text: text_child"

            # Let's re-evaluate: prepare_text_with_edges gives dict mapping (u,v) to single text (e.g. child's text)
            # The current structure of `to_undirected_with_text` assumes `edge_to_text_dict.get((u,v))` gives the relevant text for interaction u->v.
            # The prompt template `self.llama_prompt_template.format(sentence1=parsed_sentence1, sentence2=parsed_sentence2)`
            # implies that `text_item_str` (element of `new_text_list`) needs to be parsable into sentence1 and sentence2.
            # The current parsing in _generate_continuous_weights is:
            # child_text_marker = " child_text: "
            # split_index = text_item_str.find(child_text_marker)
            # parsed_sentence1 = text_item_str[parent_marker_len:split_index].strip()
            # parsed_sentence2 = text_item_str[split_index + len(child_text_marker):].strip()

            # This means `new_text_list` should indeed contain strings like "parent_text: [text1] child_text: [text2]".
            # However, `edge_to_text_dict` only stores one text per edge from the CSV's 'text' column.
            # This implies that the 'text' column in the CSV should ALREADY be in the format "parent_text: ... child_text: ..."
            # OR that `prepare_text_with_edges` needs to construct this format, possibly by looking up parent texts if the CSV is structured differently.

            # ASSUMING the 'text' column in the CSV (and thus `text_for_uv` and `text_for_vu`)
            # already contains the full string "parent_text: [p_text] child_text: [c_text]"
            # or is just a single piece of text that will be used as `sentence1` (if `sentence2` is optional in prompt).
            # Given the parsing logic in `_generate_continuous_weights`, it seems it expects a specific format.
            # If `edge_to_text_dict.get((u,v))` returns just "some text", and the prompt is "{sentence1} {sentence2}",
            # then `parsed_sentence1` would be "some text" and `parsed_sentence2` would be "". This seems plausible.
            # The key for caching is the final `prompt_str` created in `_generate_continuous_weights`.
            # The `text_for_uv` passed here is an element of `text_list_for_window`.

            if (u, v) not in existing_edges_set:
                new_src_nodes.append(u)
                new_dst_nodes.append(v)
                new_edge_attributes.append(original_discrete_attr)
                new_text_list.append(text_for_uv)  # This text_for_uv is an item that goes into text_list_for_window
                existing_edges_set.add((u, v))

            if u != v and (v, u) not in existing_edges_set:
                new_src_nodes.append(v)
                new_dst_nodes.append(u)
                new_edge_attributes.append(original_discrete_attr)
                text_for_vu = edge_to_text_dict.get((v, u), text_for_uv)  # Reuse u->v text if v->u text doesn't exist
                new_text_list.append(text_for_vu)
                existing_edges_set.add((v, u))

        final_edge_index = torch.tensor([new_src_nodes, new_dst_nodes], dtype=torch.long)
        final_edge_attributes_discrete = torch.tensor(new_edge_attributes,
                                                      dtype=torch.long)
        return final_edge_index, final_edge_attributes_discrete, new_text_list

    def compute_polarization_score(self, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> float:
        if edge_index.numel() == 0 or edge_attr.numel() == 0:
            return 0.0
        component_edge_index, component_edge_attr, _, component_size = find_largest_connected_component(
            edge_index, edge_attr, self.num_nodes
        )
        if component_edge_index.numel() == 0:
            return 0.0
        polarization_score1, _ = compute_eigensign(
            component_edge_index, component_edge_attr, component_size
        )

        # polarization_score= compute_weighted_triadic_degree_of_balance(
        #     component_edge_index, component_edge_attr, component_size
        # )


        full_partition, lcc_nodes_ids_from_part_func, lcc_ei_remap, lcc_labels_signed, lcc_size_from_part, lcc_meta = \
            compute_frustration_index(edge_index, edge_attr, self.num_nodes)
        polarization_score = lcc_meta['frustration_index']

        full_partition2, lcc_nodes_ids_from_part_func2, lcc_ei_remap2, lcc_labels_signed2, lcc_size_from_part2, lcc_meta2 = \
            get_largest_component_signed_laplacian_partition(component_edge_index, component_edge_attr, component_size)

        # # from find_largest_connected_component
        # current_lcc_nodes_ids = lcc_nodes_ids_from_part_func
        # current_lcc_ei_remap = lcc_ei_remap
        # current_lcc_labels_signed = lcc_labels_signed
        # current_lcc_size = lcc_size_from_part
        # lcc_node_partition_values = full_partition[current_lcc_nodes_ids]
        #
        # _, polarization_score = compute_signed_assortativity_for_lcc(
        #     current_lcc_ei_remap.cpu(),  # Remapped LCC edge index
        #     current_lcc_labels_signed.cpu(),
        #     current_lcc_size,  # LCC num_nodes
        #     lcc_node_partition_values,
        #     lcc_nodes_ids_from_part_func
        # )
        # polarization_score = compute_graph_polarity_unsigned_alignment_p_n_separation(component_edge_index, component_edge_attr, component_size)
        return polarization_score.item() if isinstance(polarization_score, torch.Tensor) else float(polarization_score)

    @staticmethod
    def df_to_edges(df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src = torch.tensor(df['user_id'].values, dtype=torch.long)
        dst = torch.tensor(df['item_id'].values, dtype=torch.long)
        labels_discrete = torch.tensor(df['label'].values, dtype=torch.long)
        assert torch.all((labels_discrete >= 0) & (labels_discrete <= 2)), "Labels in CSV must be 0, 1, or 2"
        return src, dst, labels_discrete

    def load_data(self, csv_path: str) -> pd.DataFrame:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found at {csv_path}")
        return pd.read_csv(csv_path)

    def get_next_window(self) -> Optional[Tuple]:
        if not self.processed:
            print("Data not processed yet. Calling self.process()...")
            self.process()

        if self.current_window < self.start_window or self.current_window >= (self.start_window + len(self.windows)):
            print(
                f"Current window {self.current_window} is out of processed range [{self.start_window}, {self.start_window + len(self.windows) - 1}]. No more windows.")
            return None

        window_internal_idx = self.current_window - self.start_window

        if window_internal_idx < 0 or window_internal_idx >= len(self.windows):
            print(
                f"Internal window index {window_internal_idx} out of bounds for self.windows (len {len(self.windows)}).")
            return None

        window_data = self.windows[window_internal_idx]
        window_data['graph'].x = self.embedding.clone()
        window_data['features'] = self.embedding.clone()
        self.current_window += 1

        return (
            window_data['graph'],
            window_data['features'],
            window_data['text_features'],
            window_data['train_edges'],
            window_data['train_labels'],
            window_data['train_discrete_labels'],
            window_data['val_edges'],
            window_data['val_labels'],
            window_data.get('val_discrete_labels'),
            window_data['test_edges'],
            window_data['test_labels'],
            window_data.get('test_discrete_labels'),
            window_data['train_period'],
            window_data['val_period'],
            window_data['test_period'],
            window_data['train_polarization'],
            window_data['val_polarization'],
            window_data['test_polarization'],
            window_data['train_text'],
            window_data['val_text'],
            window_data['test_text']
        )
