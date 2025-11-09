import torch
import torch.nn as nn
from transformers import (
    AlbertForMaskedLM,
    BertForSequenceClassification,
    AutoTokenizer, AutoModel, AutoModelForCausalLM
)
from typing import Dict, Optional
from peft import LoraConfig, get_peft_model, TaskType

class LORA_Llama(nn.Module):
    def __init__(self, model_name: str,num_labels: int, label_to_word: Dict[str, str],
                 lora_r: int = 8,  # LoRA rank
                 lora_alpha: int = 16,  # LoRA alpha
                 lora_dropout: float = 0.05,
                 lora_target_modules: list=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]):
        super().__init__()
        base_model = AutoModelForCausalLM.from_pretrained(model_name)
        # Define LoraConfig
        if lora_target_modules is None:
            # Common target modules for Llama, but verify for your specific Llama version
            # You might need to inspect the model architecture: print(base_model)
            lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM # For Llama
        )
        self.model = get_peft_model(base_model, config)
        # self.model.print_trainable_parameters() # Good to check!

        #  label_to_word
        self.num_labels = num_labels
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Important: Set pad_token if not already set for Llama tokenizer
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            # Or tokenizer.unk_token, depending on strategy.
            # This is crucial for padding in the dataloader.
            base_model.config.pad_token_id = tokenizer.pad_token_id
        self.label_word_ids = {}
        for label_id in range(num_labels):
            word = label_to_word[str(label_id)]
            word_ids = tokenizer.encode(word, add_special_tokens=False)
            if len(word_ids) != 1:
                raise ValueError(f"Label word '{word}' does not map to a single token")
            self.label_word_ids[label_id] = word_ids[0]

        self.label_word_id_list = [self.label_word_ids[i] for i in range(num_labels)]
        self.label_word_id_tensor = torch.tensor(self.label_word_id_list, dtype=torch.long)

    def forward(self, input_ids, attention_mask, prompt_end_idx):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        batch_size = input_ids.size(0)
        core_logits = logits[torch.arange(batch_size), prompt_end_idx]  # Shape: (batch_size, vocab_size)

        self.label_word_id_tensor = self.label_word_id_tensor.to(core_logits.device)
        label_verbalizer_logits = core_logits[:, self.label_word_id_tensor]

        return label_verbalizer_logits



class PETModel(nn.Module):
    """
    Pattern-Exploiting Training (PET) model for text classification.
    This model uses ALBERT with masked language modeling to predict class labels.

    The approach:
    1. Takes two input sentences and converts them to a prompt with a [MASK] token
    2. Maps class labels to words (e.g., 0 -> "deny", 1 -> "neutral", 2 -> "agree")
    3. Predicts the masked token, which should correspond to one of the label words

    Args:
        model_name (str): Name of the pretrained ALBERT model
        num_labels (int): Number of classification labels
        label_to_word (Dict[str, str]): Mapping from label indices to words
    """
    def __init__(
            self,
            model_name: str,
            num_labels: int,
            label_to_word: Dict[str, str]
    ):
        super().__init__()
        self.model = AlbertForMaskedLM.from_pretrained(model_name)
        self.num_labels = num_labels

        # Get token IDs for label words
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.label_word_ids = {}
        for label_id in range(num_labels):
            word = label_to_word[str(label_id)]
            word_ids = tokenizer.encode(word, add_special_tokens=False)
            if len(word_ids) != 1:
                raise ValueError(f"Label word '{word}' does not map to a single token")
            self.label_word_ids[label_id] = word_ids[0]

        self.label_word_id_list = [self.label_word_ids[i] for i in range(num_labels)]
        self.label_word_id_tensor = torch.tensor(self.label_word_id_list, dtype=torch.long)

    def forward(self, input_ids, attention_mask, mask_positions):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        batch_size = input_ids.size(0)
        mask_logits = logits[torch.arange(batch_size), mask_positions]
        self.label_word_id_tensor = self.label_word_id_tensor.to(mask_logits.device)
        label_logits = mask_logits[:, self.label_word_id_tensor]

        return label_logits

class MLPModel(nn.Module):
    """MLP classifier on top of pre-computed BERT embeddings"""
    def __init__(
            self,
            sbert_hidden_size: int = 384,
            hidden_dim: int = 256,
            num_classes: int = 3
    ):
        super().__init__()
        self.fc1 = nn.Linear(sbert_hidden_size * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, parent_emb, child_emb):
        combined_input = torch.cat((parent_emb, child_emb), dim=1)
        x = torch.relu(self.fc1(combined_input))
        return self.fc2(x)

class BertFineTuneModel:
    """BERT model with fine-tuning for sequence classification"""
    def __init__(
            self,
            model_name: str,
            num_labels: int = 3
    ):
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)



def get_model(model_type: str, config: Dict) -> nn.Module:
    """Factory function to create models based on type"""
    if model_type == "pet":
        return PETModel(
            model_name=config["model_name"],
            num_labels=config["num_labels"],
            label_to_word=config["label_to_word"]
        )
    elif model_type == "mlp":
        return MLPModel(
            sbert_hidden_size=config.get("sbert_hidden_size", 384),
            hidden_dim=config.get("hidden_dim", 256),
            num_classes=config.get("num_classes", 3)
        )
    elif model_type == "bert":
        model = BertFineTuneModel(
            model_name=config["model_name"],
            num_labels=config.get("num_labels", 3)
        )
        return model.model
    else:
        raise ValueError(f"Unknown model type: {model_type}")





class SiameseBERTModel(nn.Module):
    """
    Siamese BERT architecture for text pair classification.
    Encodes each text separately with shared BERT encoder,
    then combines embeddings for classification.

    This approach allows:
    1. Separate text representations that can be used independently in graphs
    2. Fine-tuned embeddings optimized for agreement/disagreement prediction
    """

    def __init__(
            self,
            model_name: str,
            num_labels: int = 3,
            combine_method: str = "concat_abs_diff",
            pooling_strategy: str = "cls"
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.pooling_strategy = pooling_strategy
        hidden_size = self.encoder.config.hidden_size

        # Determine combined dimension based on combination method
        if combine_method == "concat":
            combined_dim = hidden_size * 2
        elif combine_method == "concat_abs_diff":
            combined_dim = hidden_size * 3  # [u, v, |u-v|]
        elif combine_method == "concat_abs_diff_mul":
            combined_dim = hidden_size * 4  # [u, v, |u-v|, u*v]
        else:
            raise ValueError(f"Unknown combine method: {combine_method}")

        self.combine_method = combine_method

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_size),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_labels)
        )

    def _encode_text(self, input_ids, attention_mask, token_type_ids=None):
        """Encode a single text and apply pooling"""
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )

        if self.pooling_strategy == "cls":
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0]
        elif self.pooling_strategy == "mean":
            # Mean pooling - take average of all token embeddings
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1),
                                                                                            min=1e-9)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        return embeddings

    def _combine_embeddings(self, parent_emb, child_emb):
        """Combine embeddings based on specified method"""
        if self.combine_method == "concat":
            return torch.cat([parent_emb, child_emb], dim=1)
        elif self.combine_method == "concat_abs_diff":
            return torch.cat([
                parent_emb,
                child_emb,
                torch.abs(parent_emb - child_emb)
            ], dim=1)
        elif self.combine_method == "concat_abs_diff_mul":
            return torch.cat([
                parent_emb,
                child_emb,
                torch.abs(parent_emb - child_emb),
                parent_emb * child_emb
            ], dim=1)

    def forward(
            self,
            parent_input_ids=None,
            parent_attention_mask=None,
            parent_token_type_ids=None,
            child_input_ids=None,
            child_attention_mask=None,
            child_token_type_ids=None,
            labels=None,
            parent_emb=None,
            child_emb=None
    ):
        """
        Forward pass with support for:
        1. Raw text inputs for both parent and child
        2. Pre-computed embeddings
        """
        # Get embeddings if not provided
        if parent_emb is None:
            parent_emb = self._encode_text(
                parent_input_ids,
                parent_attention_mask,
                parent_token_type_ids
            )

        if child_emb is None:
            child_emb = self._encode_text(
                child_input_ids,
                child_attention_mask,
                child_token_type_ids
            )

        # Combine embeddings
        combined = self._combine_embeddings(parent_emb, child_emb)

        # Classification
        logits = self.classifier(combined)

        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)

        return SiameseBERTOutput(
            loss=loss,
            logits=logits,
            parent_embedding=parent_emb,
            child_embedding=child_emb
        )


class SiameseBERTOutput:
    """Container for Siamese BERT outputs"""

    def __init__(self, loss=None, logits=None, parent_embedding=None, child_embedding=None):
        self.loss = loss
        self.logits = logits
        self.parent_embedding = parent_embedding
        self.child_embedding = child_embedding


# Update model factory to include Siamese option
def get_model(model_type: str, config: Dict) -> nn.Module:
    """Factory function to create models based on type"""
    if model_type == "pet":
        return PETModel(
            model_name=config["model_name"],
            num_labels=config["num_labels"],
            label_to_word=config["label_to_word"]
        )
    elif model_type == "lora":
        return LORA_Llama(
            model_name=config["model_name"],
            num_labels=config["num_labels"],
            label_to_word=config["label_to_word"],
            lora_r=config.get("lora_r", 8), # Get LoRA params from config or use defaults
            lora_alpha=config.get("lora_alpha", 16),
            lora_dropout=config.get("lora_dropout", 0.05),
            lora_target_modules=config.get("lora_target_modules", None)
        )
    elif model_type == "mlp":
        return MLPModel(
            sbert_hidden_size=config.get("sbert_hidden_size", 384),
            hidden_dim=config.get("hidden_dim", 256),
            num_classes=config.get("num_classes", 3)
        )
    elif model_type == "bert":
        model = BertForSequenceClassification.from_pretrained(
            config["model_name"],
            num_labels=config.get("num_labels", 3)
        )
        return model
    elif model_type == "siamese":
        return SiameseBERTModel(
            model_name=config["model_name"],
            num_labels=config.get("num_labels", 3),
            combine_method=config.get("combine_method", "concat_abs_diff"),
            pooling_strategy=config.get("pooling_strategy", "cls")
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")