import os
import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
from typing import Dict, List, Tuple
import evaluate
import json
from dataloader import create_dataloaders
from model import get_model


class RelationTrainer:
    def __init__(
            self,
            model_type: str,
            config: Dict,
            data_path: str,
            output_dir: str
    ):
        self.model_type = model_type
        if model_type not in config:
            raise ValueError(f"Configuration for {model_type} not found in config file")
        self.config = config[model_type]
        self.data_path = data_path
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Set up tokenizer if needed
        self.tokenizer = None
        if model_type in ["pet", "bert", "siamese", "lora"]:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config["model_name"])
            if model_type == "lora":
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create model
        self.model = get_model(model_type, self.config)
        self.model.to(self.device)

        # Set up metrics
        self.accuracy_metric = evaluate.load("accuracy")
        self.f1_metric = evaluate.load("f1")

    def train(self):
        self._train_standard()

    def _train_standard(self):
        """Training loop for all model types including Siamese BERT"""
        # Create dataloaders
        train_loader, val_loader, test_loader = create_dataloaders(
            self.data_path,
            self.model_type,
            self.tokenizer,
            self.config.get("batch_size", 16),
            self.config.get("max_length", 512),
            self.config.get("prompt_template"),
            self.config.get("label_to_word")
        )

        # Setup optimizer and criterion
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.get("learning_rate", 2e-5),
            weight_decay=self.config.get("weight_decay", 0.01)
        )

        # Add scheduler
        num_training_steps = len(train_loader) * self.config.get("num_epochs", 5)
        num_warmup_steps = int(num_training_steps * self.config.get("warmup_ratio", 0.1))
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        criterion = nn.CrossEntropyLoss()

        # Training loop
        best_val_acc = 0
        num_epochs = self.config.get("num_epochs", 5)

        for epoch in range(num_epochs):
            # Training
            self.model.train()
            train_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

            for batch in progress_bar:
                optimizer.zero_grad()
                batch = {k: v.to(self.device) if v is not None else v for k, v in batch.items()}

                if self.model_type == "pet":
                    logits = self.model(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["mask_positions"]
                    )
                    loss = criterion(logits, batch["labels"])
                elif self.model_type == "mlp":
                    logits = self.model(batch["parent_emb"], batch["child_emb"])
                    loss = criterion(logits, batch["label"])
                elif self.model_type == "lora":
                    logits = self.model(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["prompt_end_idx"]
                    )
                    loss = criterion(logits, batch["labels"])
                elif self.model_type == "siamese":
                    # Handle Siamese BERT with separate parent/child inputs
                    outputs = self.model(
                        parent_input_ids=batch.get("parent_input_ids"),
                        parent_attention_mask=batch.get("parent_attention_mask"),
                        parent_token_type_ids=batch.get("parent_token_type_ids"),
                        child_input_ids=batch.get("child_input_ids"),
                        child_attention_mask=batch.get("child_attention_mask"),
                        child_token_type_ids=batch.get("child_token_type_ids"),
                        labels=batch["labels"]
                    )
                    loss = outputs.loss
                    logits = outputs.logits
                else:  # bert
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        token_type_ids=batch.get("token_type_ids"),
                        labels=batch["labels"]
                    )
                    loss = outputs.loss
                    logits = outputs.logits

                loss.backward()

                # Apply gradient clipping
                if self.config.get("max_grad_norm", 0) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.get("max_grad_norm", 1.0)
                    )

                optimizer.step()
                scheduler.step()
                train_loss += loss.item()
                progress_bar.set_postfix({"loss": train_loss / (progress_bar.n + 1)})

            # Validation
            val_metrics = self.evaluate(val_loader)
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Validation F1: {val_metrics['f1']:.4f}")

            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                self.save_model()

        # Test
        test_metrics = self.evaluate(test_loader)
        print("\nTest Results:")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test F1: {test_metrics['f1']:.4f}")

        # Save test metrics
        with open(os.path.join(self.output_dir, self.model_type, "test_results.json"), "w") as f:
            json.dump(test_metrics, f)

    def evaluate(self, dataloader) -> Dict[str, float]:
        """Evaluation for all model types including Siamese BERT"""
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                batch = {k: v.to(self.device) if v is not None else v for k, v in batch.items()}

                if self.model_type == "pet":
                    logits = self.model(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["mask_positions"]
                    )
                    preds = torch.argmax(logits, dim=1)
                    labels = batch["labels"]
                elif self.model_type == "mlp":
                    logits = self.model(batch["parent_emb"], batch["child_emb"])
                    preds = torch.argmax(logits, dim=1)
                    labels = batch["label"]
                elif self.model_type == "lora":
                    logits = self.model(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["prompt_end_idx"]  # Key from collate_fn
                    )
                    preds = torch.argmax(logits, dim=1)
                    labels = batch["labels"]
                elif self.model_type == "siamese":
                    # Handle Siamese BERT
                    outputs = self.model(
                        parent_input_ids=batch.get("parent_input_ids"),
                        parent_attention_mask=batch.get("parent_attention_mask"),
                        parent_token_type_ids=batch.get("parent_token_type_ids"),
                        child_input_ids=batch.get("child_input_ids"),
                        child_attention_mask=batch.get("child_attention_mask"),
                        child_token_type_ids=batch.get("child_token_type_ids")
                    )
                    preds = torch.argmax(outputs.logits, dim=1)
                    labels = batch["labels"]
                else:  # bert
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        token_type_ids=batch.get("token_type_ids")
                    )
                    preds = torch.argmax(outputs.logits, dim=1)
                    labels = batch["labels"]

                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        return {
            "accuracy": self.accuracy_metric.compute(
                predictions=all_preds,
                references=all_labels
            )["accuracy"],
            "f1": self.f1_metric.compute(
                predictions=all_preds,
                references=all_labels,
                average="weighted"
            )["f1"]
        }

    def save_model(self):
        """
        Save model to output directory under model-specific folders.
        Directory structure:
        output_dir/
            ├── bert/
            ├── pet/
            ├── mlp/
            └── siamese/
                ├── encoder/ (the encoder part can be used independently)
                ├── config.json
                ├── full_model.pt
                └── tokenizer files...
        """
        # Create base output directory if it doesn't exist
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # Create model-specific directory
        model_dir = os.path.join(self.output_dir, self.model_type)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)

        if self.model_type == "bert":
            self.model.save_pretrained(model_dir)
            self.tokenizer.save_pretrained(model_dir)
        elif self.model_type == "pet":
            self.model.model.save_pretrained(model_dir)
            self.tokenizer.save_pretrained(model_dir)
            torch.save(self.model.label_word_ids, os.path.join(model_dir, "label_word_ids.pt"))
        elif self.model_type == "lora":
            self.model.model.save_pretrained(model_dir)
            if self.tokenizer:
                self.tokenizer.save_pretrained(model_dir)
            if hasattr(self.model, 'label_word_ids') and self.model.label_word_ids:  # self.model is LORA_Llama instance
                torch.save(self.model.label_word_ids, os.path.join(model_dir, "label_word_ids.pt"))
        elif self.model_type == "siamese":
            # Save the encoder part for independent use in graph models
            encoder_dir = os.path.join(model_dir, "encoder")
            if not os.path.exists(encoder_dir):
                os.makedirs(encoder_dir)

            # Save the BERT encoder
            self.model.encoder.save_pretrained(encoder_dir)
            self.tokenizer.save_pretrained(encoder_dir)

            # Save the full model including classification head
            torch.save(self.model.state_dict(), os.path.join(model_dir, "full_model.pt"))

            # Save config with pooling strategy and combine method
            config = {
                "model_name": self.config["model_name"],
                "pooling_strategy": self.model.pooling_strategy,
                "combine_method": self.model.combine_method,
                "num_labels": self.config.get("num_labels", 3)
            }
            with open(os.path.join(model_dir, "siamese_config.json"), "w") as f:
                json.dump(config, f)
        else:  # mlp
            torch.save(self.model.state_dict(), os.path.join(model_dir, "model.pt"))

    def extract_embeddings(self, text_list, batch_size=32):
        """
        Extract embeddings for a list of texts using the trained Siamese encoder
        This is useful for initializing graph nodes after training
        """
        if self.model_type != "siamese":
            raise ValueError("Embedding extraction is only supported for Siamese models")

        self.model.eval()
        embeddings = []

        for i in range(0, len(text_list), batch_size):
            batch_texts = text_list[i:i + batch_size]
            encodings = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.get("max_length", 512),
                return_tensors="pt"
            )

            encodings = {k: v.to(self.device) for k, v in encodings.items()}

            with torch.no_grad():
                batch_embeddings = self.model._encode_text(
                    input_ids=encodings["input_ids"],
                    attention_mask=encodings["attention_mask"],
                    token_type_ids=encodings.get("token_type_ids")
                )

            embeddings.append(batch_embeddings.cpu())

        return torch.cat(embeddings, dim=0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True, choices=["pet", "mlp", "bert", "siamese", "lora"])
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--data_path", type=str, required=True, help="Path to data file")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    import json

    with open(args.config) as f:
        config = json.load(f)

    trainer = RelationTrainer(args.model_type, config, args.data_path, args.output_dir)
    trainer.train()