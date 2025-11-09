import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import Dict, Optional, Tuple, List


class RelationDataset(Dataset):
    """
    Unified dataset class that handles different model types including Siamese BERT
    """

    def __init__(
            self,
            data: pd.DataFrame,
            model_type: str,
            tokenizer: Optional[AutoTokenizer] = None,
            max_length: int = 512,
            prompt_template: Optional[str] = None,
            label_to_word: Optional[Dict[int, str]] = None
    ):
        self.data = data
        self.model_type = model_type
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.label_to_word = label_to_word

        if model_type not in ["pet", "mlp", "bert", "siamese", "lora"]:
            raise ValueError(f"Unknown model type: {model_type}")

        if model_type in ["pet", "bert", "siamese", "lora"] and tokenizer is None:
            raise ValueError("Tokenizer required for PET, BERT, and Siamese models")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> Dict:
        row = self.data.iloc[idx]
        label = int(row['label'])

        if self.model_type == "mlp":
            # For BERT+MLP, return precomputed embeddings
            return {
                'parent_emb': torch.tensor(row['parent_emb'], dtype=torch.float32),
                'child_emb': torch.tensor(row['child_emb'], dtype=torch.float32),
                'label': torch.tensor(label, dtype=torch.long)
            }
        elif self.model_type == "pet" :
            # For PET+ALBERT, create masked token prediction input
            prompt = self.prompt_template.format(
                sentence1=str(row['body_parent']),
                sentence2=str(row['body_child']),
                mask_token=self.tokenizer.mask_token
            )
            encoding = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            mask_positions = (encoding['input_ids'][0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) != 1:
                raise ValueError(f"Expected exactly one mask token, found {len(mask_positions)}")

            return {
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'mask_pos': mask_positions[0],
                'label': torch.tensor(label, dtype=torch.long)
            }
        elif self.model_type == "lora":
            prompt = self.prompt_template.format(
                sentence1=str(row['body_parent']),
                sentence2=str(row['body_child'])
                # No mask_token here for Llama input
            )
            encoding = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                padding=False,  # Pad in collate_fn
                return_tensors="pt"  # Not strictly needed here, can do to_tensor later
            )
            input_ids = encoding['input_ids'].squeeze(0)
            attention_mask = encoding['attention_mask'].squeeze(0)

            # This is the index of the *last token of the prompt*.
            # The model's forward pass will use logits at this position to predict the *next* token (the verbalizer).
            prompt_end_idx = len(input_ids) - 1  # Or ensure it's the last non-pad token if padding happened

            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'prompt_end_idx': torch.tensor(prompt_end_idx, dtype=torch.long),  # New key
                'label': torch.tensor(label, dtype=torch.long)  # This is the 0, 1, 2 label
            }
        elif self.model_type == "siamese":
            # For Siamese BERT, encode parent and child texts separately
            parent_encoding = self.tokenizer(
                str(row['body_parent']),
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            child_encoding = self.tokenizer(
                str(row['body_child']),
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            return {
                'parent_input_ids': parent_encoding['input_ids'].squeeze(0),
                'parent_attention_mask': parent_encoding['attention_mask'].squeeze(0),
                'parent_token_type_ids': parent_encoding['token_type_ids'].squeeze(
                    0) if 'token_type_ids' in parent_encoding else None,
                'child_input_ids': child_encoding['input_ids'].squeeze(0),
                'child_attention_mask': child_encoding['attention_mask'].squeeze(0),
                'child_token_type_ids': child_encoding['token_type_ids'].squeeze(
                    0) if 'token_type_ids' in child_encoding else None,
                'label': torch.tensor(label, dtype=torch.long)
            }
        else:  # bert fine-tuning
            # For BERT fine-tuning, encode pair of sentences
            encoding = self.tokenizer(
                str(row['body_parent']),
                str(row['body_child']),
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            return {
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'token_type_ids': encoding['token_type_ids'].squeeze(0) if 'token_type_ids' in encoding else None,
                'label': torch.tensor(label, dtype=torch.long)
            }


def create_dataloaders(
        data_path: str,
        model_type: str,
        tokenizer: Optional[AutoTokenizer] = None,
        batch_size: int = 16,
        max_length: int = 512,
        prompt_template: Optional[str] = None,
        label_to_word: Optional[Dict[int, str]] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if model_type == "mlp":
        data = pd.read_pickle('precomputed_embeddings.pkl')
    else:
        data = pd.read_csv(data_path)

    df = data.sort_values(by="exact_time" if model_type == "mlp" else "datetime")

    # Split data
    n = len(df)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    # Create datasets
    train_dataset = RelationDataset(
        train_df, model_type, tokenizer, max_length, prompt_template, label_to_word
    )
    val_dataset = RelationDataset(
        val_df, model_type, tokenizer, max_length, prompt_template, label_to_word
    )
    test_dataset = RelationDataset(
        test_df, model_type, tokenizer, max_length, prompt_template, label_to_word
    )

    # Create collate function
    def collate_fn(batch: List[Dict]) -> Dict:
        if model_type == "mlp":
            return {
                'parent_emb': torch.stack([x['parent_emb'] for x in batch]),
                'child_emb': torch.stack([x['child_emb'] for x in batch]),
                'label': torch.stack([x['label'] for x in batch])
            }
        elif model_type == "pet":
            max_len = max(len(x['input_ids']) for x in batch)
            input_ids = torch.stack([
                torch.cat([x['input_ids'], torch.full((max_len - len(x['input_ids']),),
                                                      tokenizer.pad_token_id, dtype=torch.long)]) for x in batch
            ])
            attention_mask = torch.stack([
                torch.cat([x['attention_mask'], torch.zeros(max_len - len(x['attention_mask']),
                                                            dtype=torch.long)]) for x in batch
            ])
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'mask_positions': torch.tensor([x['mask_pos'] for x in batch]),
                'labels': torch.stack([x['label'] for x in batch])
            }


        elif model_type == "lora":

            max_len = 0

            for x_item in batch:

                if len(x_item['input_ids']) > max_len:
                    max_len = len(x_item['input_ids'])

            # More concise: max_len = max(len(x_item['input_ids']) for x_item in batch)

            input_ids_list = []
            attention_mask_list = []
            prompt_end_idx_list = []
            labels_list = []

            for x_item in batch:
                padding_length = max_len - len(x_item['input_ids'])
                padded_input_ids = torch.cat([
                    x_item['input_ids'],
                    torch.full((padding_length,), tokenizer.pad_token_id, dtype=torch.long)
                ])

                input_ids_list.append(padded_input_ids)
                padded_attention_mask = torch.cat([
                    x_item['attention_mask'],
                    torch.zeros(padding_length, dtype=torch.long)
                ])

                attention_mask_list.append(padded_attention_mask)
                prompt_end_idx_list.append(x_item['prompt_end_idx'])
                labels_list.append(x_item['label'])

            return {
                'input_ids': torch.stack(input_ids_list),
                'attention_mask': torch.stack(attention_mask_list),
                'prompt_end_idx': torch.stack(prompt_end_idx_list),  # Key for the trainer
                'labels': torch.stack(labels_list)
            }

        elif model_type == "siamese":
            # Handle parent texts
            parent_max_len = max(len(x['parent_input_ids']) for x in batch)
            parent_input_ids = torch.stack([
                torch.cat([x['parent_input_ids'],
                           torch.full((parent_max_len - len(x['parent_input_ids']),),
                                      tokenizer.pad_token_id, dtype=torch.long)]) for x in batch
            ])
            parent_attention_mask = torch.stack([
                torch.cat([x['parent_attention_mask'],
                           torch.zeros(parent_max_len - len(x['parent_attention_mask']),
                                       dtype=torch.long)]) for x in batch
            ])

            # Handle parent token_type_ids if present
            parent_token_type_ids = None
            if all(x['parent_token_type_ids'] is not None for x in batch):
                parent_token_type_ids = torch.stack([
                    torch.cat([x['parent_token_type_ids'],
                               torch.zeros(parent_max_len - len(x['parent_token_type_ids']),
                                           dtype=torch.long)]) for x in batch
                ])

            # Handle child texts
            child_max_len = max(len(x['child_input_ids']) for x in batch)
            child_input_ids = torch.stack([
                torch.cat([x['child_input_ids'],
                           torch.full((child_max_len - len(x['child_input_ids']),),
                                      tokenizer.pad_token_id, dtype=torch.long)]) for x in batch
            ])
            child_attention_mask = torch.stack([
                torch.cat([x['child_attention_mask'],
                           torch.zeros(child_max_len - len(x['child_attention_mask']),
                                       dtype=torch.long)]) for x in batch
            ])

            # Handle child token_type_ids if present
            child_token_type_ids = None
            if all(x['child_token_type_ids'] is not None for x in batch):
                child_token_type_ids = torch.stack([
                    torch.cat([x['child_token_type_ids'],
                               torch.zeros(child_max_len - len(x['child_token_type_ids']),
                                           dtype=torch.long)]) for x in batch
                ])

            result = {
                'parent_input_ids': parent_input_ids,
                'parent_attention_mask': parent_attention_mask,
                'child_input_ids': child_input_ids,
                'child_attention_mask': child_attention_mask,
                'labels': torch.stack([x['label'] for x in batch])
            }

            if parent_token_type_ids is not None:
                result['parent_token_type_ids'] = parent_token_type_ids
            if child_token_type_ids is not None:
                result['child_token_type_ids'] = child_token_type_ids

            return result
        else:  # bert
            max_len = max(len(x['input_ids']) for x in batch)
            input_ids = torch.stack([
                torch.cat([x['input_ids'], torch.full((max_len - len(x['input_ids']),),
                                                      tokenizer.pad_token_id, dtype=torch.long)]) for x in batch
            ])
            attention_mask = torch.stack([
                torch.cat([x['attention_mask'], torch.zeros(max_len - len(x['attention_mask']),
                                                            dtype=torch.long)]) for x in batch
            ])

            result = {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': torch.stack([x['label'] for x in batch])
            }

            # Add token_type_ids if present
            if all(x['token_type_ids'] is not None for x in batch):
                token_type_ids = torch.stack([
                    torch.cat([x['token_type_ids'],
                               torch.zeros(max_len - len(x['token_type_ids']),
                                           dtype=torch.long)]) for x in batch
                ])
                result['token_type_ids'] = token_type_ids

            return result

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader, test_loader