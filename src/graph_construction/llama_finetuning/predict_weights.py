import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel  # For loading LoRA adapters
import os
import json
import time
from typing import List, Dict, Optional

# --- LORA_Llama Class Definition ---
# IMPORTANT: You need to ensure the LORA_Llama class from your model.py
# is defined here or can be imported (e.g., from model import LORA_Llama).
# For this example, I'll assume it's available. If not, you'd paste its definition here.
# Make sure all necessary imports for LORA_Llama (like LoraConfig, get_peft_model, TaskType)
# are also present if you paste the class directly.

# Assuming LORA_Llama is defined in a file named model.py in the same directory or accessible in PYTHONPATH:
try:
    from model import LORA_Llama  # Attempt to import
except ImportError:
    print("ERROR: Could not import LORA_Llama from model.py.")
    print("Please ensure model.py is in the same directory or LORA_Llama class is defined in this script.")



# --- Standalone Testable Version of _generate_continuous_weights ---
@torch.no_grad()
def generate_continuous_weights_standalone(
        llama_model_instance: LORA_Llama,  # Expects an instance of your LORA_Llama class
        llama_tokenizer_instance: AutoTokenizer,
        prompt_template_str: str,
        ordered_sentiments_list: List[str],  # e.g., ['deny', 'neutral', 'agree']
        device: torch.device,
        text_list: List[str],
        batch_size: int = 1
) -> List[float]:
    """
    Generates continuous edge weights using the fine-tuned Llama model.
    This is a standalone version for testing.
    """
    if not hasattr(llama_model_instance, 'forward'):
        raise AttributeError(
            "llama_model_instance must be a valid model with a 'forward' method (e.g., LORA_Llama instance).")
    if not ordered_sentiments_list or len(ordered_sentiments_list) != 3:  # Assuming 3 sentiments
        raise AttributeError(
            "ordered_sentiments_list must be initialized and have 3 elements (e.g., ['deny', 'neutral', 'agree']).")

    llama_model_instance.eval()  # Ensure model is in eval mode
    all_continuous_weights_list: List[float] = []

    try:
        deny_idx_val = ordered_sentiments_list.index("deny")
        neutral_idx_val = ordered_sentiments_list.index("neutral")
        agree_idx_val = ordered_sentiments_list.index("agree")
    except ValueError:
        raise ValueError("ordered_sentiments_list must contain 'deny', 'neutral', and 'agree'.")

    for i in range(0, len(text_list), batch_size):
        batch_text_items_list = text_list[i:i + batch_size]
        prompts_batch_list = []

        for text_item_str_val in batch_text_items_list:
            try:
                child_text_marker_val = " child_text: "  # As per your example
                split_index_val = text_item_str_val.find(child_text_marker_val)

                if split_index_val == -1:
                    print(
                        f"Warning: Delimiter '{child_text_marker_val}' not found in text: '{text_item_str_val[:100]}...'. Using full text as sentence1.")
                    parsed_sentence1_val = text_item_str_val
                    parsed_sentence2_val = ""
                else:
                    parent_marker_len_val = len("parent_text: ")
                    parsed_sentence1_val = text_item_str_val[parent_marker_len_val:split_index_val].strip()
                    parsed_sentence2_val = text_item_str_val[split_index_val + len(child_text_marker_val):].strip()
            except Exception as e_parse:
                print(
                    f"Error parsing text_item: '{text_item_str_val[:100]}...'. Error: {e_parse}. Using full text as sentence1.")
                parsed_sentence1_val = text_item_str_val
                parsed_sentence2_val = ""

            prompt_str_val = prompt_template_str.format(sentence1=parsed_sentence1_val, sentence2=parsed_sentence2_val)
            prompts_batch_list.append(prompt_str_val)

        if not prompts_batch_list:
            all_continuous_weights_list.extend([0.0] * len(batch_text_items_list))  # Add default for failed batch
            continue

        # Tokenize the batch and move to device
        inputs_dict = llama_tokenizer_instance(
            prompts_batch_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=llama_tokenizer_instance.model_max_length or 512
        ).to(device)

        # Calculate prompt_end_idx for each item in the batch
        prompt_end_idx_batch_tensor = inputs_dict['attention_mask'].sum(dim=1) - 1

        # Ensure no negative indices (can happen if a sequence becomes empty after tokenization)
        if (prompt_end_idx_batch_tensor < 0).any():
            print(f"Warning: Negative prompt_end_idx detected for prompts: {prompts_batch_list}. Clamping to 0.")
            prompt_end_idx_batch_tensor = torch.clamp(prompt_end_idx_batch_tensor, min=0)

        # Get Llama model's verbalizer logits (this calls LORA_Llama.forward)
        verbalizer_logits_batch_tensor = llama_model_instance(
            input_ids=inputs_dict['input_ids'],
            attention_mask=inputs_dict['attention_mask'],
            prompt_end_idx=prompt_end_idx_batch_tensor
        )

        # Calculate probabilities
        probs_batch_tensor = F.softmax(verbalizer_logits_batch_tensor, dim=-1)

        for j in range(probs_batch_tensor.size(0)):
            probs_item_tensor = probs_batch_tensor[j]
            p_disagreement_val = probs_item_tensor[deny_idx_val].item()
            p_neutral_val = probs_item_tensor[neutral_idx_val].item()
            p_agreement_val = probs_item_tensor[agree_idx_val].item()

            continuous_weight_val = (p_agreement_val - p_disagreement_val) * (1.0 - p_neutral_val)
            all_continuous_weights_list.append(continuous_weight_val)

    if len(all_continuous_weights_list) != len(text_list):
        print(
            f"Warning: Mismatch in generated weights ({len(all_continuous_weights_list)}) vs input texts ({len(text_list)}). Padding with 0.0.")
        missing_weights_val = len(text_list) - len(all_continuous_weights_list)
        if missing_weights_val > 0:
            all_continuous_weights_list.extend([0.0] * missing_weights_val)
        elif missing_weights_val < 0:  # Should ideally not happen
            all_continuous_weights_list = all_continuous_weights_list[:len(text_list)]

    return all_continuous_weights_list


def main_test():
    # --- Configuration ---
    adapter_path = os.getenv("LLAMA_LORA_PATH", os.path.join("models", "pretrained_adapters", "lora"))

    # Load base model name from adapter_config.json
    adapter_config_file = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.exists(adapter_config_file):
        print(f"ERROR: adapter_config.json not found at {adapter_config_file}")
        return
    with open(adapter_config_file, 'r') as f:
        adapter_config_data = json.load(f)
    base_model_name = adapter_config_data.get("base_model_name_or_path")
    if not base_model_name:
        print(f"ERROR: base_model_name_or_path not found in {adapter_config_file}")
        return

    # These would typically come from Llama fine-tuning config
    llama_prompt_template = "Sentence 1: {sentence1}\nSentence 2: {sentence2}\nThe relationship is: "
    llama_verbalizer_map = {"0": "deny", "1": "neutral", "2": "agree"}  # Must match LORA_Llama's label_to_word
    num_labels = len(llama_verbalizer_map)

    # LoRA config parameters (can be taken from adapter_config or defaults in LORA_Llama)
    lora_r = adapter_config_data.get("r", 8)
    lora_alpha = adapter_config_data.get("lora_alpha", 16)
    lora_dropout = adapter_config_data.get("lora_dropout", 0.05)
    lora_target_modules = adapter_config_data.get("target_modules", None)  # LORA_Llama has defaults

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Test using device: {device}")

    # 1. Instantiate the LORA_Llama model
    try:
        # This is the fine-tuned model (Base Llama + LoRA adapter)
        # LORA_Llama class handles loading the base model and applying PEFT
        print(f"Loading LORA_Llama model with base: {base_model_name}...")
        # The LORA_Llama class from your model.py is used here.
        # It internally loads the base model and applies the LoRA configuration
        # passed to its __init__ (r, alpha, etc.) and then loads the adapter weights
        # from the PeftModel.from_pretrained step if that's how it's structured.
        # However, the standard way is:
        #   a. Load base model
        #   b. Load PeftModel by passing base model and adapter_path
        # The LORA_Llama class as provided by user does:
        #   a. Load base model
        #   b. Creates a NEW LoraConfig and applies it via get_peft_model. This creates a NEW PeftModel
        #      with RANDOMLY INITIALIZED adapter weights if no further loading step is done.
        # This needs to be corrected to load the PRE-TRAINED adapter.

        print("Loading base model for PEFT...")
        base_llama_model_for_peft = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32  # Use float16
        ).to(device)

        print(f"Loading PEFT model from adapter path: {adapter_path}")
        # This is the correct way to load a pre-trained PEFT adapter
        peft_model = PeftModel.from_pretrained(base_llama_model_for_peft, adapter_path).to(device)
        peft_model.eval()

        # For the test, we need an object that has the .forward() method structure
        # of LORA_Llama and the label_word_id_tensor.
        # We can create a simple wrapper or modify LORA_Llama to accept a pre-loaded peft_model.
        # For now, let's create a wrapper for the test.

        # Load label_word_ids to construct label_word_id_tensor
        label_word_ids_path = os.path.join(adapter_path, "label_word_ids.pt")
        if not os.path.exists(label_word_ids_path):
            print(f"ERROR: label_word_ids.pt not found at {label_word_ids_path}")
            return
        loaded_label_word_ids = torch.load(label_word_ids_path)  # Dict {int_label_idx: token_id}

        label_word_id_list_for_tensor = [loaded_label_word_ids[i] for i in range(num_labels)]
        final_label_word_id_tensor = torch.tensor(label_word_id_list_for_tensor, dtype=torch.long).to(device)

        class TestLlamaWrapper(torch.nn.Module):
            def __init__(self, model, label_tensor):
                super().__init__()
                self.model = model  # This is the PeftModel
                self.label_word_id_tensor = label_tensor

            def forward(self, input_ids, attention_mask, prompt_end_idx):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                all_token_logits = outputs.logits
                batch_size = input_ids.size(0)
                core_logits = all_token_logits[torch.arange(batch_size), prompt_end_idx]
                label_tensor_device = self.label_word_id_tensor.to(core_logits.device)
                label_verbalizer_logits = core_logits[:, label_tensor_device]
                return label_verbalizer_logits

        test_model_wrapper = TestLlamaWrapper(peft_model, final_label_word_id_tensor).to(device)
        test_model_wrapper.eval()
        print("Test Llama Wrapper with pre-trained LoRA adapter loaded.")

    except Exception as e:
        print(f"Error setting up the model for test: {e}")
        import traceback
        traceback.print_exc()
        return

    # 2. Load Tokenizer
    try:
        print(f"Loading tokenizer from: {adapter_path}")
        test_tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if test_tokenizer.pad_token is None:
            print("Test tokenizer missing pad_token, setting to eos_token.")
            test_tokenizer.pad_token = test_tokenizer.eos_token
    except Exception as e:
        print(f"Error loading tokenizer from {adapter_path}: {e}")
        return

    # 3. Prepare ordered_sentiments
    ordered_sentiments = [None] * len(llama_verbalizer_map)
    for str_label_idx, sentiment_word in llama_verbalizer_map.items():
        ordered_sentiments[int(str_label_idx)] = sentiment_word

    # --- Example Text ---
    example_text_str = "parent_text: you ask what we think so I'll tell you- I think you need to learn how to be graceful in defeat instead of being a whiner. I think you need to spend some time on the dmz between north and South Korea so you can see what socialism looks like when the radicals get their way. I also think you like being a lap dog to germany. Oh, and the UK EXISTED AND EVEN PROSPERED LONG BEFORE THE SOCIALIST CAGE OF THE EU EVER DID. child_text: God damn you are a deluded psycho lol. Maybe use some type of reasoning or facts to back up a reasonable argument instead of just incoherently ranting like a homeless person on cocaine lol."
    text_list_to_test = [example_text_str,
                         "parent_text: Hello world. child_text: Goodbye world."]  # Add a shorter one too

    # --- Call the function ---
    print(f"\nCalling generate_continuous_weights_standalone for {len(text_list_to_test)} items...")
    start_time_generation = time.time()
    try:
        continuous_weights_result = generate_continuous_weights_standalone(
            llama_model_instance=test_model_wrapper,  # Pass the wrapper
            llama_tokenizer_instance=test_tokenizer,
            prompt_template_str=llama_prompt_template,
            ordered_sentiments_list=ordered_sentiments,
            device=device,
            text_list=text_list_to_test,
            batch_size=1  # Test with batch size 1 for individual timing if needed, or >1
        )
        end_time_generation = time.time()

        print(f"\n--- Test Results ---")
        print(f"Function call finished in {end_time_generation - start_time_generation:.4f} seconds.")
        for i, text_input in enumerate(text_list_to_test):
            print(f"\nInput text {i + 1}: {text_input[:150]}...")  # Print snippet
            print(f"Generated continuous weight: {continuous_weights_result[i]}")

    except Exception as e:
        print(f"\nAn error occurred during generate_continuous_weights_standalone: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # IMPORTANT:
    # 1. Ensure the LORA_Llama class (from your model.py) is either in the same file,
    #    or model.py is in a location where it can be imported.
    #    The test script above now uses a TestLlamaWrapper to directly use the PeftModel.
    # 2. Adjust `adapter_path` if your saved model is elsewhere relative to this script.
    # 3. Make sure you have torch, transformers, peft installed.
    main_test()
