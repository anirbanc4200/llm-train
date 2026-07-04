import os
from re import match
from unittest import case

import yaml 
# Prevent memory fragmentation on your 8GB RTX 2070
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import pandas as pd
from datasets import load_dataset, concatenate_datasets
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig  # <-- Natively import SFTConfig from TRL
from unsloth.chat_templates import get_chat_template
from datasets import DatasetDict

torch.set_num_threads(16)

# ==========================================
# 1. Main Execution Guard (Crucial for Multi-Core)
# ==========================================
if __name__ == "__main__":

    # ==========================================
    # 1. Configuration
    # ==========================================
    MODEL_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"  # Base model with 4-bit quantization for memory efficiency
    #MODEL_ID = "./qwen2.5-physio-unsloth/final_adapter"
    OUTPUT_DIR = "./qwen2.5-physio-unsloth"

    # ==========================================
    # 2. Load Model & Configure Tokenizer
    # ==========================================
    """
    # Load the fine-tuned adapter and base model using Unsloth's FastLanguageModel. This method is optimized for memory efficiency, especially when loading models in 4-bit precision, which is crucial for fitting larger models within the constraints of an 8GB GPU. The device_map="auto" argument allows Unsloth to automatically determine the best way to distribute the model across available hardware, further optimizing memory usage and performance during inference.
    # After loading, the model will be ready for inference or further training, and the tokenizer will be configured to handle the conversational format expected by the Qwen-2.5 model architecture.
    # Note: Ensure that the MODEL_ID points to the correct directory where your fine-tuned adapter is saved. If you have a different model or adapter, update the MODEL_ID accordingly.
    # The use of FastLanguageModel from Unsloth allows for efficient loading and handling of the model, especially when working with large language models that may require memory optimizations to run effectively on hardware with limited VRAM.
    # After this step, you can proceed to apply the chat template to the tokenizer and set up the training or inference pipeline as needed.
    # If you encounter any issues with loading the model or tokenizer, make sure to verify that the paths are correct and that the necessary files are present in the specified directories. Additionally, ensure that your environment has the required dependencies installed to work with Unsloth and TRL.
    """
    print("Loading model and tokenizer with Unsloth...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=1024,  # Fit cleanly within 8GB VRAM
        load_in_4bit=True,
        unsloth_tiled_mlp=False
    )

    """
    # Apply standard Qwen-2.5 chat template rules directly to the tokenizer
    # This ensures that the tokenizer is configured to handle the conversational format expected by the model, including special tokens and formatting for user and assistant messages.
    # The get_chat_template function from Unsloth is used to apply the "qwen-2.5" chat template to the tokenizer. This template includes specific formatting rules and special tokens that are designed to work well with the Qwen-2.5 model architecture, ensuring that the tokenizer can properly encode and decode conversational inputs and outputs during training and inference.
    # By applying the chat template directly to the tokenizer, we ensure that all tokenization operations are consistent with the expected input format for the model, which can help improve training efficiency and model performance when working with conversational data.
    # Note: If you have a custom chat template or specific formatting requirements, you can modify the get_chat_template function call accordingly to apply your desired template to the tokenizer.
    # After this step, the tokenizer will be ready to process conversational inputs in the format expected by the Qwen-2.5 model, and you can proceed with training or inference as needed.
    # If you encounter any issues with tokenization or formatting during training, make sure to verify that the chat template is correctly applied and that the tokenizer is configured to handle the special tokens used in your conversational data.
    """
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="qwen-2.5",
    )

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|PAD_TOKEN|>"})
        model.resize_token_embeddings(len(tokenizer))

    # ==========================================
    # 3. Apply Memory-Optimized LoRA PEFT
    # ==========================================
    """
    # 3. Apply Memory-Optimized LoRA PEFT
    The get_peft_model function from Unsloth is used to apply a memory-optimized LoRA PEFT configuration to the loaded model. This configuration is designed to be efficient for training on hardware with limited VRAM, such as an 8GB GPU. The parameters specified include:
    - r: The rank of the LoRA matrices, set to 8 for a good balance between performance and memory usage.
    - target_modules: A list of module names in the model that will be targeted for LoRA adaptation. This includes projection layers commonly found in transformer architectures.
    - lora_alpha: A scaling factor for the LoRA updates, set to 16 to allow for effective learning while maintaining stability during training.
    - lora_dropout: Set to 0, as Unsloth is optimized to work without dropout for better performance on small datasets and limited VRAM.
    - bias: Set to "none" to avoid adding additional parameters for bias terms, which can help reduce memory usage.
    - use_gradient_checkpointing: Set to "unsloth" to enable high-efficiency memory saving during training, allowing for larger batch sizes or longer sequences without running out of memory.
    - random_state: A fixed random state (3407) is set for reproducibility, ensuring that the same random initialization is used each time the code is run, which can help with debugging and comparing results across different runs.
    """
    model = FastLanguageModel.get_peft_model(
        model,
        r=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,  # Unsloth is optimized with 0 dropout
        bias="none",
        use_gradient_checkpointing="unsloth",  # High-efficiency memory saving
        random_state=3407,
    )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    def get_status(label):
        match label:
            case "0":
                return "Pain Management"
            case "1":
                return "Chiropractic"
            case "2":
                return "Podiatry"
            case "3":
                return "Pediatrics - Neonatal"
            
    """
    # 3. Load System Instruction from YAML
    The system instruction is loaded from a YAML file named "train_system_instruction.yaml". 
    This file contains structured information that will be used to guide the model's behavior during training. 
    The YAML file is read and parsed using the yaml.safe_load function, which converts the YAML content into a Python dictionary. 
    This dictionary can then be processed to create a formatted string that serves as the system instruction for the model. 
    The use of YAML allows for a clear and organized way to define complex instructions and configurations, making it easier to manage and update the system instruction as needed.
    """
    with open("train_system_instruction.yaml", "r") as file:
        yaml_config = yaml.safe_load(file)
            
    """
    # The yaml_to_prompt_string function is a recursive function that takes a YAML dictionary and converts it into a formatted string suitable for use as a system instruction in a conversational model.
    # The function iterates through each key-value pair in the dictionary. If the value is another dictionary, it calls itself recursively to format that nested dictionary with increased indentation. If the value is a list, it formats each item in the list with a bullet point. For simple key-value pairs, it formats them in a straightforward "KEY: value" format.
    # The resulting string is structured to be easily readable and to clearly delineate different sections of the instruction, making it suitable for guiding the model's behavior during training or inference. This function is particularly useful for converting complex YAML configurations into a
    # clear and concise prompt that can be fed into a language model to provide it with the necessary context and instructions for generating responses. The use of indentation and formatting helps to enhance the readability of the prompt, making it easier for the model to understand the structure and hierarchy of the information provided.
    """
    def yaml_to_prompt_string(data, indent=0):
        """Recursively converts a YAML dictionary into a readable prompt string."""
        prompt = ""
        for key, value in data.items():
            prefix = "  " * indent
            if isinstance(value, dict):
                prompt += f"{prefix}{key.upper()}:\n{yaml_to_prompt_string(value, indent + 1)}"
            elif isinstance(value, list):
                prompt += f"{prefix}{key.upper()}:\n"
                for item in value:
                    prompt += f"{prefix}- {item}\n"
            else:
                prompt += f"{prefix}{key.upper()}: {value}\n"
        return prompt

    SYSTEM_INSTRUCTION_STR = yaml_to_prompt_string(yaml_config)

    """
    # 1. Load the dataset (Returns a DatasetDict)
    """
    # CHANGED: Load directly from the local CSV instead of Hugging Face Hub
    full_dataset = load_dataset("csv", data_files="mphysio_physiotherapy_questions.csv")
    dataset_all = full_dataset["train"].shuffle(seed=3407)

    """
    # 2. Extract the 'train' split and perform the first split (to create Test set)
    """
    first_split = dataset_all.train_test_split(test_size=0.02, seed=3407)

    """
    # 4. Construct the final DatasetDict that your Trainer expects
    """
    dataset = DatasetDict({
        'train': first_split['train'],
        'test': first_split['test']
    })

    """
    The formatting_prompts_func is designed to convert each example in the dataset into a structured text format that includes the question, options, and a detailed reasoning trace based on the provided explanation.
    """
    def formatting_prompts_func(examples):
        inputs    = examples["input"]
        output    = examples["output"]
        categories = examples["category"]

        texts = []
        for i, o, c in zip(inputs, output, categories):
            category_instruction = f"{SYSTEM_INSTRUCTION_STR}\n\nDATASET_CATEGORY: {str(c)}"
            messages = [
                {"role": "system", "content": category_instruction},
                {"role": "user", "content": str(i)},
                {"role": "assistant", "content": str(o)},
            ]
            
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)

        return {"text": texts}


    dataset = dataset.map(formatting_prompts_func, batched=True, num_proc=16)

    """ 4. Initialize Trainer """
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR, 
        per_device_train_batch_size=6, 
        gradient_accumulation_steps=32, 
        eval_strategy="epoch",
        save_strategy="steps",   
        save_steps=10000,  
        save_total_limit=2,   
        per_device_eval_batch_size=2, 
        warmup_steps=50, 
        num_train_epochs=1, 
        learning_rate=5e-5, 
        #fp16=not torch.cuda.is_bf16_supported(), 
        #bf16=torch.cuda.is_bf16_supported(), 
        fp16 = False,
        bf16 = True,
        optim="paged_adamw_8bit", 
        weight_decay=0.01, 
        lr_scheduler_type="linear", 
        seed=3407, 
        dataset_text_field="text",  
        max_seq_length=1024, 
        packing=True, 
        packing_strategy="bfd",
        max_steps=-1,               
        logging_steps=50,           
        dataloader_pin_memory=True,         
        dataloader_num_workers=0,     
        loss_type="nll"      
    )

    """ 5. Initialize SFT Trainer """
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],  
        eval_dataset={
            "test": dataset["test"]
        },
        args=training_args,
    )

    # ==========================================
    # 6. Run Execution
    # ==========================================
    print("Starting Unsloth Training Matrix...")
    trainer.train()

    print("Running final test evaluation on completely unseen data...")
    final_test_results = trainer.evaluate(
        eval_dataset=trainer.eval_dataset["test"], 
        metric_key_prefix="test"
    )
    print(f"Final Test Results: {final_test_results}")

    print("Saving fine-tuned adapter...")
    model.save_pretrained(f"{OUTPUT_DIR}/final_adapter")
    print("Training completed successfully!")
