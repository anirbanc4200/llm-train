import os
import warnings
import yaml

# Suppress Hugging Face deprecation and generation config warnings for a clean CLI
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Maintain your VRAM defense configuration for the 8GB card
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from transformers import TextStreamer

# ==========================================
# 1. Configuration & Loading
# ==========================================
#ADAPTER_DIR = "./qwen2.5-physio-unsloth/final_adapter"
ADAPTER_DIR = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
KEEP_LAST_TURNS = 4  # Keeps last 4 user/assistant turns for session context

print("Loading fine-tuned adapter and base model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_DIR,
    max_seq_length=4096,
    load_in_4bit=True,
    device_map="auto"
)

FastLanguageModel.for_inference(model)

tokenizer = get_chat_template(
    tokenizer,
    chat_template="qwen-2.5",
)

# FIX: Added skip_special_tokens=True to prevent <|im_end|> from printing
text_streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

# Ensure pad token is set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.config.pad_token_id = tokenizer.pad_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id

# ==========================================
# 2. Load System Instruction
# ==========================================
with open("inference_system_instruction.yaml", "r", encoding="utf-8") as file:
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

SYSTEM_RULE = (
    "[System Rule: Generate the full response in English only. "
    "Use valid patient-facing HTML only. "
    "Start immediately with <think>. "
    "The <think> tag must contain one short visible clinical safety summary sentence. "
    "Do not use phrases such as 'I should', 'the user wants', 'the patient has asked', or hidden chain-of-thought. "
    "Use previous patient messages as context for follow-up words like it, this, that, same problem, or previous issue. "
    "Do not invent symptoms, diagnosis, injury details, age, gender, occupation, medication, scan results, or medical history. "
    "If the patient has provided condition/body area plus timing or cause, answer directly with safe general physiotherapy guidance. "
    "Do not repeat the full vague-question checklist after the patient has already provided location and duration. "
    "If the patient asks whether to consult physiotherapy or a physiotherapist, answer directly in patient-friendly wording. "
    "For ankle sprain, mention physiotherapy can help with swelling, movement, strength, balance, walking, and safe return to sport. "
    "For home remedies, give only physiotherapy-safe self-management such as protection, rest, ice, compression, elevation, gentle pain-free movement, and activity modification. "
    "Do not recommend, dose, approve, or discuss how to take medication such as ibuprofen, paracetamol, painkillers, anti-inflammatory tablets, injections, creams, or supplements. "
    "If the patient asks about medication, politely say it is outside physiotherapy scope and refer them to a doctor or pharmacist. "
    "Mention urgent medical care first if there is inability to walk, severe swelling, deformity, numbness, worsening weakness, severe pain, or suspected fracture. "
    "All visible words after </think> must be inside allowed HTML tags. "
    "Do not use markdown, code fences, raw text, debug tags, Chinese, unsupported tags, or role labels like user/assistant/system. "
    "End with this exact paragraph and do not change the <strong> placement: "
    "<p><strong>M Physio Safety Disclaimer: This information is educational and does not replace personalized assessment from a qualified physical therapist or doctor. Please seek professional care if symptoms worsen, persist, or red flags are present.</strong></p>]"
)

# ==========================================
# 3. Conversation History Helpers
# ==========================================
conversation_history = [
    {
        "role": "system",
        "content": SYSTEM_INSTRUCTION_STR
    }
]


def trim_conversation_history(history, keep_last_turns=KEEP_LAST_TURNS):
    """
    Keeps system instruction plus the last N user/assistant turns.
    This prevents the prompt from becoming too long.
    """
    system_message = history[0]
    rest = history[1:]

    max_messages = keep_last_turns * 2

    if len(rest) > max_messages:
        rest = rest[-max_messages:]

    return [system_message] + rest

MANDATORY_DISCLAIMER = (
    '<p><strong>M Physio Safety Disclaimer: This information is educational and does not replace personalized assessment '
    'from a qualified physical therapist or doctor. Please seek professional care if symptoms worsen, persist, or red flags '
    'are present.</strong></p>'
)

def is_safe_to_store_assistant_response(text):
    text = text.strip()

    if not text.startswith("<think>"):
        return False

    if not text.endswith(MANDATORY_DISCLAIMER):
        return False

    forbidden_markers = [
        "\nuser\n",
        "\nassistant\n",
        "\nsystem\n",
        '"user',
        '"assistant',
        "<|im_start|>",
        "<|im_end|>",
        "ibuprofen",
        "paracetamol",
        "painkiller",
        "anti-inflammatory tablet",
    ]

    lowered = text.lower()

    for marker in forbidden_markers:
        if marker.lower() in lowered:
            return False

    return True


# ==========================================
# 4. Interactive Terminal Loop
# ==========================================
print("\n" + "=" * 50)
print("  Physiotherapy Assistant Verification CLI")
print("  Type 'exit' or 'quit' to end the session.")
print("  Type 'reset' to clear session context.")
print("  Type 'history' to view current session context.")
print("=" * 50 + "\n")

while True:
    try:
        patient_query = input("\nPatient Query: ")
    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")
        break

    patient_query = patient_query.strip()

    if patient_query.lower() in ["exit", "quit"]:
        print("Closing session.")
        break

    if patient_query.lower() == "reset":
        conversation_history = [
            {
                "role": "system",
                "content": SYSTEM_INSTRUCTION_STR
            }
        ]
        print("Session context cleared.")
        continue

    if patient_query.lower() == "history":
        print("\nCurrent conversation history:\n")

        for index, message in enumerate(conversation_history):
            role = message["role"]
            content = message["content"]

            if role == "system":
                content = content[:500] + "..." if len(content) > 500 else content

            print(f"[{index}] {role.upper()}:\n{content}\n")

        continue

    if not patient_query:
        continue

    # Add current patient query to conversation history.
    # SYSTEM_RULE is added only to the current user message.
    generation_messages = conversation_history.copy()

    generation_messages.append(
        {
            "role": "user",
            "content": f"{patient_query}\n\n{SYSTEM_RULE}"
        }
    )

    generation_messages = trim_conversation_history(generation_messages)

    inputs = tokenizer.apply_chat_template(
        generation_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        add_special_tokens=False,
        return_dict=True
    ).to("cuda")

    print("\nAssistant response: ", end="", flush=True)

    # Generate and stream response
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            streamer=text_streamer,
            max_new_tokens=1600,
            max_length=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
            do_sample=False,
            repetition_penalty=1.05
        )

    print()

    # Decode generated assistant response so it can be saved into history
    generated_ids = outputs[0][inputs.input_ids.shape[-1]:]

    assistant_response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    # Save assistant response into conversation history
    conversation_history.append(
        {
            "role": "user",
            "content": patient_query
        }
    )

    # Save assistant response only if complete and safe
    if is_safe_to_store_assistant_response(assistant_response):
        conversation_history.append(
            {
                "role": "assistant",
                "content": assistant_response
            }
        )
    else:
        print("\n[Debug: Assistant response was not saved to history because it was incomplete or unsafe.]")

    # Trim again after assistant response is added
    conversation_history = trim_conversation_history(conversation_history)