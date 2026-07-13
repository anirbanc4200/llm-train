import os
import warnings
import yaml
import queue
from threading import Thread

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from unsloth import FastLanguageModel
from transformers import TextIteratorStreamer

# ==========================================
# 1. Configuration
# ==========================================

# For your own fine-tuned text model:
# ADAPTER_DIR = "./qwen2.5-physio-unsloth/final_adapter"

# Text-only Llama model:
# ADAPTER_DIR = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

# Vision model:
ADAPTER_DIR = "unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit"

KEEP_LAST_TURNS = 4
MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 2048

MANDATORY_DISCLAIMER = (
    '<p><strong>M Physio Safety Disclaimer: This information is educational and does not replace personalized assessment '
    'from a qualified physical therapist or doctor. Please seek professional care if symptoms worsen, persist, or red flags '
    'are present.</strong></p>'
)

# ==========================================
# 2. Load Model and Processor
# ==========================================

print("Loading model...")

model, processor = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_DIR,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    device_map="auto"
)

FastLanguageModel.for_inference(model)

# For Vision models, Unsloth/Transformers may return a Processor.
# For text-only models, this may simply be a Tokenizer.
stream_tokenizer = getattr(processor, "tokenizer", processor)

if getattr(stream_tokenizer, "pad_token", None) is None:
    stream_tokenizer.pad_token = stream_tokenizer.eos_token

pad_token_id = getattr(stream_tokenizer, "pad_token_id", None)
eos_token_id = getattr(stream_tokenizer, "eos_token_id", None)

if pad_token_id is None:
    pad_token_id = eos_token_id

if pad_token_id is not None:
    model.config.pad_token_id = pad_token_id
    model.generation_config.pad_token_id = pad_token_id

# ==========================================
# 3. Load System Instruction
# ==========================================

with open("inference_system_instruction.yaml", "r", encoding="utf-8") as file:
    yaml_config = yaml.safe_load(file)


def yaml_to_prompt_string(data, indent=0):
    """
    Recursively converts a YAML dictionary into a readable prompt string.
    """
    prompt = ""

    if not isinstance(data, dict):
        return str(data)

    for key, value in data.items():
        prefix = "  " * indent

        if isinstance(value, dict):
            prompt += f"{prefix}{key.upper()}:\n"
            prompt += yaml_to_prompt_string(value, indent + 1)

        elif isinstance(value, list):
            prompt += f"{prefix}{key.upper()}:\n"

            for item in value:
                if isinstance(item, dict):
                    prompt += yaml_to_prompt_string(item, indent + 1)
                else:
                    prompt += f"{prefix}- {item}\n"

        else:
            prompt += f"{prefix}{key.upper()}: {value}\n"

    return prompt


SYSTEM_INSTRUCTION_STR = yaml_to_prompt_string(yaml_config)

RESPONSE_RULE = (
    "Response rules: Generate the full response in English only. "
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
    "<p><strong>M Physio Safety Disclaimer: This information is educational and does not replace personalized assessment from a qualified physical therapist or doctor. Please seek professional care if symptoms worsen, persist, or red flags are present.</strong></p>"
)

# ==========================================
# 4. Message Helpers for Vision Chat Template
# ==========================================

def make_text_message(role, text):
    """
    Llama 3.2 Vision requires content to be a list of typed blocks.
    """
    return {
        "role": role,
        "content": [
            {
                "type": "text",
                "text": str(text)
            }
        ]
    }


def extract_text_from_message(message):
    """
    Extract readable text from a message for printing history.
    """
    content = message.get("content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, dict):
        return content.get("text", "")

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))

        return "\n".join(parts)

    return ""


def normalize_vlm_messages(messages):
    """
    Converts any accidental string/dict content into proper Vision-compatible typed blocks.
    """
    normalized = []

    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")

        if isinstance(content, str):
            normalized.append(make_text_message(role, content))

        elif isinstance(content, dict):
            if content.get("type") == "text":
                normalized.append(make_text_message(role, content.get("text", "")))
            else:
                raise TypeError(f"Unsupported dict content block: {content}")

        elif isinstance(content, list):
            fixed_blocks = []

            for block in content:
                if isinstance(block, dict) and "type" in block:
                    fixed_blocks.append(block)
                elif isinstance(block, str):
                    fixed_blocks.append(
                        {
                            "type": "text",
                            "text": block
                        }
                    )
                else:
                    raise TypeError(f"Unsupported content block: {block}")

            normalized.append(
                {
                    "role": role,
                    "content": fixed_blocks
                }
            )

        else:
            raise TypeError(f"Unsupported message content type: {type(content)}")

    return normalized


def validate_vlm_messages(messages):
    """
    Fails early with a clear error if any message is not Vision-compatible.
    """
    for i, message in enumerate(messages):
        if "role" not in message:
            raise ValueError(f"Message {i} is missing role: {message}")

        if "content" not in message:
            raise ValueError(f"Message {i} is missing content: {message}")

        content = message["content"]

        if not isinstance(content, list):
            raise TypeError(
                f"Message {i} content must be a list of typed blocks, got {type(content)}: {content}"
            )

        for j, block in enumerate(content):
            if not isinstance(block, dict):
                raise TypeError(
                    f"Message {i}, block {j} must be dict, got {type(block)}: {block}"
                )

            if "type" not in block:
                raise ValueError(
                    f"Message {i}, block {j} missing 'type': {block}"
                )

            if block["type"] == "text" and "text" not in block:
                raise ValueError(
                    f"Message {i}, block {j} is text block but missing 'text': {block}"
                )


def trim_conversation_history(history, keep_last_turns=KEEP_LAST_TURNS):
    """
    Keeps the last N user/assistant turns.
    We do not store system messages for Llama 3.2 Vision.
    The instruction is injected into the current user prompt each turn.
    """
    max_messages = keep_last_turns * 2

    if len(history) > max_messages:
        history = history[-max_messages:]

    return history


def build_current_prompt(patient_query):
    """
    Builds the current prompt while keeping actual conversation history separate.
    """
    return (
        "CLINICAL ASSISTANT INSTRUCTIONS:\n"
        f"{SYSTEM_INSTRUCTION_STR}\n\n"
        "CURRENT PATIENT QUERY:\n"
        f"{patient_query}\n\n"
        f"{RESPONSE_RULE}"
    )


def is_safe_to_store_assistant_response(text):
    """
    Only stores complete, clean assistant responses into history.
    """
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
        '"system',
        "<|im_start|>",
        "<|im_end|>",
        "ibuprofen",
        "paracetamol",
        "painkiller",
        "painkillers",
        "anti-inflammatory tablet",
        "anti-inflammatory tablets",
    ]

    lowered = text.lower()

    for marker in forbidden_markers:
        if marker.lower() in lowered:
            return False

    return True


def move_inputs_to_device(inputs, device):
    """
    Moves BatchEncoding/BatchFeature/tensor inputs to the model device.
    """
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)

    if hasattr(inputs, "to"):
        return inputs.to(device)

    if isinstance(inputs, dict):
        moved = {}

        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(device)
            else:
                moved[key] = value

        return moved

    return inputs


def get_model_device(model):
    """
    Gets a safe default device for input tensors.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_input_ids(inputs):
    """
    Reads input_ids from either BatchEncoding or dict.
    """
    if isinstance(inputs, dict):
        return inputs["input_ids"]

    return inputs.input_ids


def get_attention_mask(inputs):
    """
    Reads attention_mask if available.
    """
    if isinstance(inputs, dict):
        return inputs.get("attention_mask", None)

    return getattr(inputs, "attention_mask", None)


# ==========================================
# 5. Streaming Helpers
# ==========================================

def normalize_assistant_response(text):
    """
    Cleans accidental role/header text before <think>.
    Keeps the actual model response starting from <think>.
    """
    text = text.strip()

    think_start = text.find("<think>")

    if think_start != -1:
        text = text[think_start:]

    return text.strip()


def run_generation_in_thread(model, generate_kwargs, error_queue):
    """
    Runs model.generate in a background thread.

    This allows TextIteratorStreamer to yield chunks while the model
    is still generating.
    """
    streamer = generate_kwargs.get("streamer")

    try:
        with torch.inference_mode():
            model.generate(**generate_kwargs)

    except Exception as exc:
        error_queue.put(exc)

        # Prevent the main streamer loop from hanging if generation crashes.
        try:
            if streamer is not None:
                streamer.end()
        except Exception:
            pass


def stream_generate_and_collect(model, stream_tokenizer, generate_kwargs):
    """
    Streams output in two stages:

    1. Assistant thinking:
       Shows only text inside <think>...</think>.

    2. Assistant response:
       Shows only final HTML after </think>.

    Returns full generated text for history validation.
    """
    generate_kwargs = dict(generate_kwargs)

    streamer = TextIteratorStreamer(
        stream_tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=1.0
    )

    generate_kwargs["streamer"] = streamer

    error_queue = queue.Queue()

    generation_thread = Thread(
        target=run_generation_in_thread,
        args=(model, generate_kwargs, error_queue),
        daemon=True
    )

    raw_output = ""

    displayed_think_len = 0
    displayed_final_len = 0

    thinking_started = False
    final_started = False

    print("\nAssistant thinking: ", end="", flush=True)

    generation_thread.start()

    while True:
        try:
            new_text = next(streamer)

        except StopIteration:
            break

        except queue.Empty:
            if not generation_thread.is_alive():
                break
            continue

        if not new_text:
            continue

        raw_output += new_text

        visible_buffer = raw_output.lstrip()

        think_start = visible_buffer.find("<think>")

        # Wait until the model actually starts the <think> block.
        # This avoids printing accidental role labels or whitespace.
        if think_start == -1:
            continue

        thinking_started = True

        think_content_start = think_start + len("<think>")
        think_end = visible_buffer.find("</think>", think_content_start)

        # Stage 1: still inside <think>.
        if think_end == -1 and not final_started:
            think_content = visible_buffer[think_content_start:]
            new_think_text = think_content[displayed_think_len:]

            if new_think_text:
                print(new_think_text, end="", flush=True)
                displayed_think_len = len(think_content)

            continue

        # Stage 1 ending and Stage 2 starting.
        if think_end != -1 and not final_started:
            think_content = visible_buffer[think_content_start:think_end]
            new_think_text = think_content[displayed_think_len:]

            if new_think_text:
                print(new_think_text, end="", flush=True)

            final_started = True

            print("\n\nAssistant response: ", end="", flush=True)

            final_content_start = think_end + len("</think>")
            final_content = visible_buffer[final_content_start:]

            final_to_display = final_content.lstrip()

            if final_to_display:
                print(final_to_display, end="", flush=True)

            displayed_final_len = len(final_content)

            continue

        # Stage 2: stream final answer only.
        if final_started:
            final_content_start = think_end + len("</think>")
            final_content = visible_buffer[final_content_start:]

            new_final_text = final_content[displayed_final_len:]

            if new_final_text:
                print(new_final_text, end="", flush=True)
                displayed_final_len = len(final_content)

    generation_thread.join()

    if not error_queue.empty():
        raise error_queue.get()

    if not thinking_started:
        print("\n\n[Debug: Model did not generate <think>. Raw output below.]\n")
        print(raw_output, end="", flush=True)

    elif not final_started:
        print("\n\n[Debug: Model did not close </think>. Raw output below.]\n")
        print(raw_output, end="", flush=True)

    print()

    return normalize_assistant_response(raw_output)


# ==========================================
# 6. Conversation State
# ==========================================

conversation_history = []

# ==========================================
# 7. Interactive Terminal Loop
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
        conversation_history = []
        print("Session context cleared.")
        continue

    if patient_query.lower() == "history":
        print("\nCurrent conversation history:\n")

        if not conversation_history:
            print("[No conversation history stored yet.]\n")
            continue

        for index, message in enumerate(conversation_history):
            role = message["role"]
            content = extract_text_from_message(message)
            content = content[:500] + "..." if len(content) > 500 else content

            print(f"[{index}] {role.upper()}:\n{content}\n")

        continue

    if not patient_query:
        continue

    # Build messages for current generation.
    generation_messages = trim_conversation_history(conversation_history.copy())

    current_prompt = build_current_prompt(patient_query)

    generation_messages.append(
        make_text_message("user", current_prompt)
    )

    generation_messages = normalize_vlm_messages(generation_messages)
    validate_vlm_messages(generation_messages)

    device = get_model_device(model)

    # For Llama 3.2 Vision, use processor.apply_chat_template.
    # Do not use get_chat_template(...) here.
    inputs = processor.apply_chat_template(
        generation_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    inputs = move_inputs_to_device(inputs, device)

    input_ids = get_input_ids(inputs)
    attention_mask = get_attention_mask(inputs)

    generate_kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": MAX_NEW_TOKENS,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "use_cache": True,
        "do_sample": False,
        "repetition_penalty": 1.05,
    }

    if attention_mask is not None:
        generate_kwargs["attention_mask"] = attention_mask

    assistant_response = stream_generate_and_collect(
        model=model,
        stream_tokenizer=stream_tokenizer,
        generate_kwargs=generate_kwargs
    )

    # Save current patient query into history.
    conversation_history.append(
        make_text_message("user", patient_query)
    )

    # Save assistant response only if complete and safe.
    if is_safe_to_store_assistant_response(assistant_response):
        conversation_history.append(
            make_text_message("assistant", assistant_response)
        )
    else:
        print("\n[Debug: Assistant response was not saved to history because it was incomplete or unsafe.]")

    conversation_history = trim_conversation_history(conversation_history)