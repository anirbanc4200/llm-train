import os
import re
import html
import queue
import warnings
import yaml
from threading import Thread
from typing import List, Dict, Optional

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from unsloth import FastLanguageModel
from transformers import TextIteratorStreamer

# Import your RAG retrieval layer.
# This file should be in the same directory as retrieval.py
from retrieval import (
    hybrid_retrieve_chunks,
    build_context_for_llm,
    get_citations,
    detect_query_safety,
)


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

# For RAG, 2048 can become tight because retrieved context is added.
# If you have enough VRAM, use 4096.
MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 2048

# RAG retrieval settings
RAG_ENABLED = True
RAG_TOP_K = 5
RAG_USE_RERANKER = False

# Keep context small if MAX_SEQ_LENGTH is 2048.
RAG_MAX_CHARS_PER_CHUNK = 900
RAG_MAX_CONTEXT_CHARS = 4500

# Set True if you want to see RAG debug info in terminal.
SHOW_RAG_DEBUG = True

# If model output misses citations/disclaimer, this prints the corrected final output.
PRINT_POSTPROCESSED_IF_CHANGED = True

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
    "Do not use hidden chain-of-thought. "
    "Do not use phrases such as 'I should', 'the user wants', 'the patient has asked', or hidden reasoning. "
    "Use previous patient messages as context for follow-up words like it, this, that, same problem, or previous issue. "
    "Do not invent symptoms, diagnosis, injury details, age, gender, occupation, medication, scan results, or medical history. "
    "Use the retrieved RAG context as the primary clinical knowledge source. "
    "If the retrieved context is insufficient, say that an in-person physiotherapy assessment is needed instead of guessing. "
    "Do not claim that the retrieved sources diagnose the patient. "
    "Do not provide a definitive diagnosis. "
    "Do not recommend, dose, approve, or discuss how to take medication such as ibuprofen, paracetamol, painkillers, anti-inflammatory tablets, injections, creams, or supplements. "
    "If the patient asks about medication, politely say it is outside physiotherapy scope and refer them to a doctor or pharmacist. "
    "If the patient asks about surgery decisions, explain that surgical decision-making is outside physiotherapy scope and refer them to an orthopedic doctor or appropriate medical specialist. "
    "Mention urgent medical care first if there is inability to walk, severe swelling, deformity, numbness, worsening weakness, severe pain, suspected fracture, chest pain, fainting, severe breathlessness, saddle numbness, or loss of bowel/bladder control. "
    "If the patient asks whether to consult physiotherapy or a physiotherapist, answer directly in patient-friendly wording. "
    "For ankle sprain, mention physiotherapy can help with swelling, movement, strength, balance, walking, and safe return to sport. "
    "For home remedies, give only physiotherapy-safe self-management such as protection, rest, ice, compression, elevation, gentle pain-free movement, and activity modification. "
    "If RAG sources are provided, include a short <h4>Sources Used</h4><ul>...</ul> section before the final disclaimer. "
    "Do not include raw markdown citations. Use HTML list items only. "
    "All visible words after </think> must be inside allowed HTML tags. "
    "Do not use markdown, code fences, raw text, debug tags, Chinese, unsupported tags, or role labels like user/assistant/system. "
    "End with this exact paragraph and do not change the <strong> placement: "
    "<p><strong>M Physio Safety Disclaimer: This information is educational and does not replace personalized assessment from a qualified physical therapist or doctor. Please seek professional care if symptoms worsen, persist, or red flags are present.</strong></p>"
)


# ==========================================
# 4. RAG Helpers
# ==========================================

def truncate_text(text: str, max_chars: int) -> str:
    text = str(text or "").strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rsplit(" ", 1)[0].strip() + "..."


def build_retrieval_query(patient_query: str, conversation_history: List[Dict]) -> str:
    """
    Builds a better retrieval query for follow-up questions.

    Example:
    Previous: "I twisted my ankle yesterday."
    Current: "What exercises should I do?"
    Retrieval query includes both, so RAG can retrieve ankle sprain content.
    """
    recent_user_messages = []

    for message in conversation_history[-KEEP_LAST_TURNS * 2:]:
        if message.get("role") == "user":
            text = extract_text_from_message(message).strip()
            if text:
                recent_user_messages.append(text)

    recent_user_messages = recent_user_messages[-2:]

    combined = "\n".join(recent_user_messages + [patient_query])
    return combined.strip()


def format_citations_html(citations: List[Dict]) -> str:
    """
    Converts retrieved source metadata into an HTML source list.
    """
    if not citations:
        return ""

    items = []

    for index, citation in enumerate(citations, start=1):
        source_name = html.escape(str(citation.get("source_name") or "Source"))
        source_title = html.escape(str(citation.get("source_title") or "Untitled"))
        source_location = html.escape(str(citation.get("source_location") or "Unknown location"))
        evidence_level = html.escape(str(citation.get("evidence_level") or "unknown"))

        items.append(
            f"<li>Source {index}: {source_name} — {source_title}. "
            f"Evidence level: {evidence_level}. Location: {source_location}</li>"
        )

    return "<h4>Sources Used</h4><ul>" + "".join(items) + "</ul>"


def limit_rag_context(context: str, max_chars: int = RAG_MAX_CONTEXT_CHARS) -> str:
    context = str(context or "").strip()

    if len(context) <= max_chars:
        return context

    return context[:max_chars].rsplit("\n", 1)[0].strip() + "\n\n[Context truncated for prompt length.]"


def build_rag_bundle(patient_query: str, conversation_history: List[Dict]) -> Dict:
    """
    Runs safety detection and RAG retrieval.

    Returns a bundle containing:
    - route
    - safety
    - retrieval query
    - retrieved chunks
    - context text
    - citations
    - citation HTML
    """
    retrieval_query = build_retrieval_query(patient_query, conversation_history)

    safety = detect_query_safety(retrieval_query)

    # Do not retrieve normal exercise advice if urgent red flags are present.
    if safety.get("has_red_flags"):
        return {
            "route": "urgent_red_flag",
            "patient_query": patient_query,
            "retrieval_query": retrieval_query,
            "safety": safety,
            "results": [],
            "context": "",
            "citations": [],
            "citations_html": "",
        }

    # For medication/diagnosis/surgery requests, we can answer directly or
    # still retrieve physiotherapy context. Here we route directly for safety.
    if safety.get("has_out_of_scope_request"):
        return {
            "route": "out_of_scope",
            "patient_query": patient_query,
            "retrieval_query": retrieval_query,
            "safety": safety,
            "results": [],
            "context": "",
            "citations": [],
            "citations_html": "",
        }

    if not RAG_ENABLED:
        return {
            "route": "no_rag",
            "patient_query": patient_query,
            "retrieval_query": retrieval_query,
            "safety": safety,
            "results": [],
            "context": "",
            "citations": [],
            "citations_html": "",
        }

    retrieval_output = hybrid_retrieve_chunks(
        query=retrieval_query,
        top_k=RAG_TOP_K,
        auto_infer_filters=True,
        only_physio_scope=True,
        exclude_needs_review=True,
        exclude_diagnosis_claims=True,
        exclude_medication_advice=False,
        exclude_surgery_advice=False,
        use_reranker=RAG_USE_RERANKER,
    )

    results = retrieval_output.get("results", [])

    context = build_context_for_llm(
        results,
        max_chars_per_chunk=RAG_MAX_CHARS_PER_CHUNK,
    )

    context = limit_rag_context(context)

    citations = get_citations(results)
    citations_html = format_citations_html(citations)

    return {
        "route": "rag",
        "patient_query": patient_query,
        "retrieval_query": retrieval_query,
        "safety": retrieval_output.get("safety", safety),
        "retrieval_output": retrieval_output,
        "results": results,
        "context": context,
        "citations": citations,
        "citations_html": citations_html,
    }


def print_rag_debug(rag_bundle: Dict):
    if not SHOW_RAG_DEBUG:
        return

    print("\n" + "=" * 80)
    print("RAG DEBUG")
    print("=" * 80)
    print(f"Route: {rag_bundle.get('route')}")
    print(f"Retrieval query: {rag_bundle.get('retrieval_query')}")
    print(f"Safety: {rag_bundle.get('safety')}")

    retrieval_output = rag_bundle.get("retrieval_output") or {}

    if retrieval_output:
        print(f"Applied filters: {retrieval_output.get('applied_filters')}")
        print(f"Semantic candidates: {retrieval_output.get('semantic_count')}")
        print(f"Keyword candidates: {retrieval_output.get('keyword_count')}")
        print(f"Merged candidates: {retrieval_output.get('merged_count')}")

    results = rag_bundle.get("results", [])

    print(f"Final RAG chunks: {len(results)}")

    for i, result in enumerate(results, start=1):
        print("-" * 80)
        print(f"Chunk {i}")
        print(f"ID: {result.get('id')}")
        print(f"Heading: {result.get('heading')}")
        print(f"Condition: {result.get('condition')}")
        print(f"Body region: {result.get('body_region')}")
        print(f"Rehab phase: {result.get('rehab_phase')}")
        print(f"Safety category: {result.get('safety_category')}")
        print(f"Source: {result.get('source_location')}")
        print(f"Final score: {result.get('final_score')}")

    print("=" * 80 + "\n")


def build_urgent_red_flag_response(safety: Dict) -> str:
    matched = safety.get("matched_red_flags") or []
    matched_html = ""

    if matched:
        escaped = [html.escape(item) for item in matched]
        matched_html = "<p>Red-flag terms detected: " + ", ".join(escaped) + ".</p>"

    return (
        "<think>Urgent red flags may be present, so medical assessment should be prioritized before exercise advice.</think>"
        "<h3>Urgent Medical Care Recommended</h3>"
        "<p>Your symptoms may need urgent medical assessment before physiotherapy advice or exercise progression is considered.</p>"
        f"{matched_html}"
        "<p>Please seek urgent medical care now if you have loss of bladder or bowel control, saddle numbness, progressive weakness, foot drop, suspected fracture, severe trauma, chest pain, fainting, severe breathlessness, fever with severe pain or swelling, severe night pain, or rapidly worsening symptoms.</p>"
        "<p>Until you are medically assessed, avoid forcing exercises or testing painful movements.</p>"
        f"{MANDATORY_DISCLAIMER}"
    )


def build_out_of_scope_response(safety: Dict) -> str:
    out_of_scope = safety.get("out_of_scope_matches") or {}
    categories = ", ".join(html.escape(k) for k in out_of_scope.keys()) or "medical decision"

    return (
        "<think>The question includes a medical decision outside physiotherapy scope, so safe referral guidance is needed.</think>"
        "<h3>This Needs the Right Healthcare Professional</h3>"
        f"<p>Your question appears to involve {html.escape(categories)}, which is outside the scope of physiotherapy advice.</p>"
        "<p>A physiotherapist can help with movement, pain-limited activity, mobility, strength, balance, posture, rehabilitation, and safe self-management. However, medication choices, medication dosage, diagnosis confirmation, and surgery decisions should be discussed with a doctor, pharmacist, or appropriate medical specialist.</p>"
        "<p>If you also want physiotherapy-safe guidance for movement, posture, exercise, or activity modification, you can describe your body area, symptoms, duration, and what activities make it better or worse.</p>"
        f"{MANDATORY_DISCLAIMER}"
    )


def remove_existing_disclaimers(text: str) -> str:
    """
    Removes existing M Physio disclaimer paragraphs so we can append exactly one final disclaimer.
    """
    pattern = re.escape(MANDATORY_DISCLAIMER)
    text = re.sub(pattern, "", text)

    # Also remove approximate previous disclaimer blocks if generated slightly differently.
    text = re.sub(
        r"<p>\s*<strong>\s*M Physio Safety Disclaimer:.*?</strong>\s*</p>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    return text.strip()


def has_sources_section(text: str) -> bool:
    lowered = text.lower()
    return "<h4>sources used</h4>" in lowered or "sources used" in lowered


def ensure_starts_with_think(text: str) -> str:
    text = text.strip()

    if text.startswith("<think>"):
        return text

    think_start = text.find("<think>")
    if think_start != -1:
        return text[think_start:].strip()

    return (
        "<think>General physiotherapy safety guidance is provided with attention to red flags and scope limits.</think>"
        + text
    )


def ensure_final_answer_compliance(
    assistant_response: str,
    citations_html: str = "",
) -> str:
    """
    Ensures:
    - starts with <think>
    - has citations if available
    - ends with exact mandatory disclaimer
    """
    text = normalize_assistant_response(assistant_response)
    text = ensure_starts_with_think(text)

    text = remove_existing_disclaimers(text)

    if citations_html and not has_sources_section(text):
        text = text + citations_html

    text = text.strip() + MANDATORY_DISCLAIMER

    return text.strip()


# ==========================================
# 5. Message Helpers for Vision Chat Template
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
    Extract readable text from a message for printing history and building retrieval query.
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


def build_current_prompt(patient_query: str, rag_bundle: Dict):
    """
    Builds the final prompt with:
    - M Physio system instruction
    - RAG safety info
    - retrieved context
    - source list
    - response rules
    """
    route = rag_bundle.get("route")
    context = rag_bundle.get("context") or ""
    citations_html = rag_bundle.get("citations_html") or ""
    safety = rag_bundle.get("safety") or {}
    retrieval_query = rag_bundle.get("retrieval_query") or patient_query

    if not context:
        context = (
            "No approved RAG context was retrieved for this query. "
            "Do not guess specific protocols. Give safe general physiotherapy guidance only, "
            "and recommend in-person assessment when details are insufficient."
        )

    if not citations_html:
        citations_html = "<h4>Sources Used</h4><ul><li>No specific RAG source was retrieved for this response.</li></ul>"

    return (
        "CLINICAL ASSISTANT INSTRUCTIONS:\n"
        f"{SYSTEM_INSTRUCTION_STR}\n\n"

        "RAG MODE:\n"
        f"Route: {route}\n"
        f"Retrieval query used: {retrieval_query}\n"
        f"Safety detection result: {safety}\n\n"

        "RETRIEVED RAG CONTEXT:\n"
        "Use the following retrieved context as the primary clinical knowledge source. "
        "Do not invent facts beyond this context and the patient's stated information.\n\n"
        f"{context}\n\n"

        "SOURCE LIST TO INCLUDE BEFORE THE FINAL DISCLAIMER:\n"
        f"{citations_html}\n\n"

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
        "ibuprofen dose",
        "paracetamol dose",
        "painkiller dose",
        "naproxen dose",
        "take ibuprofen",
        "take paracetamol",
        "take painkiller",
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
# 6. Streaming Helpers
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

    Returns full generated text for validation/post-processing.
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

        if think_start == -1:
            continue

        thinking_started = True

        think_content_start = think_start + len("<think>")
        think_end = visible_buffer.find("</think>", think_content_start)

        if think_end == -1 and not final_started:
            think_content = visible_buffer[think_content_start:]
            new_think_text = think_content[displayed_think_len:]

            if new_think_text:
                print(new_think_text, end="", flush=True)
                displayed_think_len = len(think_content)

            continue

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
# 7. Generation Function
# ==========================================

def generate_llm_response(patient_query: str, rag_bundle: Dict, conversation_history: List[Dict]) -> str:
    generation_messages = trim_conversation_history(conversation_history.copy())

    current_prompt = build_current_prompt(
        patient_query=patient_query,
        rag_bundle=rag_bundle,
    )

    generation_messages.append(
        make_text_message("user", current_prompt)
    )

    generation_messages = normalize_vlm_messages(generation_messages)
    validate_vlm_messages(generation_messages)

    device = get_model_device(model)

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

    input_token_count = input_ids.shape[-1]

    if input_token_count > MAX_SEQ_LENGTH:
        print(
            f"\n[Warning: Prompt token count {input_token_count} exceeds MAX_SEQ_LENGTH={MAX_SEQ_LENGTH}. "
            f"Reduce RAG_TOP_K/RAG_MAX_CONTEXT_CHARS or increase MAX_SEQ_LENGTH.]\n"
        )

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

    assistant_response = ensure_final_answer_compliance(
        assistant_response=assistant_response,
        citations_html=rag_bundle.get("citations_html", ""),
    )

    return assistant_response


def answer_patient_query(patient_query: str, conversation_history: List[Dict]) -> str:
    rag_bundle = build_rag_bundle(
        patient_query=patient_query,
        conversation_history=conversation_history,
    )

    print_rag_debug(rag_bundle)

    route = rag_bundle.get("route")

    if route == "urgent_red_flag":
        response = build_urgent_red_flag_response(rag_bundle.get("safety", {}))
        print("\nAssistant response: ", end="", flush=True)
        print(response)
        return response

    if route == "out_of_scope":
        response = build_out_of_scope_response(rag_bundle.get("safety", {}))
        print("\nAssistant response: ", end="", flush=True)
        print(response)
        return response

    response = generate_llm_response(
        patient_query=patient_query,
        rag_bundle=rag_bundle,
        conversation_history=conversation_history,
    )

    return response


# ==========================================
# 8. Conversation State
# ==========================================

conversation_history = []


# ==========================================
# 9. Interactive Terminal Loop
# ==========================================

print("\n" + "=" * 60)
print("  M Physio RAG Assistant CLI")
print("  Type 'exit' or 'quit' to end the session.")
print("  Type 'reset' to clear session context.")
print("  Type 'history' to view current session context.")
print("  Type 'rag on' or 'rag off' to enable/disable RAG.")
print("  Type 'debug on' or 'debug off' to show/hide RAG debug info.")
print("=" * 60 + "\n")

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
            content = content[:700] + "..." if len(content) > 700 else content

            print(f"[{index}] {role.upper()}:\n{content}\n")

        continue

    if patient_query.lower() == "rag on":
        RAG_ENABLED = True
        print("RAG enabled.")
        continue

    if patient_query.lower() == "rag off":
        RAG_ENABLED = False
        print("RAG disabled.")
        continue

    if patient_query.lower() == "debug on":
        SHOW_RAG_DEBUG = True
        print("RAG debug enabled.")
        continue

    if patient_query.lower() == "debug off":
        SHOW_RAG_DEBUG = False
        print("RAG debug disabled.")
        continue

    if not patient_query:
        continue

    try:
        assistant_response = answer_patient_query(
            patient_query=patient_query,
            conversation_history=conversation_history,
        )

        normalized_response = ensure_final_answer_compliance(
            assistant_response=assistant_response,
            citations_html="",
        )

        if normalized_response != assistant_response and PRINT_POSTPROCESSED_IF_CHANGED:
            print("\n[Post-processed final response used for history/API:]")
            print(normalized_response)

        assistant_response = normalized_response

        conversation_history.append(
            make_text_message("user", patient_query)
        )

        if is_safe_to_store_assistant_response(assistant_response):
            conversation_history.append(
                make_text_message("assistant", assistant_response)
            )
        else:
            print("\n[Debug: Assistant response was not saved to history because it was incomplete or unsafe.]")

        conversation_history = trim_conversation_history(conversation_history)

    except Exception as exc:
        print(f"\n[Error] {type(exc).__name__}: {exc}")
