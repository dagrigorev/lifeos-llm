
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
LifeOS fine-tuning pipeline:
1. Loads JSONL dataset with "messages"
2. Fine-tunes Qwen2.5-1.5B with Unsloth + QLoRA
3. Merges LoRA adapters into an FP16 HF model
4. Builds llama.cpp with CUDA/HIP/CPU backend (or reuses existing build)
5. Converts merged HF model to GGUF (FP16)
6. Quantizes to q4_K_M (or another GGUF quant)
7. Runs smoke test + optional validation with Jaccard similarity and latency
'''

import argparse
import gc
import inspect
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# IMPORTANT: Unsloth must be imported before transformers / trl / peft
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import torch
from datasets import Dataset
from trl import SFTTrainer
from transformers import AutoTokenizer, TrainingArguments

DEFAULT_GRAMMAR = r'''
root ::= "{" ws
         "\"explanationText\"" ws ":" ws string ws "," ws
         "\"referencedFactors\"" ws ":" ws string_array ws "," ws
         "\"confidenceHint\"" ws ":" ws number ws "," ws
         "\"modelNotes\"" ws ":" ws nullable_string
         ws "}"

string_array ::= "[" ws (string (ws "," ws string)*)? ws "]"
nullable_string ::= "null" | string
string ::= "\"" chars "\""
chars ::= "" | char chars
char ::= unescaped | escaped
unescaped ::= [^"\\\x00-\x1F]
escaped ::= "\\" (["\\/bfnrt] | ("u" hex hex hex hex))
hex ::= [0-9a-fA-F]
number ::= "-"? int frac?
int ::= "0" | [1-9] [0-9]*
frac ::= "." [0-9]+
ws ::= [ \t\n\r]*
'''.strip() + "\n"


LIFEOS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "explanationText": {"type": "string"},
        "referencedFactors": {
            "type": "array",
            "items": {"type": "string"},
        },
        "confidenceHint": {"type": "number"},
        "modelNotes": {
            "anyOf": [
                {"type": "string"},
                {"type": "null"},
            ]
        },
    },
    "required": [
        "explanationText",
        "referencedFactors",
        "confidenceHint",
        "modelNotes",
    ],
    "additionalProperties": False,
}



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LifeOS Fine-tuning Pipeline v2 (fixed)")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--base_model",
        type=str,
        default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
        help="4-bit training checkpoint for Unsloth / QLoRA.",
    )
    parser.add_argument(
        "--merge_base_model",
        type=str,
        default=None,
        help="Optional full-precision base model used only for PEFT fallback merge. "
             "If omitted, derived from --base_model by stripping '-bnb-4bit'.",
    )
    parser.add_argument("--output_dir", type=str, default="./lifeos_output")
    parser.add_argument("--gpu_backend", type=str, default="auto", choices=["auto", "cuda", "hip", "cpu"])
    parser.add_argument("--quant_type", type=str, default="q4_K_M")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--eval_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llama_cpp_dir", type=str, default=None)
    parser.add_argument("--force_llama_build", action="store_true", default=False)
    parser.add_argument("--skip_llama_build", action="store_true", default=False)
    parser.add_argument("--test_after", action="store_true", default=False)
    parser.add_argument("--max_eval_samples", type=int, default=50)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    print("  $", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            check=True,
            text=True,
            capture_output=True,
        )
        if result.stdout.strip():
            print(result.stdout.strip())
        if result.stderr.strip():
            print(result.stderr.strip())
        return result
    except subprocess.CalledProcessError as exc:
        stdout = exc.stdout.strip() if exc.stdout else ""
        stderr = exc.stderr.strip() if exc.stderr else ""
        message = [
            f"Command failed with exit code {exc.returncode}: {' '.join(cmd)}",
        ]
        if cwd:
            message.append(f"cwd: {cwd}")
        if stdout:
            message.append(f"stdout:\n{stdout}")
        if stderr:
            message.append(f"stderr:\n{stderr}")
        raise RuntimeError("\n".join(message)) from exc


def normalize_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, (int, float, bool)):
        return str(content)
    if isinstance(content, dict):
        for key in ("text", "content", "value", "input_text"):
            value = content.get(key)
            if isinstance(value, str):
                return value.strip()
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            normalized = normalize_content(item)
            if normalized:
                parts.append(normalized)
        return "\n".join(parts).strip()
    return str(content).strip()


def normalize_role(role: Any) -> Optional[str]:
    if not isinstance(role, str):
        return None
    role = role.strip().lower()
    aliases = {
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "human": "user",
        "bot": "assistant",
        "model": "assistant",
    }
    return aliases.get(role)


def normalize_messages(record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None

    clean_messages: List[Dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            return None
        role = normalize_role(msg.get("role"))
        content = normalize_content(msg.get("content"))
        if role is None:
            return None
        if content == "":
            continue
        clean_messages.append({"role": role, "content": content})

    if not clean_messages:
        return None

    has_user = any(m["role"] == "user" for m in clean_messages)
    has_assistant = any(m["role"] == "assistant" for m in clean_messages)
    if not has_user or not has_assistant:
        return None

    return clean_messages


def extract_prompt_and_reference(messages: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], Optional[str]]:
    last_assistant_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx]["role"] == "assistant":
            last_assistant_idx = idx
            break

    if last_assistant_idx is None:
        return messages, None

    prompt_messages = messages[:last_assistant_idx]
    reference = messages[last_assistant_idx]["content"]
    return prompt_messages, reference


def try_parse_json(text: Any) -> Optional[Any]:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except Exception:
        return None


def get_last_user_payload(prompt_messages: List[Dict[str, str]]) -> Dict[str, Any]:
    for msg in reversed(prompt_messages):
        if msg.get("role") != "user":
            continue
        parsed = try_parse_json(msg.get("content"))
        if isinstance(parsed, dict):
            return parsed
    return {}


def clamp_int(value: float, lower: int = 0, upper: int = 100) -> int:
    return max(lower, min(upper, int(round(value))))


def derive_confidence_hint(user_payload: Dict[str, Any]) -> int:
    score = user_payload.get("scoreBreakdown")
    rank = user_payload.get("rank")
    if not isinstance(score, dict):
        return 70

    goal = float(score.get("GoalImpact", 0.0) or 0.0)
    urgency = float(score.get("Urgency", 0.0) or 0.0)
    energy = float(score.get("EnergyMatch", 0.0) or 0.0)
    completion = float(score.get("CompletionBias", 0.0) or 0.0)
    friction = float(score.get("FrictionPenalty", 0.0) or 0.0)

    rank_bonus_map = {1: 8.0, 2: 5.0, 3: 2.0}
    rank_bonus = rank_bonus_map.get(rank, 0.0) if isinstance(rank, int) else 0.0

    confidence = (
        52.0
        + goal * 18.0
        + urgency * 10.0
        + energy * 9.0
        + completion * 6.0
        - friction * 10.0
        + rank_bonus
    )
    return clamp_int(confidence, 35, 99)


def derive_model_notes(user_payload: Dict[str, Any]) -> Optional[str]:
    life_state = user_payload.get("lifeStateSnapshot")
    if not isinstance(life_state, dict):
        return None

    energy = life_state.get("energy")
    stress = life_state.get("stress")
    focus = life_state.get("focus")

    try:
        energy = int(energy) if energy is not None else None
        stress = int(stress) if stress is not None else None
        focus = int(focus) if focus is not None else None
    except Exception:
        return None

    if focus is not None and focus >= 8:
        return "Высокий фокус поддерживает качественное выполнение задачи."
    if energy is not None and energy >= 70 and (stress is None or stress <= 45):
        return "Текущее состояние достаточно ресурсное для уверенного выполнения."
    if stress is not None and stress >= 65:
        return "Стресс повышен, поэтому задачу лучше делать коротким и управляемым блоком."
    if energy is not None and energy <= 40:
        return "Энергии немного, поэтому полезно держать задачу в умеренном объёме."
    return None


def canonicalize_reference_target(prompt_messages: List[Dict[str, str]], assistant_content: str) -> Dict[str, Any]:
    parsed = try_parse_json(assistant_content)
    if isinstance(parsed, dict):
        referenced_factors = parsed.get("referencedFactors")
        if not isinstance(referenced_factors, list):
            referenced_factors = []
        normalized = {
            "explanationText": str(parsed.get("explanationText", "")).strip(),
            "referencedFactors": [str(v).strip() for v in referenced_factors if str(v).strip()],
            "confidenceHint": clamp_int(float(parsed.get("confidenceHint", 70) or 70), 0, 100),
            "modelNotes": None if parsed.get("modelNotes") is None else str(parsed.get("modelNotes")).strip(),
        }
        if normalized["explanationText"]:
            return normalized

    user_payload = get_last_user_payload(prompt_messages)
    reason_codes = user_payload.get("reasonCodes")
    if not isinstance(reason_codes, list):
        reason_codes = []
    referenced_factors = [str(v).strip() for v in reason_codes if str(v).strip()]

    explanation = normalize_content(assistant_content)
    if not explanation:
        task_title = normalize_content(user_payload.get("taskTitle"))
        if task_title:
            explanation = f"Сегодня задача «{task_title}» выглядит оправданной по текущему состоянию."
        else:
            explanation = "Задача выглядит оправданной по текущему состоянию."

    return {
        "explanationText": explanation,
        "referencedFactors": referenced_factors,
        "confidenceHint": derive_confidence_hint(user_payload),
        "modelNotes": derive_model_notes(user_payload),
    }


def serialize_canonical_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_training_text(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        parts: List[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        return "\n".join(parts) + "\n"


def build_generation_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        parts: List[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)


def resolve_merge_base_model_name(base_model_name: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if base_model_name.endswith("-bnb-4bit"):
        return base_model_name[:-len("-bnb-4bit")]
    return base_model_name


def load_and_validate_dataset(dataset_path: Path, tokenizer: Any, eval_fraction: float, seed: int) -> Tuple[Dataset, Dataset]:
    print(f"\n[1/6] Loading dataset from {dataset_path}...")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    normalized_rows: List[Dict[str, Any]] = []
    skipped = 0
    converted_targets = 0
    passthrough_json_targets = 0

    with dataset_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"  - Warning: line {line_num} is not valid JSON, skipping")
                skipped += 1
                continue

            if not isinstance(record, dict):
                print(f"  - Warning: line {line_num} is not an object, skipping")
                skipped += 1
                continue

            messages = normalize_messages(record)
            if not messages:
                print(f"  - Warning: line {line_num} has invalid or incomplete messages, skipping")
                skipped += 1
                continue

            prompt_messages, reference_assistant = extract_prompt_and_reference(messages)
            if not prompt_messages or reference_assistant is None:
                print(f"  - Warning: line {line_num} has no usable prompt/assistant pair, skipping")
                skipped += 1
                continue

            parsed_reference = try_parse_json(reference_assistant)
            canonical_target = canonicalize_reference_target(prompt_messages, reference_assistant)
            canonical_target_json = serialize_canonical_json(canonical_target)

            if isinstance(parsed_reference, dict):
                passthrough_json_targets += 1
            else:
                converted_targets += 1

            canonical_messages = [dict(msg) for msg in prompt_messages]
            canonical_messages.append({"role": "assistant", "content": canonical_target_json})

            training_text = build_training_text(tokenizer, canonical_messages)
            generation_prompt = build_generation_prompt(tokenizer, prompt_messages)

            normalized_rows.append(
                {
                    "text": training_text,
                    "messages_json": json.dumps(canonical_messages, ensure_ascii=False),
                    "prompt_json": json.dumps(prompt_messages, ensure_ascii=False),
                    "prompt_text": generation_prompt,
                    "reference_assistant": canonical_target_json,
                    "reference_plaintext": reference_assistant,
                    "line_num": line_num,
                }
            )

    if not normalized_rows:
        raise ValueError(f"No valid records found in {dataset_path}")

    dataset = Dataset.from_list(normalized_rows)

    if len(dataset) == 1:
        train_dataset = dataset
        eval_dataset = Dataset.from_list([])
    else:
        eval_size = max(1, int(round(len(dataset) * eval_fraction)))
        eval_size = min(eval_size, len(dataset) - 1)
        split = dataset.train_test_split(test_size=eval_size, seed=seed, shuffle=True)
        train_dataset = split["train"]
        eval_dataset = split["test"]

    print(f"  - Loaded {len(train_dataset)} training examples, {len(eval_dataset)} validation examples")
    print(f"  - Skipped {skipped} invalid lines")
    print(f"  - Canonical JSON targets reused: {passthrough_json_targets}")
    print(f"  - Plain-text assistant targets converted to JSON: {converted_targets}")
    return train_dataset, eval_dataset


def load_base_model(base_model: str, max_seq_length: int) -> Tuple[Any, Any]:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def build_training_arguments(args: argparse.Namespace, output_dir_lora: Path, has_eval: bool) -> TrainingArguments:
    training_sig = inspect.signature(TrainingArguments.__init__)
    supported = set(training_sig.parameters.keys())

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir_lora),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_steps": min(10, max(1, args.max_steps // 10)),
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "logging_steps": 10,
        "save_steps": 50,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": args.seed,
    }

    bf16 = bool(torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
    fp16 = not bf16
    if "bf16" in supported:
        kwargs["bf16"] = bf16
    if "fp16" in supported:
        kwargs["fp16"] = fp16

    eval_strategy_key = None
    if "eval_strategy" in supported:
        eval_strategy_key = "eval_strategy"
    elif "evaluation_strategy" in supported:
        eval_strategy_key = "evaluation_strategy"

    if has_eval and eval_strategy_key is not None:
        kwargs[eval_strategy_key] = "steps"
        if "eval_steps" in supported:
            kwargs["eval_steps"] = 50
    elif eval_strategy_key is not None:
        kwargs[eval_strategy_key] = "no"

    save_strategy_key = None
    if "save_strategy" in supported:
        save_strategy_key = "save_strategy"
    elif "save_steps" not in supported and "save_strategy" in supported:
        save_strategy_key = "save_strategy"
    if save_strategy_key is not None:
        kwargs[save_strategy_key] = "steps"

    filtered = {k: v for k, v in kwargs.items() if k in supported and v is not None}
    return TrainingArguments(**filtered)


def build_sft_trainer(model: Any, tokenizer: Any, train_dataset: Dataset, eval_dataset: Dataset, training_args: TrainingArguments, max_seq_length: int) -> SFTTrainer:
    trainer_sig = inspect.signature(SFTTrainer.__init__)
    supported = set(trainer_sig.parameters.keys())

    kwargs: Dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset if len(eval_dataset) > 0 else None,
        "args": training_args,
    }

    if "tokenizer" in supported:
        kwargs["tokenizer"] = tokenizer
    elif "processing_class" in supported:
        kwargs["processing_class"] = tokenizer

    if "max_seq_length" in supported:
        kwargs["max_seq_length"] = max_seq_length
    if "dataset_text_field" in supported:
        kwargs["dataset_text_field"] = "text"
    if "packing" in supported:
        kwargs["packing"] = False

    filtered = {k: v for k, v in kwargs.items() if k in supported and v is not None}
    return SFTTrainer(**filtered)


def train_model(args: argparse.Namespace, train_dataset: Dataset, eval_dataset: Dataset) -> Tuple[Any, Any, Path]:
    print(f"\n[2/6] Loading base model: {args.base_model}")
    model, tokenizer = load_base_model(args.base_model, args.max_seq_length)

    print("  - Applying QLoRA...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    output_dir_lora = Path(args.output_dir) / "lora_adapters"
    ensure_dir(output_dir_lora)

    training_args = build_training_arguments(args, output_dir_lora, has_eval=len(eval_dataset) > 0)
    trainer = build_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        training_args=training_args,
        max_seq_length=args.max_seq_length,
    )

    print("  - Starting training...")
    trainer.train()

    print("  - Saving LoRA adapters...")
    model.save_pretrained(str(output_dir_lora))
    tokenizer.save_pretrained(str(output_dir_lora))
    if not output_dir_lora.exists():
        raise RuntimeError(f"LoRA directory was not created: {output_dir_lora}")

    return model, tokenizer, output_dir_lora


def merged_model_looks_valid(merged_path: Path) -> bool:
    if not merged_path.exists():
        return False
    config_exists = (merged_path / "config.json").exists()
    weight_exists = any(merged_path.glob("*.safetensors")) or any(merged_path.glob("pytorch_model*.bin"))
    tokenizer_exists = (merged_path / "tokenizer.json").exists() or (merged_path / "tokenizer.model").exists()
    return config_exists and weight_exists and tokenizer_exists


def safe_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def merge_model_to_fp16(
    args: argparse.Namespace,
    trained_model: Any,
    tokenizer: Any,
    lora_path: Path,
) -> Path:
    print(f"\n[3/6] Merging LoRA adapters into FP16 model...")
    merged_path = Path(args.output_dir) / "merged_model"
    safe_empty_dir(merged_path)

    used_unsloth = False
    if hasattr(trained_model, "save_pretrained_merged"):
        try:
            print("  - Trying Unsloth save_pretrained_merged(..., save_method='merged_16bit')")
            trained_model.save_pretrained_merged(str(merged_path), tokenizer, save_method="merged_16bit")
            used_unsloth = merged_model_looks_valid(merged_path)
            if not used_unsloth:
                print("  - Warning: Unsloth merge finished but expected files were not found; falling back to PEFT merge")
        except Exception as exc:
            print(f"  - Warning: Unsloth merged save failed: {exc}")
            safe_empty_dir(merged_path)

    if not used_unsloth:
        print("  - Running PEFT fallback merge...")
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merge_base = resolve_merge_base_model_name(args.base_model, args.merge_base_model)
        print(f"  - Base model for fallback merge: {merge_base}")

        base_model = AutoModelForCausalLM.from_pretrained(
            merge_base,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        base_tokenizer = AutoTokenizer.from_pretrained(merge_base)

        peft_model = PeftModel.from_pretrained(base_model, str(lora_path))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(merged_path), safe_serialization=True)
        base_tokenizer.save_pretrained(str(merged_path))

        del base_model
        del peft_model
        del merged

    if not merged_model_looks_valid(merged_path):
        raise RuntimeError(f"Merged model is missing expected files in {merged_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"  - Merged FP16 model saved to: {merged_path}")
    return merged_path


def detect_llama_backend(args: argparse.Namespace) -> str:
    if args.gpu_backend != "auto":
        return args.gpu_backend
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.version, "hip", None):
        return "hip"
    return "cpu"


def get_llama_cpp_dir(args: argparse.Namespace) -> Path:
    if args.llama_cpp_dir:
        return Path(args.llama_cpp_dir).resolve()
    return (Path(args.output_dir) / "llama.cpp").resolve()


def find_convert_script(llama_cpp_dir: Path) -> Optional[Path]:
    candidates = [
        llama_cpp_dir / "convert_hf_to_gguf.py",
        llama_cpp_dir / "convert-hf-to-gguf.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def find_quantize_binary(llama_cpp_dir: Path) -> Optional[Path]:
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "llama-quantize",
        llama_cpp_dir / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "quantize",
        llama_cpp_dir / "build" / "quantize",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def ensure_llama_cpp(args: argparse.Namespace) -> Tuple[Path, Path]:
    llama_cpp_dir = get_llama_cpp_dir(args)
    backend = detect_llama_backend(args)

    print(f"\n[4/6] Preparing llama.cpp in {llama_cpp_dir}...")
    if not llama_cpp_dir.exists():
        print("  - Cloning llama.cpp...")
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_cpp_dir)])

    convert_script = find_convert_script(llama_cpp_dir)
    if convert_script is None:
        raise RuntimeError(f"convert_hf_to_gguf.py not found in {llama_cpp_dir}")

    quantize_bin = find_quantize_binary(llama_cpp_dir)
    if quantize_bin and not args.force_llama_build:
        print(f"  - Reusing existing quantize binary: {quantize_bin}")
        return convert_script, quantize_bin

    if args.skip_llama_build:
        raise RuntimeError("llama.cpp build was skipped, but no quantize binary was found.")

    build_dir = llama_cpp_dir / "build"
    ensure_dir(build_dir)

    cmake_cmd = ["cmake", "-S", str(llama_cpp_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    if backend == "cuda":
        cmake_cmd.append("-DGGML_CUDA=ON")
    elif backend == "hip":
        cmake_cmd.append("-DGGML_HIP=ON")

    print(f"  - Building llama.cpp backend: {backend}")
    run_cmd(cmake_cmd)
    run_cmd(["cmake", "--build", str(build_dir), "--config", "Release", "-j", "4"])

    quantize_bin = find_quantize_binary(llama_cpp_dir)
    if quantize_bin is None:
        raise RuntimeError("llama.cpp build completed, but quantize binary was not found.")
    return convert_script, quantize_bin


def convert_and_quantize(args: argparse.Namespace, merged_path: Path, convert_script: Path, quantize_bin: Path) -> Path:
    models_dir = Path(args.output_dir) / "models"
    ensure_dir(models_dir)

    print(f"\n[5/6] Converting merged model to GGUF (FP16)...")
    gguf_fp16 = models_dir / "model-fp16.gguf"
    run_cmd(
        [
            sys.executable,
            str(convert_script),
            str(merged_path),
            "--outfile",
            str(gguf_fp16),
            "--outtype",
            "f16",
        ]
    )

    if not gguf_fp16.exists():
        raise RuntimeError(f"GGUF FP16 file was not created: {gguf_fp16}")

    print(f"  - FP16 GGUF saved to {gguf_fp16}")

    print(f"\n[6/6] Quantizing GGUF to {args.quant_type}...")
    gguf_quant = models_dir / f"model-{args.quant_type}.gguf"
    run_cmd([str(quantize_bin), str(gguf_fp16), str(gguf_quant), args.quant_type])

    if not gguf_quant.exists():
        raise RuntimeError(f"Quantized GGUF file was not created: {gguf_quant}")

    print(f"  - Quantized model saved to {gguf_quant}")
    return gguf_quant


def ensure_grammar_file(output_dir: Path) -> Path:
    grammar_path = output_dir / "lifeos_grammar.gbnf"
    grammar_path.write_text(DEFAULT_GRAMMAR, encoding="utf-8")
    return grammar_path


def load_llama_with_grammar(model_path: Path, grammar_path: Path):
    from llama_cpp import Llama

    grammar = None
    grammar_load_error = None
    try:
        from llama_cpp import LlamaGrammar
        grammar = LlamaGrammar.from_file(str(grammar_path))
    except Exception as exc:
        grammar_load_error = exc

    n_gpu_layers = -1 if torch.cuda.is_available() else 0

    llm = Llama(
        model_path=str(model_path),
        n_ctx=2048,
        n_gpu_layers=n_gpu_layers,
        temperature=0.0,
        verbose=False,
        chat_format="chatml",
    )
    return llm, grammar, grammar_load_error


def generate_structured_json(llm, messages: List[Dict[str, str]], grammar, max_tokens: int = 256) -> str:
    response_format = {
        "type": "json_object",
        "schema": LIFEOS_JSON_SCHEMA,
    }

    # Preferred path: chat completion + JSON schema mode
    if hasattr(llm, "create_chat_completion"):
        kwargs = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "response_format": response_format,
        }
        if grammar is not None:
            kwargs["grammar"] = grammar
        response = llm.create_chat_completion(**kwargs)
        choice = response["choices"][0]
        message = choice.get("message", {})
        content = message.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text_part = item.get("text")
                    if isinstance(text_part, str):
                        parts.append(text_part)
            content = "".join(parts)
        return str(content).strip()

    # Fallback path: raw completion with grammar passed per request.
    prompt_parts = []
    for msg in messages:
        prompt_parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")
    prompt = "\n".join(prompt_parts)

    kwargs = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stop": ["<|im_end|>", "</s>"],
        "echo": False,
        "temperature": 0.0,
    }
    if grammar is not None:
        kwargs["grammar"] = grammar

    response = llm(**kwargs)
    return response["choices"][0]["text"].strip()


def normalize_factor_set(values: Any) -> set:
    if not isinstance(values, list):
        return set()
    return {str(v).strip().lower() for v in values if str(v).strip()}


def smoke_test(model_path: Path, grammar_path: Path) -> None:
    print("\n[Smoke test] Running 1 prompt against the quantized model...")
    llm, grammar, grammar_load_error = load_llama_with_grammar(model_path, grammar_path)
    if grammar_load_error is not None:
        print(f"  - Warning: grammar could not be loaded; continuing with JSON schema mode only: {grammar_load_error}")

    messages = [
        {"role": "system", "content": "Ты — ассистент LifeOS. Отвечай только JSON по заданной схеме."},
        {
            "role": "user",
            "content": "Задача: Утренняя прогулка. Причины высокого приоритета: GoalHigh, EnergyMatch, LowFriction. "
                       "Верни explanationText, referencedFactors, confidenceHint, modelNotes."
        },
    ]
    start = time.time()
    text = generate_structured_json(llm, messages, grammar=grammar, max_tokens=256)
    latency_ms = (time.time() - start) * 1000.0
    print(f"  - Smoke latency: {latency_ms:.2f} ms")
    print(f"  - Smoke output: {text}")


def test_model(args: argparse.Namespace, model_path: Path, eval_dataset: Dataset, grammar_path: Path) -> Dict[str, Any]:
    print(f"\n[Validation] Testing model: {model_path}")
    if len(eval_dataset) == 0:
        print("  - Validation split is empty; skipping evaluation.")
        return {}

    llm, grammar, grammar_load_error = load_llama_with_grammar(model_path, grammar_path)
    if grammar_load_error is not None:
        print(f"  - Warning: grammar could not be loaded; continuing with JSON schema mode only: {grammar_load_error}")

    predictions = []
    references = []
    latencies = []
    parse_errors = 0

    sample_count = min(args.max_eval_samples, len(eval_dataset))
    subset = eval_dataset.select(range(sample_count))

    for example in subset:
        prompt_json = example.get("prompt_json")
        reference_assistant = example.get("reference_assistant")

        if not prompt_json or not reference_assistant:
            continue

        try:
            prompt_messages = json.loads(prompt_json)
            if not isinstance(prompt_messages, list):
                raise ValueError("prompt_json is not a list")
        except Exception as exc:
            parse_errors += 1
            if parse_errors <= 5:
                print(f"  - Prompt decode error #{parse_errors}: {exc}")
            continue

        start = time.time()
        pred_text = generate_structured_json(
            llm,
            prompt_messages,
            grammar=grammar,
            max_tokens=384,
        )
        latencies.append((time.time() - start) * 1000.0)

        try:
            pred_json = json.loads(pred_text)
            ref_json = json.loads(reference_assistant)
        except Exception:
            parse_errors += 1
            if parse_errors <= 5:
                print(f"  - Parse error #{parse_errors}: {pred_text[:240]}")
            continue

        predictions.append(pred_json)
        references.append(ref_json)

    if not predictions:
        print("  - No valid JSON predictions were produced.")
        return {}

    jaccard_scores: List[float] = []
    exact_factor_match = 0
    for pred, ref in zip(predictions, references):
        p_set = normalize_factor_set(pred.get("referencedFactors", []))
        r_set = normalize_factor_set(ref.get("referencedFactors", []))
        if p_set == r_set:
            exact_factor_match += 1
        if not p_set and not r_set:
            jaccard_scores.append(1.0)
        else:
            union = p_set | r_set
            inter = p_set & r_set
            jaccard_scores.append(len(inter) / len(union) if union else 1.0)

    report = {
        "jaccard_similarity": sum(jaccard_scores) / len(jaccard_scores),
        "exact_factor_match_rate": exact_factor_match / len(predictions),
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "total_samples": len(predictions),
        "parse_errors": parse_errors,
    }

    reports_dir = Path(args.output_dir) / "reports"
    ensure_dir(reports_dir)
    report_path = reports_dir / "test_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  - Jaccard Similarity: {report['jaccard_similarity']:.4f}")
    print(f"  - Exact factor match: {report['exact_factor_match_rate']:.4f}")
    print(f"  - Avg Latency: {report['avg_latency_ms']:.2f} ms" if report["avg_latency_ms"] is not None else "  - Avg Latency: n/a")
    print(f"  - Total valid samples: {report['total_samples']}")
    print(f"  - Parse errors: {report['parse_errors']}")
    print(f"  - Report saved to {report_path}")
    return report


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)
    ensure_dir(output_dir / "models")
    ensure_dir(output_dir / "reports")

    print("\n" + "=" * 72)
    print("LifeOS Fine-tuning Pipeline Starting")
    print("=" * 72)

    print("\n[0/6] Loading tokenizer for dataset normalization...")
    tokenizer_for_dataset = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer_for_dataset.pad_token is None:
        tokenizer_for_dataset.pad_token = tokenizer_for_dataset.eos_token
    train_dataset, eval_dataset = load_and_validate_dataset(
        Path(args.dataset_path).resolve(),
        tokenizer_for_dataset,
        args.eval_fraction,
        args.seed,
    )

    del tokenizer_for_dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    model, tokenizer, lora_dir = train_model(args, train_dataset, eval_dataset)
    merged_path = merge_model_to_fp16(args, model, tokenizer, lora_dir)

    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    convert_script, quantize_bin = ensure_llama_cpp(args)
    gguf_path = convert_and_quantize(args, merged_path, convert_script, quantize_bin)

    grammar_path = ensure_grammar_file(output_dir)
    smoke_test(gguf_path, grammar_path)

    if args.test_after:
        test_model(args, gguf_path, eval_dataset, grammar_path)

    print("\n" + "=" * 72)
    print(f"Pipeline completed. Final model: {gguf_path}")
    print(f"Grammar file: {grammar_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
