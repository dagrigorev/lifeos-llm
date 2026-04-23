#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LifeOS telemetry fine-tuning pipeline (memory-safer).

What it does:
1. Reads persona-root telemetry datasets:
   - manifest.json
   - people/persona_*.json
2. Flattens records[] into a prepared JSONL on disk (streaming, not full RAM)
3. Loads the prepared JSONL via datasets.load_dataset("json")
4. Fine-tunes Qwen2.5-1.5B with Unsloth + QLoRA
5. Saves LoRA adapters
6. Optionally merges/export GGUF only when explicitly requested

Default behavior is intentionally safer:
- smaller defaults
- training only
- no automatic FP16 merge / GGUF export
"""

import argparse
import gc
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# IMPORTANT: Unsloth must be imported before transformers / trl / peft
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import torch
from datasets import load_dataset, Dataset
from trl import SFTTrainer
from transformers import AutoTokenizer, TrainingArguments

SYSTEM_PROMPTS = {
    "GenerateNextDeviceEvent": (
        "You are the telemetry synthesis model for the LifeOS simulator. "
        "Read the input contract and return only valid JSON matching the required schema. "
        "Generate exactly one realistic next device event. "
        "Respect observable sources, device capabilities, and time context. "
        "Do not invent hidden facts."
    ),
    "DecideNextAction": (
        "You are the behavioral engine for the LifeOS simulator. "
        "Read the full input contract and return only valid JSON matching the required schema. "
        "Prefer realistic human behavior over ideal behavior. "
        "Do not invent facts outside the payload."
    ),
}

TELEMETRY_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "event": {
            "type": "object",
            "properties": {
                "eventId": {"type": "string"},
                "userId": {"type": "string"},
                "deviceId": {"type": "string"},
                "source": {"type": "string"},
                "eventType": {"type": "string"},
                "occurredAtLocal": {"type": "string"},
                "timezone": {"type": "string"},
                "location": {"type": "object"},
                "payload": {"type": "object"},
            },
            "required": [
                "eventId", "userId", "deviceId", "source", "eventType",
                "occurredAtLocal", "timezone", "location", "payload"
            ],
            "additionalProperties": False,
        }
    },
    "required": ["event"],
    "additionalProperties": False,
}

BEHAVIOR_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "selectedAction": {"type": "object"},
        "alternativeActions": {"type": "array"},
        "simulatedFeedback": {"type": "object"},
    },
    "required": ["selectedAction", "alternativeActions", "simulatedFeedback"],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LifeOS telemetry fine-tuning pipeline (memory-safer)")
    parser.add_argument("--dataset_path", type=str, default=".")
    parser.add_argument("--dataset_format", type=str, default="auto", choices=["auto", "persona_root", "zip"])
    parser.add_argument("--output_dir", type=str, default="./lifeos_output")
    parser.add_argument("--prepared_dataset_out", type=str, default=None, help="Optional explicit path for flattened JSONL")
    parser.add_argument("--max_persona_files", type=int, default=0, help="0 = all")
    parser.add_argument("--base_model", type=str, default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
    parser.add_argument("--merge_base_model", type=str, default=None)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--max_steps", type=int, default=120)
    parser.add_argument("--eval_fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_after", action="store_true", default=False)
    parser.add_argument("--max_eval_samples", type=int, default=50)
    parser.add_argument("--export_merged", action="store_true", default=False)
    parser.add_argument("--export_gguf", action="store_true", default=False)
    parser.add_argument("--gpu_backend", type=str, default="auto", choices=["auto", "cuda", "hip", "cpu"])
    parser.add_argument("--quant_type", type=str, default="q4_K_M")
    parser.add_argument("--llama_cpp_dir", type=str, default=None)
    parser.add_argument("--force_llama_build", action="store_true", default=False)
    parser.add_argument("--skip_llama_build", action="store_true", default=False)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_dataset_root(dataset_path: Path, dataset_format: str) -> Tuple[Path, Optional[tempfile.TemporaryDirectory]]:
    temp_dir: Optional[tempfile.TemporaryDirectory] = None
    path = dataset_path.resolve()

    if dataset_format == "persona_root":
        return path, None

    if dataset_format == "zip" or (dataset_format == "auto" and path.is_file() and path.suffix.lower() == ".zip"):
        temp_dir = tempfile.TemporaryDirectory(prefix="lifeos_telemetry_")
        extract_root = Path(temp_dir.name)
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(extract_root)
        return extract_root, temp_dir

    if path.is_dir() and (path / "people").exists() and (path / "manifest.json").exists():
        return path, None

    raise ValueError(f"Unsupported dataset path for persona-root telemetry dataset: {path}")


def iter_persona_files(root: Path, max_persona_files: int = 0) -> Iterable[Path]:
    files = sorted((root / "people").glob("persona_*.json"))
    if max_persona_files > 0:
        files = files[:max_persona_files]
    for fp in files:
        yield fp


def build_manual_chatml(messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
    parts: List[str] = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts) + ("" if add_generation_prompt else "\n")


def make_user_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "requestId": record.get("requestId"),
        "mode": record.get("mode"),
    }
    if isinstance(record.get("context"), dict):
        payload["context"] = record["context"]
    else:
        # backward fallback
        for key in ("persona", "timeContext", "currentState", "environment", "openTasks", "lifeOsRecommendation", "recentHistory", "recentMetrics", "instructions"):
            if key in record:
                payload[key] = record[key]
    return payload


def detect_mode_from_record(record: Dict[str, Any]) -> str:
    mode = record.get("mode")
    if isinstance(mode, str) and mode.strip():
        return mode.strip()
    if isinstance(record.get("target"), dict) and "event" in record["target"]:
        return "GenerateNextDeviceEvent"
    return "DecideNextAction"


def canonical_target_for_record(record: Dict[str, Any], mode: str) -> Dict[str, Any]:
    target = record.get("target")
    if isinstance(target, dict):
        return target

    # Fallback path for older DecideNextAction datasets if target is absent
    if mode == "DecideNextAction":
        return {
            "selectedAction": {
                "actionType": "TakeBreak",
                "taskId": None,
                "durationMinutes": 15,
                "probability": 0.5,
                "rationale": "Fallback target because no explicit teacher target was provided."
            },
            "alternativeActions": [
                {
                    "actionType": "AdministrativeCleanup",
                    "taskId": None,
                    "durationMinutes": 20,
                    "probability": 0.3,
                    "rationale": "Fallback alternative."
                }
            ],
            "simulatedFeedback": {
                "wouldAcceptLifeOsRecommendation": False,
                "expectedSatisfaction": 0.4,
                "expectedDifficulty": 0.2,
                "comment": "Fallback target."
            }
        }

    raise ValueError("Telemetry record does not contain target.event")


def write_prepared_dataset(root: Path, out_path: Path, max_persona_files: int) -> Dict[str, Any]:
    ensure_dir(out_path.parent)

    total_records = 0
    persona_count = 0
    mode_counts: Dict[str, int] = {}

    with out_path.open("w", encoding="utf-8") as out:
        for persona_file in iter_persona_files(root, max_persona_files=max_persona_files):
            persona_count += 1
            try:
                container = json.loads(persona_file.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"  - Warning: failed to read {persona_file.name}: {exc}")
                continue

            records = container.get("records")
            if not isinstance(records, list):
                continue

            for record in records:
                if not isinstance(record, dict):
                    continue

                mode = detect_mode_from_record(record)
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
                system_prompt = SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["GenerateNextDeviceEvent"])
                user_payload = make_user_payload(record)
                target_payload = canonical_target_for_record(record, mode)

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
                    {"role": "assistant", "content": json.dumps(target_payload, ensure_ascii=False, separators=(",", ":"))},
                ]

                prompt_messages = messages[:2]

                row = {
                    "text": build_manual_chatml(messages, add_generation_prompt=False),
                    "messages_json": json.dumps(messages, ensure_ascii=False),
                    "prompt_json": json.dumps(prompt_messages, ensure_ascii=False),
                    "prompt_text": build_manual_chatml(prompt_messages, add_generation_prompt=True),
                    "reference_assistant": json.dumps(target_payload, ensure_ascii=False, separators=(",", ":")),
                    "request_id": record.get("requestId"),
                    "mode": mode,
                    "source": persona_file.name,
                    "persona_id": container.get("personId") or container.get("persona", {}).get("personId"),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_records += 1

                if total_records % 5000 == 0:
                    print(f"  - Prepared {total_records} records...")

    if total_records == 0:
        raise ValueError(f"No usable records were found in dataset root: {root}")

    return {
        "mode_counts": mode_counts,
        "records": total_records,
        "persona_files": persona_count,
        "prepared_path": str(out_path),
    }


def load_prepared_dataset(prepared_path: Path, eval_fraction: float, seed: int) -> Tuple[Dataset, Dataset]:
    dataset = load_dataset("json", data_files=str(prepared_path), split="train")
    if len(dataset) == 1:
        return dataset, Dataset.from_list([])
    eval_size = max(1, int(round(len(dataset) * eval_fraction)))
    eval_size = min(eval_size, len(dataset) - 1)
    split = dataset.train_test_split(test_size=eval_size, seed=seed, shuffle=True)
    return split["train"], split["test"]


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
    if eval_strategy_key is not None:
        kwargs[eval_strategy_key] = "steps" if has_eval else "no"
    if has_eval and "eval_steps" in supported:
        kwargs["eval_steps"] = 50

    save_strategy_key = None
    if "save_strategy" in supported:
        save_strategy_key = "save_strategy"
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
    print(f"\n[2/5] Loading base model: {args.base_model}")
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


def resolve_merge_base_model_name(base_model_name: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if base_model_name.endswith("-bnb-4bit"):
        return base_model_name[: -len("-bnb-4bit")]
    return base_model_name


def merge_model_to_fp16(args: argparse.Namespace, trained_model: Any, tokenizer: Any, lora_path: Path) -> Path:
    print(f"\n[3/5] Merging LoRA adapters into FP16 model...")
    merged_path = Path(args.output_dir) / "merged_model"
    safe_empty_dir(merged_path)

    if hasattr(trained_model, "save_pretrained_merged"):
        print("  - Trying Unsloth save_pretrained_merged(..., save_method='merged_16bit')")
        trained_model.save_pretrained_merged(str(merged_path), tokenizer, save_method="merged_16bit")
        if merged_model_looks_valid(merged_path):
            return merged_path
        print("  - Warning: Unsloth merged save did not produce expected files, falling back to PEFT merge")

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

    del base_model, peft_model, merged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    if not merged_model_looks_valid(merged_path):
        raise RuntimeError(f"Merged model is missing expected files in {merged_path}")
    return merged_path


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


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
    for candidate in (llama_cpp_dir / "convert_hf_to_gguf.py", llama_cpp_dir / "convert-hf-to-gguf.py"):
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
    for c in candidates:
        if c.exists():
            return c
    return None


def ensure_llama_cpp(args: argparse.Namespace) -> Tuple[Path, Path]:
    llama_cpp_dir = get_llama_cpp_dir(args)
    backend = detect_llama_backend(args)

    print(f"\n[4/5] Preparing llama.cpp in {llama_cpp_dir}...")
    if not llama_cpp_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_cpp_dir)])

    convert_script = find_convert_script(llama_cpp_dir)
    if convert_script is None:
        raise RuntimeError(f"convert_hf_to_gguf.py not found in {llama_cpp_dir}")

    quantize_bin = find_quantize_binary(llama_cpp_dir)
    if quantize_bin and not args.force_llama_build:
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

    run_cmd(cmake_cmd)
    run_cmd(["cmake", "--build", str(build_dir), "--config", "Release", "-j", "4"])

    quantize_bin = find_quantize_binary(llama_cpp_dir)
    if quantize_bin is None:
        raise RuntimeError("llama.cpp build completed, but quantize binary was not found.")
    return convert_script, quantize_bin


def convert_and_quantize(args: argparse.Namespace, merged_path: Path, convert_script: Path, quantize_bin: Path) -> Path:
    models_dir = Path(args.output_dir) / "models"
    ensure_dir(models_dir)

    gguf_fp16 = models_dir / "model-fp16.gguf"
    print(f"\n[5/5] Converting merged model to GGUF (FP16)...")
    run_cmd([sys.executable, str(convert_script), str(merged_path), "--outfile", str(gguf_fp16), "--outtype", "f16"])
    if not gguf_fp16.exists():
        raise RuntimeError(f"GGUF FP16 file was not created: {gguf_fp16}")

    gguf_quant = models_dir / f"model-{args.quant_type}.gguf"
    print(f"  - Quantizing GGUF to {args.quant_type}...")
    run_cmd([str(quantize_bin), str(gguf_fp16), str(gguf_quant), args.quant_type])
    if not gguf_quant.exists():
        raise RuntimeError(f"Quantized GGUF file was not created: {gguf_quant}")
    return gguf_quant


def save_schema(output_dir: Path, mode_counts: Dict[str, int]) -> Path:
    schema = TELEMETRY_OUTPUT_SCHEMA if "GenerateNextDeviceEvent" in mode_counts else BEHAVIOR_OUTPUT_SCHEMA
    path = output_dir / "active_output_schema.json"
    path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)
    ensure_dir(output_dir / "reports")
    ensure_dir(output_dir / "models")

    print("\n" + "=" * 72)
    print("LifeOS telemetry fine-tuning pipeline starting")
    print("=" * 72)

    dataset_root, temp_dir = resolve_dataset_root(Path(args.dataset_path), args.dataset_format)

    prepared_path = Path(args.prepared_dataset_out).resolve() if args.prepared_dataset_out else (output_dir / "prepared_sft.jsonl")
    print("\n[1/5] Preparing flattened dataset on disk...")
    summary = write_prepared_dataset(dataset_root, prepared_path, max_persona_files=args.max_persona_files)
    schema_path = save_schema(output_dir, summary["mode_counts"])
    print(f"  - Persona files: {summary['persona_files']}")
    print(f"  - Records: {summary['records']}")
    print(f"  - Modes: {json.dumps(summary['mode_counts'], ensure_ascii=False)}")
    print(f"  - Prepared dataset: {prepared_path}")
    print(f"  - Active schema: {schema_path}")

    print("  - Loading prepared dataset via datasets.load_dataset(json)...")
    train_dataset, eval_dataset = load_prepared_dataset(prepared_path, args.eval_fraction, args.seed)
    print(f"  - Loaded {len(train_dataset)} training examples, {len(eval_dataset)} validation examples")

    model = tokenizer = None
    try:
        model, tokenizer, lora_dir = train_model(args, train_dataset, eval_dataset)
    finally:
        del train_dataset
        del eval_dataset
        gc.collect()

    print("\nLoRA adapters saved.")
    print(f"Adapters directory: {lora_dir}")

    if not args.export_merged and not args.export_gguf:
        if temp_dir is not None:
            temp_dir.cleanup()
        print("\nStopped after adapter training by design.")
        print("Use --export_merged or --export_gguf only if you have enough RAM.")
        print("=" * 72)
        return

    merged_path = merge_model_to_fp16(args, model, tokenizer, lora_dir)

    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    if args.export_gguf:
        convert_script, quantize_bin = ensure_llama_cpp(args)
        gguf_path = convert_and_quantize(args, merged_path, convert_script, quantize_bin)
        print(f"Final GGUF model: {gguf_path}")
    else:
        print(f"Merged model: {merged_path}")

    if temp_dir is not None:
        temp_dir.cleanup()

    print("=" * 72)


if __name__ == "__main__":
    main()
