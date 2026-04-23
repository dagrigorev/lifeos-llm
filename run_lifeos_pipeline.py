#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LifeOS Model Training Pipeline
Automates dataset loading, QLoRA fine-tuning, GGUF conversion, quantization, and testing.
"""

import json
import os
import sys
import subprocess
import time
import gc
import argparse
import shutil
import hashlib
import random
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from huggingface_hub import snapshot_download
import torch

# ---------------------------- 0. Parsing Arguments ----------------------------
parser = argparse.ArgumentParser(description="LifeOS Fine-tuning Pipeline")
parser.add_argument("--dataset_path", type=str, default="lifeos_train.jsonl",
                    help="Path to the training dataset (JSONL format)")
parser.add_argument("--base_model", type=str, default="unsloth/Qwen2.5-1.5B-bnb-4bit",
                    help="Base model identifier from Hugging Face")
parser.add_argument("--output_dir", type=str, default="./lifeos_output",
                    help="Directory to save all output artifacts")
parser.add_argument("--gpu_backend", type=str, default="auto", choices=["auto", "cuda", "hip"],
                    help="Force a specific GPU backend for llama.cpp (auto, cuda, hip)")
parser.add_argument("--quant_type", type=str, default="q4_K_M",
                    help="Quantization type for GGUF (e.g., q4_K_M, q5_K_M, q8_0)")
parser.add_argument("--max_steps", type=int, default=200,
                    help="Maximum training steps (reduce if overfitting)")
parser.add_argument("--learning_rate", type=float, default=2e-4,
                    help="Learning rate for QLoRA")
parser.add_argument("--batch_size", type=int, default=2,
                    help="Per-device training batch size")
parser.add_argument("--test_after", action="store_true", default=True,
                    help="Run evaluation after model is ready")
args = parser.parse_args()

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(os.path.join(args.output_dir, "models"), exist_ok=True)
os.makedirs(os.path.join(args.output_dir, "reports"), exist_ok=True)

# ---------------------------- 1. Setup and Dependency Check ----------------------------
def check_dependencies():
    """Ensure all required packages are installed."""
    required_packages = ["torch", "transformers", "datasets", "trl", "peft", "bitsandbytes",
                         "accelerate", "sentencepiece", "protobuf", "huggingface_hub",
                         "pandas", "tqdm", "outlines"]
    missing = []
    for pkg in required_packages:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"Missing packages: {missing}. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade"] + missing)
        print("All dependencies satisfied.")
    else:
        print("All dependencies already installed.")
check_dependencies()

# ---------------------------- 2. Data Loading and Validation ----------------------------
def load_and_validate_dataset(dataset_path):
    """Load and validate the dataset, converting to Hugging Face Dataset."""
    from datasets import Dataset

    print(f"\n[1/6] Loading dataset from {dataset_path}...")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    data = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                record = json.loads(line)
                if "messages" not in record:
                    print(f"  - Warning: Skipping line {line_num}, missing 'messages' field.")
                    continue
                data.append(record)
            except json.JSONDecodeError:
                print(f"  - Warning: Skipping line {line_num}, invalid JSON.")

    if not data:
        raise ValueError(f"No valid records found in {dataset_path}")

    # Apply chat template
    formatted_data = []
    for record in data:
        text = ""
        for msg in record["messages"]:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        text += "<|im_start|>assistant\n"
        formatted_data.append({"text": text})

    dataset = Dataset.from_list(formatted_data)
    print(f"  - Loaded {len(dataset)} examples.")
    # Train/val split (90/10)
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    return dataset["train"], dataset["test"]

train_dataset, eval_dataset = load_and_validate_dataset(args.dataset_path)

# ---------------------------- 3. Model Fine-tuning with Unsloth ----------------------------
def train_model(train_dataset, eval_dataset):
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments

    print(f"\n[2/6] Loading base model: {args.base_model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("  - Applying QLoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    output_dir_lora = os.path.join(args.output_dir, "lora_adapters")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        max_seq_length=2048,
        dataset_text_field="text",
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            fp16=False,
            bf16=True,
            logging_steps=10,
            save_steps=50,
            evaluation_strategy="steps",
            eval_steps=50,
            output_dir=output_dir_lora,
            report_to="none",
        ),
    )
    print("  - Starting fine-tuning...")
    trainer.train()
    print("  - Saving LoRA adapters...")
    model.save_pretrained(output_dir_lora)
    tokenizer.save_pretrained(output_dir_lora)
    return model, tokenizer, output_dir_lora

# ---------------------------- 4. Merge LoRA and Convert to GGUF ----------------------------
def merge_and_convert(lora_path):
    print(f"\n[3/6] Merging LoRA adapters and converting to GGUF...")
    # First, merge the LoRA into the base model
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("  - Loading base model for merging...")
    base_model_name = args.base_model.split("/")[-1]  # get model name
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print("  - Applying and merging LoRA...")
    model_peft = PeftModel.from_pretrained(base_model, lora_path)
    merged_model = model_peft.merge_and_unload()

    merged_path = os.path.join(args.output_dir, "merged_model")
    print(f"  - Saving merged model to {merged_path}")
    merged_model.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    del base_model, model_peft, merged_model
    gc.collect()
    torch.cuda.empty_cache()

    # Build llama.cpp if not already built
    llama_cpp_dir = os.path.join(args.output_dir, "llama.cpp")
    if not os.path.exists(llama_cpp_dir):
        print("  - Cloning llama.cpp repository...")
        subprocess.run(["git", "clone", "https://github.com/ggerganov/llama.cpp.git", llama_cpp_dir], check=True)

    build_dir = os.path.join(llama_cpp_dir, "build")
    if not os.path.exists(build_dir):
        os.makedirs(build_dir, exist_ok=True)
        os.chdir(build_dir)
        cmake_cmd = ["cmake", ".."]
        if args.gpu_backend == "cuda":
            cmake_cmd.append("-DLLAMA_CUDA=ON")
        elif args.gpu_backend == "hip":
            cmake_cmd.append("-DLLAMA_HIPBLAS=ON")
        elif args.gpu_backend == "auto":
            # Auto-detect NVIDIA vs AMD
            if torch.cuda.is_available():
                print("  - NVIDIA GPU detected, building with CUDA support.")
                cmake_cmd.append("-DLLAMA_CUDA=ON")
            elif hasattr(torch, 'hip') and torch.hip.is_available():
                print("  - AMD GPU detected, building with HIP support.")
                cmake_cmd.append("-DLLAMA_HIPBLAS=ON")
            else:
                print("  - No supported GPU detected, building for CPU.")
        subprocess.run(cmake_cmd, check=True)
        subprocess.run(["cmake", "--build", ".", "--config", "Release", "-j", "4"], check=True)
        os.chdir(args.output_dir)
    else:
        print("  - llama.cpp already built, skipping compilation.")

    # Convert to GGUF
    convert_script = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    gguf_fp16_path = os.path.join(args.output_dir, "models", "model-fp16.gguf")
    subprocess.run([sys.executable, convert_script, merged_path, "--outfile", gguf_fp16_path, "--outtype", "f16"], check=True)

    # Quantize to Q4_K_M
    quantize_bin = os.path.join(llama_cpp_dir, "build", "bin", "quantize")
    if not os.path.exists(quantize_bin):
        quantize_bin = os.path.join(llama_cpp_dir, "build", "quantize")
    gguf_quant_path = os.path.join(args.output_dir, "models", f"model-{args.quant_type}.gguf")
    subprocess.run([quantize_bin, gguf_fp16_path, gguf_quant_path, args.quant_type], check=True)
    print(f"  - Quantized model saved to {gguf_quant_path}")
    return gguf_quant_path

# ---------------------------- 5. Model Testing and Benchmarking ----------------------------
def test_model(model_path, eval_dataset):
    from llama_cpp import Llama
    import outlines

    print(f"\n[4/6] Testing model: {model_path}")

    # Grammar definition
    grammar = """
    root   ::= "{" ws "\"explanationText\"" ws ":" ws string ws "," ws
                  "\"referencedFactors\"" ws ":" ws array ws "," ws
                  "\"confidenceHint\"" ws ":" ws number ws "," ws
                  "\"modelNotes\"" ws ":" ws (null | string) ws "}"
    array  ::= "[" ws ( string ("," ws string)* )? ws "]"
    string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
    number ::= ("0" | [1-9] [0-9]*) ("." [0-9]+)? ws
    null   ::= "null"
    ws     ::= [ \t\n]*
    """

    # Load the quantized model
    llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_gpu_layers=99,
        temperature=0.0,
        grammar=grammar,
        verbose=False
    )

    predictions = []
    references = []
    latencies = []

    print("  - Running inference on evaluation set...")
    for example in tqdm(eval_dataset):
        user_content = None
        assistant_content = None
        for msg in example["messages"]:
            if msg["role"] == "user":
                user_content = msg["content"]
            elif msg["role"] == "assistant":
                assistant_content = msg["content"]

        if not user_content or not assistant_content:
            continue

        prompt = f"<|im_start|>system\nТы — ассистент LifeOS. Генерируй только JSON.<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        start_time = time.time()
        response = llm(prompt, max_tokens=256, stop=["<|im_end|>"], echo=False)
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)  # ms
        predicted_text = response["choices"][0]["text"].strip()

        try:
            pred_json = json.loads(predicted_text)
            ref_json = json.loads(assistant_content)
            predictions.append(pred_json)
            references.append(ref_json)
        except json.JSONDecodeError:
            print(f"  - Warning: Could not parse JSON from: {predicted_text[:100]}...")
            continue

    # Compute metrics
    from sklearn.metrics import accuracy_score, jaccard_score
    factor_accuracy = []
    for pred, ref in zip(predictions, references):
        pred_factors = set(pred.get("referencedFactors", []))
        ref_factors = set(ref.get("referencedFactors", []))
        union = pred_factors.union(ref_factors)
        if union:
            jaccard = len(pred_factors.intersection(ref_factors)) / len(union)
            factor_accuracy.append(jaccard)
        else:
            factor_accuracy.append(1.0 if not pred_factors else 0.0)

    # Confidence score accuracy (difference)
    confidence_diffs = [abs(pred.get("confidenceHint", 0) - ref.get("confidenceHint", 0)) for pred, ref in zip(predictions, references)]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    report = {
        "jaccard_similarity": sum(factor_accuracy) / len(factor_accuracy) if factor_accuracy else 0,
        "confidence_mae": sum(confidence_diffs) / len(confidence_diffs) if confidence_diffs else 0,
        "avg_latency_ms": avg_latency,
        "total_samples": len(predictions),
    }

    report_path = os.path.join(args.output_dir, "reports", "test_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n  - Evaluation Report:")
    print(f"      Jaccard Similarity (Factor Matching): {report['jaccard_similarity']:.4f}")
    print(f"      Confidence MAE: {report['confidence_mae']:.4f}")
    print(f"      Average Latency: {report['avg_latency_ms']:.2f} ms")
    print(f"      Total Valid Samples: {report['total_samples']}")
    return report

# ---------------------------- 6. Main Execution ----------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("LifeOS Fine-tuning Pipeline Starting")
    print("="*60 + "\n")

    # Step 3: Fine-tune
    model, tokenizer, lora_dir = train_model(train_dataset, eval_dataset)

    # Step 4: Merge and convert
    gguf_path = merge_and_convert(lora_dir)

    # Step 5: Test (if enabled)
    if args.test_after:
        report = test_model(gguf_path, eval_dataset)

    print("\n" + "="*60)
    print("Pipeline Completed Successfully!")
    print(f"Final Quantized Model: {gguf_path}")
    print(f"All outputs saved to: {args.output_dir}")
    print("="*60 + "\n")