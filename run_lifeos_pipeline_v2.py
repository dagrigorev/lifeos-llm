#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import sys
import subprocess
import time
import gc
import argparse
from tqdm import tqdm
import torch

# unsloth must be imported before trl, transformers, peft
import unsloth
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import Dataset

# ---------------------------- Arguments ----------------------------
parser = argparse.ArgumentParser(description="LifeOS Fine-tuning Pipeline")
parser.add_argument("--dataset_path", type=str, default="lifeos_train.jsonl")
parser.add_argument("--base_model", type=str, default="unsloth/Qwen2.5-1.5B-bnb-4bit")
parser.add_argument("--output_dir", type=str, default="./lifeos_output")
parser.add_argument("--gpu_backend", type=str, default="auto", choices=["auto", "cuda", "hip"])
parser.add_argument("--quant_type", type=str, default="q4_K_M")
parser.add_argument("--max_steps", type=int, default=300)
parser.add_argument("--learning_rate", type=float, default=2e-4)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--test_after", action="store_true", default=True)
args = parser.parse_args()

# Create output directories
os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(os.path.join(args.output_dir, "models"), exist_ok=True)
os.makedirs(os.path.join(args.output_dir, "reports"), exist_ok=True)

# ---------------------------- 1. Data Loading ----------------------------
def load_and_validate_dataset(dataset_path):
    print(f"\n[1/6] Loading dataset from {dataset_path}...")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    raw_data = []          # для валидации (только сообщения)
    formatted_data = []    # для обучения (текст с шаблоном)

    with open(dataset_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                # Проверяем, что record — словарь и содержит messages
                if not isinstance(record, dict) or "messages" not in record:
                    print(f"  - Warning: line {line_num} invalid format, skipping")
                    continue
                messages = record["messages"]
                if not isinstance(messages, list):
                    print(f"  - Warning: line {line_num} messages is not a list, skipping")
                    continue
                # Нормализуем каждое сообщение: убираем лишние поля, оставляем только role и content
                clean_messages = []
                valid = True
                for msg in messages:
                    if not isinstance(msg, dict):
                        valid = False
                        break
                    role = msg.get("role")
                    content = msg.get("content")
                    if role not in ("system", "user", "assistant") or content is None:
                        valid = False
                        break
                    clean_messages.append({"role": role, "content": content})
                if not valid:
                    print(f"  - Warning: line {line_num} contains malformed message, skipping")
                    continue

                # Сохраняем очищенную запись
                raw_data.append({"messages": clean_messages})

                # Формируем текст для обучения
                text = ""
                for msg in clean_messages:
                    role, content = msg["role"], msg["content"]
                    if role == "system":
                        text += f"<|im_start|>system\n{content}<|im_end|>\n"
                    elif role == "user":
                        text += f"<|im_start|>user\n{content}<|im_end|>\n"
                    elif role == "assistant":
                        text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
                text += "<|im_start|>assistant\n"
                formatted_data.append({"text": text})

            except json.JSONDecodeError:
                print(f"  - Warning: line {line_num} invalid JSON, skipping")
                continue

    if not formatted_data:
        raise ValueError(f"No valid records found in {dataset_path}")

    # Создаём датасеты (теперь все записи одинаковой структуры)
    raw_dataset = Dataset.from_list(raw_data)
    formatted_dataset = Dataset.from_list(formatted_data)

    # Разбиваем на train/val с одинаковым seed
    split_raw = raw_dataset.train_test_split(test_size=0.1, seed=42)
    split_fmt = formatted_dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_fmt["train"]
    eval_dataset = split_raw["test"]

    print(f"  - Loaded {len(train_dataset)} training examples, {len(eval_dataset)} validation examples")
    return train_dataset, eval_dataset

train_dataset, eval_dataset = load_and_validate_dataset(args.dataset_path)

# ---------------------------- 2. Fine-tuning ----------------------------
def train_model(train_dataset, eval_dataset):
    print(f"\n[2/6] Loading base model: {args.base_model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("  - Applying QLoRA...")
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
            eval_strategy="steps",
            eval_steps=50,
            output_dir=output_dir_lora,
            report_to="none",
        ),
    )
    print("  - Starting training...")
    trainer.train()
    print("  - Saving LoRA adapters...")
    model.save_pretrained(output_dir_lora)
    tokenizer.save_pretrained(output_dir_lora)
    return model, tokenizer, output_dir_lora

# ---------------------------- 3. Merge and Convert ----------------------------
def merge_and_convert(lora_path):
    print(f"\n[3/6] Merging LoRA and converting to GGUF...")
    original_cwd = os.getcwd()

    # Load model with adapters using unsloth
    print("  - Loading model with LoRA...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    merged_path = os.path.join(args.output_dir, "merged_model")
    print(f"  - Saving merged FP16 model to {merged_path}")
    if hasattr(model, "save_pretrained_merged"):
        model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
    else:
        # Fallback using peft
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("  - save_pretrained_merged not found, using fallback merge method...")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        tokenizer_fb = AutoTokenizer.from_pretrained(args.base_model)
        peft_model = PeftModel.from_pretrained(base_model, lora_path)
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(merged_path)
        tokenizer_fb.save_pretrained(merged_path)
        del base_model, peft_model, merged
    del model
    torch.cuda.empty_cache()
    gc.collect()

    # Build llama.cpp if needed
    llama_cpp_dir = os.path.join(args.output_dir, "llama.cpp")
    if not os.path.exists(llama_cpp_dir):
        print("  - Cloning llama.cpp...")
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
            if torch.cuda.is_available():
                print("  - Building with CUDA support")
                cmake_cmd.append("-DLLAMA_CUDA=ON")
            elif hasattr(torch, 'hip') and torch.hip.is_available():
                print("  - Building with HIP support")
                cmake_cmd.append("-DLLAMA_HIPBLAS=ON")
            else:
                print("  - Building for CPU")
        subprocess.run(cmake_cmd, check=True)
        subprocess.run(["cmake", "--build", ".", "--config", "Release", "-j", "4"], check=True)
        os.chdir(original_cwd)
    else:
        print("  - llama.cpp already built")

    # Convert to GGUF (FP16)
    convert_script = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    gguf_fp16 = os.path.join(args.output_dir, "models", "model-fp16.gguf")
    subprocess.run([sys.executable, convert_script, merged_path, "--outfile", gguf_fp16, "--outtype", "f16"], check=True)

    # Quantize (note: tool is now called llama-quantize)
    quantize_bin = os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize")
    if not os.path.exists(quantize_bin):
        quantize_bin = os.path.join(llama_cpp_dir, "build", "llama-quantize")
    gguf_quant = os.path.join(args.output_dir, "models", f"model-{args.quant_type}.gguf")
    subprocess.run([quantize_bin, gguf_fp16, gguf_quant, args.quant_type], check=True)
    print(f"  - Quantized model saved to {gguf_quant}")
    return gguf_quant

# ---------------------------- 4. Testing ----------------------------
def test_model(model_path, eval_dataset):
    from llama_cpp import Llama
    print(f"\n[4/6] Testing model: {model_path}")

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
    llm = Llama(model_path=model_path, n_ctx=2048, n_gpu_layers=99, temperature=0.0, grammar=grammar, verbose=False)

    predictions = []
    references = []
    latencies = []
    # test on at most 50 examples
    for example in eval_dataset.select(range(min(50, len(eval_dataset)))):
        user_content = assistant_content = None
        for msg in example["messages"]:
            if msg["role"] == "user":
                user_content = msg["content"]
            elif msg["role"] == "assistant":
                assistant_content = msg["content"]
        if not user_content or not assistant_content:
            continue
        prompt = f"<|im_start|>system\nТы — ассистент LifeOS. Генерируй только JSON.<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        start = time.time()
        resp = llm(prompt, max_tokens=256, stop=["<|im_end|>"], echo=False)
        latencies.append((time.time() - start) * 1000)
        pred_text = resp["choices"][0]["text"].strip()
        try:
            pred_json = json.loads(pred_text)
            ref_json = json.loads(assistant_content)
            predictions.append(pred_json)
            references.append(ref_json)
        except Exception as e:
            # Optionally print first few errors
            if len(predictions) < 5:
                print(f"  - Parse error: {e} | Response: {pred_text[:100]}")
            continue

    if not predictions:
        print("  - No valid predictions")
        return {}
    jaccard = []
    for p, r in zip(predictions, references):
        p_set = set(p.get("referencedFactors", []))
        r_set = set(r.get("referencedFactors", []))
        if not p_set and not r_set:
            jaccard.append(1.0)
        else:
            inter = len(p_set & r_set)
            union = len(p_set | r_set)
            jaccard.append(inter / union if union else 1.0)
    report = {
        "jaccard_similarity": sum(jaccard)/len(jaccard),
        "avg_latency_ms": sum(latencies)/len(latencies),
        "total_samples": len(predictions)
    }
    with open(os.path.join(args.output_dir, "reports", "test_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  - Jaccard Similarity: {report['jaccard_similarity']:.4f}")
    print(f"  - Avg Latency: {report['avg_latency_ms']:.2f} ms")
    return report

# ---------------------------- Main ----------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("LifeOS Fine-tuning Pipeline Starting")
    print("="*60)
    model, tokenizer, lora_dir = train_model(train_dataset, eval_dataset)
    gguf_path = merge_and_convert(lora_dir)
    if args.test_after:
        test_model(gguf_path, eval_dataset)
    print("\n" + "="*60)
    print(f"Pipeline completed. Final model: {gguf_path}")
    print("="*60)