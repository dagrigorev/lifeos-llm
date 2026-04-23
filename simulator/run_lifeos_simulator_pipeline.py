#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
LifeOS simulator fine-tuning pipeline for persona-root datasets.

Supported dataset inputs:
1. Extracted root directory with manifest.json + people/persona_*.json
2. ZIP archive with that same structure
3. Legacy JSONL with {"messages": [...]} (backward compatible)

For persona datasets the script:
- flattens all persona.records[] entries
- builds ChatML prompts from the raw input contract
- synthesizes a deterministic teacher target for DecideNextAction
- fine-tunes Qwen2.5-1.5B with Unsloth + QLoRA
- merges adapters into FP16 HF model
- builds / reuses llama.cpp
- converts to GGUF + quantizes
- runs smoke test + optional validation against the teacher outputs
'''

import argparse
import gc
import inspect
import json
import math
import random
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
from datasets import Dataset
from trl import SFTTrainer
from transformers import AutoTokenizer, TrainingArguments

SYSTEM_PROMPT = (
    "You are the behavioral engine for the LifeOS simulator. "
    "Read the full DecideNextAction input contract and return only valid JSON "
    "matching the required schema. Prefer realistic human behavior over ideal behavior. "
    "Do not invent facts outside the payload."
)

OUTPUT_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "selectedAction": {
            "type": "object",
            "properties": {
                "actionType": {
                    "type": "string",
                    "enum": [
                        "ExecuteTask",
                        "DelayTask",
                        "TakeBreak",
                        "ContextSwitch",
                        "IgnoreRecommendation",
                        "Sleep",
                        "Exercise",
                        "AdministrativeCleanup",
                    ],
                },
                "taskId": {"type": ["string", "null"]},
                "durationMinutes": {"type": "integer", "minimum": 0, "maximum": 240},
                "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "rationale": {"type": "string"},
            },
            "required": ["actionType", "taskId", "durationMinutes", "probability", "rationale"],
            "additionalProperties": False,
        },
        "alternativeActions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "actionType": {
                        "type": "string",
                        "enum": [
                            "ExecuteTask",
                            "DelayTask",
                            "TakeBreak",
                            "ContextSwitch",
                            "IgnoreRecommendation",
                            "Sleep",
                            "Exercise",
                            "AdministrativeCleanup",
                        ],
                    },
                    "taskId": {"type": ["string", "null"]},
                    "durationMinutes": {"type": "integer", "minimum": 0, "maximum": 240},
                    "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "rationale": {"type": "string"},
                },
                "required": ["actionType", "taskId", "durationMinutes", "probability", "rationale"],
                "additionalProperties": False,
            },
        },
        "simulatedFeedback": {
            "type": "object",
            "properties": {
                "wouldAcceptLifeOsRecommendation": {"type": "boolean"},
                "expectedSatisfaction": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "expectedDifficulty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "comment": {"type": "string"},
            },
            "required": [
                "wouldAcceptLifeOsRecommendation",
                "expectedSatisfaction",
                "expectedDifficulty",
                "comment",
            ],
            "additionalProperties": False,
        },
    },
    "required": ["selectedAction", "alternativeActions", "simulatedFeedback"],
    "additionalProperties": False,
}

LEGACY_EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "explanationText": {"type": "string"},
        "referencedFactors": {"type": "array", "items": {"type": "string"}},
        "confidenceHint": {"type": "number"},
        "modelNotes": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["explanationText", "referencedFactors", "confidenceHint", "modelNotes"],
    "additionalProperties": False,
}

ACTION_TYPES = {
    "ExecuteTask",
    "DelayTask",
    "TakeBreak",
    "ContextSwitch",
    "IgnoreRecommendation",
    "Sleep",
    "Exercise",
    "AdministrativeCleanup",
}

EFFORT_TO_DURATION = {
    "Low": 20,
    "Medium": 45,
    "High": 75,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LifeOS simulator fine-tuning pipeline v5")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=".",
        help="Dataset root directory, archive zip, or legacy JSONL. Default: current directory.",
    )
    parser.add_argument(
        "--dataset_format",
        type=str,
        default="auto",
        choices=["auto", "persona_root", "zip", "messages_jsonl"],
    )
    parser.add_argument(
        "--prepared_dataset_out",
        type=str,
        default=None,
        help="Optional path to write flattened SFT dataset as JSONL for inspection.",
    )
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
    parser.add_argument(
        "--max_persona_files",
        type=int,
        default=0,
        help="Optional cap for debugging. 0 = all persona files.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def clamp_int(value: float, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(round(value))))


def score_task_for_persona(record: Dict[str, Any], task: Dict[str, Any], recommended_task_id: Optional[str]) -> float:
    current_state = record.get("currentState", {})
    environment = record.get("environment", {})
    time_context = record.get("timeContext", {})

    energy = float(current_state.get("energy", 0.5) or 0.5)
    stress = float(current_state.get("stress", 0.5) or 0.5)
    motivation = float(current_state.get("motivation", 0.5) or 0.5)
    backlog = float(current_state.get("backlogPressure", 0.5) or 0.5)
    sleep_recovery = float(current_state.get("sleepRecovery", 0.5) or 0.5)
    meetings = int(environment.get("meetingsNext2Hours", 0) or 0)
    workday = bool(environment.get("workday", False))
    is_weekend = bool(time_context.get("isWeekend", False))

    score = task.get("score", {})
    total_score = float(score.get("totalScore", 0.0) or 0.0)
    energy_match = float(score.get("energyMatch", 0.0) or 0.0)
    completion_bias = float(score.get("completionBias", 0.0) or 0.0)
    friction_penalty = float(score.get("frictionPenalty", 0.0) or 0.0)
    urgency = float(score.get("urgency", 0.0) or 0.0)
    goal_impact = float(score.get("goalImpact", 0.0) or 0.0)

    ambiguity = float(task.get("ambiguity", 0.5) or 0.5)
    deadline_hours = float(task.get("deadlineHoursLeft", 48) or 48)
    effort = str(task.get("estimatedEffort", "Medium"))
    related_goal = str(task.get("relatedGoalId", ""))
    reason_codes = {str(v) for v in task.get("reasonCodes", []) if isinstance(v, str)}

    effort_penalty = {"Low": 0.0, "Medium": 0.14, "High": 0.30}.get(effort, 0.14)
    overload = (stress > 0.72 or energy < 0.35 or sleep_recovery < 0.4)
    overload_multiplier = 1.0
    if overload and effort == "High":
        overload_multiplier -= 0.35
    elif overload and effort == "Medium":
        overload_multiplier -= 0.15

    ambiguity_penalty = ambiguity * (0.30 if overload else 0.18)
    meeting_penalty = 0.0
    if meetings >= 3 and effort == "High":
        meeting_penalty += 0.25
    elif meetings >= 2 and effort == "Medium":
        meeting_penalty += 0.10

    weekend_penalty = 0.0
    if is_weekend and workday and related_goal in {"goal_family", "goal_health", "goal_recovery"}:
        weekend_penalty -= 0.10
    elif is_weekend and related_goal in {"goal_income", "goal_career"} and effort == "High":
        weekend_penalty += 0.10

    bonus = 0.0
    if task.get("taskId") == recommended_task_id:
        bonus += 0.12
    if deadline_hours <= 8:
        bonus += 0.10
    if "EasyWin" in reason_codes:
        bonus += 0.08
    if "RecoveryCritical" in reason_codes and related_goal in {"goal_sleep", "goal_health"}:
        bonus += 0.15
    if "FocusWindow" in reason_codes and energy >= 0.55:
        bonus += 0.08
    if backlog > 0.65 and effort == "Low":
        bonus += 0.05
    if motivation >= 0.65 and goal_impact >= 0.7:
        bonus += 0.06

    raw = (
        total_score * 0.55
        + goal_impact * 0.20
        + urgency * 0.18
        + energy_match * 0.15
        + completion_bias * 0.10
        + energy * 0.07
        + (1.0 - friction_penalty) * 0.08
        - effort_penalty
        - ambiguity_penalty
        - meeting_penalty
        - weekend_penalty
        + bonus
    )

    return raw * overload_multiplier


def choose_support_action(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    current_state = record.get("currentState", {})
    time_context = record.get("timeContext", {})
    active_contexts = set(current_state.get("activeContexts", []) or [])
    energy = float(current_state.get("energy", 0.5) or 0.5)
    stress = float(current_state.get("stress", 0.5) or 0.5)
    sleep_hours = float(current_state.get("sleepHoursLastNight", 7.0) or 7.0)
    part_of_day = str(time_context.get("partOfDay", "Morning"))

    if part_of_day in {"LateNight", "Evening"} and sleep_hours < 5.5 and stress > 0.7:
        return {
            "actionType": "Sleep",
            "taskId": None,
            "durationMinutes": 90 if part_of_day == "Evening" else 120,
            "probability": 0.74,
            "rationale": "Sleep debt and overload make recovery more likely than another demanding action.",
        }

    if energy < 0.28 and stress > 0.78:
        return {
            "actionType": "TakeBreak",
            "taskId": None,
            "durationMinutes": 15,
            "probability": 0.69,
            "rationale": "Very low energy and high stress increase the chance of a short recovery break.",
        }

    if energy < 0.34 and ("Recovery" in active_contexts or "Health" in active_contexts):
        return {
            "actionType": "Exercise",
            "taskId": None,
            "durationMinutes": 20,
            "probability": 0.58,
            "rationale": "The persona is depleted and may choose a light recovery-oriented action instead of cognitive work.",
        }

    return None


def build_action(task: Dict[str, Any], action_type: str, probability: float, rationale: str, record: Dict[str, Any]) -> Dict[str, Any]:
    current_state = record.get("currentState", {})
    energy = float(current_state.get("energy", 0.5) or 0.5)
    stress = float(current_state.get("stress", 0.5) or 0.5)
    effort = str(task.get("estimatedEffort", "Medium")) if task else "Medium"
    duration = EFFORT_TO_DURATION.get(effort, 45)

    if action_type == "DelayTask":
        duration = 0
    elif action_type == "AdministrativeCleanup":
        duration = 20
    elif action_type == "ContextSwitch":
        duration = 15
    elif action_type == "TakeBreak":
        duration = 10 if energy > 0.45 else 15
    elif action_type == "ExecuteTask":
        if stress > 0.75 or energy < 0.35:
            duration = int(duration * 0.6)
        elif energy > 0.7 and effort == "High":
            duration = int(duration * 1.15)
    duration = clamp_int(duration, 0, 240)

    return {
        "actionType": action_type,
        "taskId": task.get("taskId") if task else None,
        "durationMinutes": duration,
        "probability": round(clamp(probability, 0.05, 0.98), 2),
        "rationale": rationale,
    }


def synthesize_target_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    open_tasks = [t for t in record.get("openTasks", []) if isinstance(t, dict)]
    if not open_tasks:
        fallback = {
            "selectedAction": {
                "actionType": "TakeBreak",
                "taskId": None,
                "durationMinutes": 15,
                "probability": 0.51,
                "rationale": "No valid tasks are available, so the persona defaults to a short pause.",
            },
            "alternativeActions": [
                {
                    "actionType": "AdministrativeCleanup",
                    "taskId": None,
                    "durationMinutes": 20,
                    "probability": 0.32,
                    "rationale": "Low-stakes maintenance work is a plausible fallback when no concrete task is available.",
                }
            ],
            "simulatedFeedback": {
                "wouldAcceptLifeOsRecommendation": False,
                "expectedSatisfaction": 0.39,
                "expectedDifficulty": 0.18,
                "comment": "There was no clear task to act on right now.",
            },
        }
        return fallback

    current_state = record.get("currentState", {})
    recommended = record.get("lifeOsRecommendation", {}) if isinstance(record.get("lifeOsRecommendation"), dict) else {}
    recommended_task_id = recommended.get("taskId")
    energy = float(current_state.get("energy", 0.5) or 0.5)
    stress = float(current_state.get("stress", 0.5) or 0.5)
    motivation = float(current_state.get("motivation", 0.5) or 0.5)
    backlog = float(current_state.get("backlogPressure", 0.5) or 0.5)
    sleep_recovery = float(current_state.get("sleepRecovery", 0.5) or 0.5)

    ranked_tasks = sorted(
        open_tasks,
        key=lambda task: score_task_for_persona(record, task, recommended_task_id),
        reverse=True,
    )

    support_action = choose_support_action(record)
    best_task = ranked_tasks[0]
    best_score = score_task_for_persona(record, best_task, recommended_task_id)

    selected: Dict[str, Any]
    if support_action is not None and (best_score < 0.9 or (energy < 0.3 and stress > 0.75)):
        selected = support_action
    else:
        best_effort = str(best_task.get("estimatedEffort", "Medium"))
        best_ambiguity = float(best_task.get("ambiguity", 0.5) or 0.5)
        best_reason_codes = {str(v) for v in best_task.get("reasonCodes", []) if isinstance(v, str)}
        should_delay = (
            (best_effort == "High" and energy < 0.35)
            or (best_ambiguity > 0.7 and stress > 0.72)
            or ("HighFriction" in best_reason_codes and energy < 0.4)
        )

        if should_delay and any(t.get("estimatedEffort") == "Low" for t in ranked_tasks[1:3]):
            low_effort = next(t for t in ranked_tasks[1:3] if t.get("estimatedEffort") == "Low")
            selected = build_action(
                low_effort,
                "ExecuteTask",
                0.72 if low_effort.get("taskId") == recommended_task_id else 0.66,
                "A smaller and clearer task is more likely to be chosen under current strain.",
                record,
            )
        elif should_delay:
            selected = build_action(
                best_task,
                "DelayTask",
                0.62,
                "The task looks too heavy or ambiguous for the current state, so postponement is realistic.",
                record,
            )
        else:
            probability = 0.58 + (0.12 if best_task.get("taskId") == recommended_task_id else 0.0)
            probability += 0.08 if best_task.get("estimatedEffort") == "Low" else 0.0
            probability += 0.04 if motivation > 0.65 else 0.0
            probability -= 0.06 if stress > 0.75 else 0.0
            probability -= 0.05 if energy < 0.35 and best_task.get("estimatedEffort") == "High" else 0.0
            selected = build_action(
                best_task,
                "ExecuteTask",
                probability,
                "The task best balances urgency, payoff, and current capacity for this persona.",
                record,
            )

    alternatives: List[Dict[str, Any]] = []
    used_keys = {(selected["actionType"], selected.get("taskId"))}
    for alt_task in ranked_tasks:
        if len(alternatives) >= 3:
            break
        action_type = "DelayTask" if alt_task == best_task and selected["actionType"] == "ExecuteTask" and alt_task.get("estimatedEffort") == "High" else "ExecuteTask"
        alt = build_action(
            alt_task,
            action_type,
            0.32 + 0.05 * max(0, 2 - len(alternatives)),
            "This is another plausible branch given the same context, but it is less likely than the selected action.",
            record,
        )
        key = (alt["actionType"], alt.get("taskId"))
        if key in used_keys:
            continue
        alternatives.append(alt)
        used_keys.add(key)

    if len(alternatives) < 2:
        generic_candidates = [
            {
                "actionType": "TakeBreak",
                "taskId": None,
                "durationMinutes": 10 if energy > 0.4 else 15,
                "probability": 0.27,
                "rationale": "A brief break remains plausible even if the persona ends up acting on a task.",
            },
            {
                "actionType": "AdministrativeCleanup",
                "taskId": None,
                "durationMinutes": 20,
                "probability": 0.24,
                "rationale": "Low-friction cleanup work is a common fallback when focus is unstable.",
            },
        ]
        for candidate in generic_candidates:
            key = (candidate["actionType"], candidate.get("taskId"))
            if key not in used_keys and len(alternatives) < 3:
                alternatives.append(candidate)
                used_keys.add(key)

    would_accept = bool(recommended_task_id) and selected.get("taskId") == recommended_task_id and selected["actionType"] == "ExecuteTask"
    selected_is_task = selected["actionType"] == "ExecuteTask" and selected.get("taskId") is not None
    ease = 0.50 + energy * 0.18 + sleep_recovery * 0.12 - stress * 0.12 - backlog * 0.04
    if selected_is_task:
        selected_task = next((t for t in open_tasks if t.get("taskId") == selected.get("taskId")), None)
        if selected_task is not None:
            selected_effort = str(selected_task.get("estimatedEffort", "Medium"))
            selected_ambiguity = float(selected_task.get("ambiguity", 0.5) or 0.5)
            ease += 0.10 if selected_effort == "Low" else (-0.06 if selected_effort == "High" else 0.0)
            ease -= selected_ambiguity * 0.12
            ease += float(selected_task.get("score", {}).get("energyMatch", 0.0) or 0.0) * 0.10
    if selected["actionType"] == "TakeBreak":
        ease += 0.08
    if selected["actionType"] == "DelayTask":
        ease -= 0.08

    expected_difficulty = round(clamp(1.0 - ease, 0.05, 0.95), 2)
    expected_satisfaction = round(clamp(0.48 + (0.15 if would_accept else 0.0) + (0.12 if selected["actionType"] == "ExecuteTask" else 0.0) - expected_difficulty * 0.25, 0.05, 0.96), 2)

    if would_accept and selected_is_task:
        comment = "This recommendation feels realistic and manageable in the current state."
    elif selected["actionType"] == "DelayTask":
        comment = "The recommendation may be valid, but it still feels heavier than the persona wants right now."
    elif selected["actionType"] == "TakeBreak":
        comment = "The persona is more likely to recover briefly before taking on any meaningful task."
    elif selected["actionType"] == "Sleep":
        comment = "Recovery is more compelling than further task execution at this moment."
    else:
        comment = "A nearby lower-friction action feels more natural than following the recommendation exactly."

    return {
        "selectedAction": selected,
        "alternativeActions": alternatives[:3],
        "simulatedFeedback": {
            "wouldAcceptLifeOsRecommendation": would_accept,
            "expectedSatisfaction": expected_satisfaction,
            "expectedDifficulty": expected_difficulty,
            "comment": comment,
        },
    }


def serialize_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def build_training_text(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        parts: List[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        return "\n".join(parts) + "\n"


def build_generation_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts: List[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)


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
        message = [f"Command failed with exit code {exc.returncode}: {' '.join(cmd)}"]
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
    return messages[:last_assistant_idx], messages[last_assistant_idx]["content"]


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


def canonicalize_legacy_reference_target(prompt_messages: List[Dict[str, str]], assistant_content: str) -> Dict[str, Any]:
    parsed = try_parse_json(assistant_content)
    if isinstance(parsed, dict):
        referenced_factors = parsed.get("referencedFactors")
        if not isinstance(referenced_factors, list):
            referenced_factors = []
        normalized = {
            "explanationText": str(parsed.get("explanationText", "")).strip(),
            "referencedFactors": [str(v).strip() for v in referenced_factors if str(v).strip()],
            "confidenceHint": clamp(float(parsed.get("confidenceHint", 70) or 70), 0, 100),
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
        explanation = (
            f"Сегодня задача «{task_title}» выглядит оправданной по текущему состоянию."
            if task_title else "Задача выглядит оправданной по текущему состоянию."
        )

    return {
        "explanationText": explanation,
        "referencedFactors": referenced_factors,
        "confidenceHint": clamp(70.0, 0, 100),
        "modelNotes": None,
    }


def resolve_dataset_root(dataset_path: Path, dataset_format: str) -> Tuple[str, Path, Optional[tempfile.TemporaryDirectory]]:
    temp_dir: Optional[tempfile.TemporaryDirectory] = None
    path = dataset_path.resolve()

    if dataset_format == "messages_jsonl":
        return dataset_format, path, None
    if dataset_format == "persona_root":
        return dataset_format, path, None
    if dataset_format == "zip":
        temp_dir = tempfile.TemporaryDirectory(prefix="lifeos_people_")
        extract_root = Path(temp_dir.name)
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(extract_root)
        return "persona_root", extract_root, temp_dir

    if path.is_file() and path.suffix.lower() == ".zip":
        temp_dir = tempfile.TemporaryDirectory(prefix="lifeos_people_")
        extract_root = Path(temp_dir.name)
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(extract_root)
        return "persona_root", extract_root, temp_dir

    if path.is_file() and path.suffix.lower() == ".jsonl":
        return "messages_jsonl", path, None

    if path.is_dir() and (path / "people").exists() and (path / "manifest.json").exists():
        return "persona_root", path, None

    raise ValueError(f"Could not detect dataset format for path: {path}")


def iter_persona_record_rows(persona_root: Path, max_persona_files: int = 0) -> Iterable[Tuple[Path, Dict[str, Any], Dict[str, Any]]]:
    people_dir = persona_root / "people"
    persona_files = sorted(people_dir.glob("persona_*.json"))
    if max_persona_files > 0:
        persona_files = persona_files[:max_persona_files]

    for persona_file in persona_files:
        try:
            container = json.loads(persona_file.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  - Warning: failed to read {persona_file.name}: {exc}")
            continue

        if not isinstance(container, dict):
            print(f"  - Warning: {persona_file.name} is not a JSON object")
            continue

        persona = container.get("persona")
        records = container.get("records")
        if not isinstance(persona, dict) or not isinstance(records, list):
            print(f"  - Warning: {persona_file.name} does not contain persona + records")
            continue

        for record in records:
            if not isinstance(record, dict):
                continue
            yield persona_file, persona, record


def maybe_write_prepared_dataset(path: Optional[str], rows: List[Dict[str, Any]]) -> None:
    if not path:
        return
    out_path = Path(path).resolve()
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            minimal = {
                "messages": json.loads(row["messages_json"]),
                "source": row.get("source"),
                "requestId": row.get("request_id"),
                "personaId": row.get("persona_id"),
            }
            f.write(json.dumps(minimal, ensure_ascii=False) + "\n")
    print(f"  - Prepared dataset saved to {out_path}")


def load_persona_root_dataset(root_path: Path, tokenizer: Any, eval_fraction: float, seed: int, prepared_dataset_out: Optional[str], max_persona_files: int) -> Tuple[Dataset, Dataset, Dict[str, Any]]:
    print(f"\n[1/6] Loading persona-root dataset from {root_path}...")
    rows: List[Dict[str, Any]] = []
    record_count = 0
    persona_files_seen = set()

    for persona_file, persona, record in iter_persona_record_rows(root_path, max_persona_files=max_persona_files):
        persona_files_seen.add(persona_file.name)
        teacher_target = synthesize_target_from_record(record)
        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(record, ensure_ascii=False, separators=(",", ":"))},
        ]
        canonical_messages = [dict(msg) for msg in prompt_messages]
        canonical_messages.append({"role": "assistant", "content": serialize_json(teacher_target)})

        rows.append(
            {
                "text": build_training_text(tokenizer, canonical_messages),
                "messages_json": json.dumps(canonical_messages, ensure_ascii=False),
                "prompt_json": json.dumps(prompt_messages, ensure_ascii=False),
                "prompt_text": build_generation_prompt(tokenizer, prompt_messages),
                "reference_assistant": serialize_json(teacher_target),
                "reference_plaintext": serialize_json(teacher_target),
                "request_id": record.get("requestId"),
                "persona_id": persona.get("personaId"),
                "source": persona_file.name,
            }
        )
        record_count += 1

    if not rows:
        raise ValueError(f"No valid records found in persona dataset root: {root_path}")

    maybe_write_prepared_dataset(prepared_dataset_out, rows)

    dataset = Dataset.from_list(rows)
    if len(dataset) == 1:
        train_dataset = dataset
        eval_dataset = Dataset.from_list([])
    else:
        eval_size = max(1, int(round(len(dataset) * eval_fraction)))
        eval_size = min(eval_size, len(dataset) - 1)
        split = dataset.train_test_split(test_size=eval_size, seed=seed, shuffle=True)
        train_dataset = split["train"]
        eval_dataset = split["test"]

    summary = {
        "mode": "persona_root",
        "persona_files": len(persona_files_seen),
        "records": record_count,
    }
    print(f"  - Persona files: {summary['persona_files']}")
    print(f"  - Flattened records: {summary['records']}")
    print(f"  - Loaded {len(train_dataset)} training examples, {len(eval_dataset)} validation examples")
    return train_dataset, eval_dataset, summary


def load_legacy_messages_dataset(dataset_path: Path, tokenizer: Any, eval_fraction: float, seed: int, prepared_dataset_out: Optional[str]) -> Tuple[Dataset, Dataset, Dict[str, Any]]:
    print(f"\n[1/6] Loading legacy JSONL messages dataset from {dataset_path}...")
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
            canonical_target = canonicalize_legacy_reference_target(prompt_messages, reference_assistant)
            canonical_target_json = serialize_json(canonical_target)

            if isinstance(parsed_reference, dict):
                passthrough_json_targets += 1
            else:
                converted_targets += 1

            canonical_messages = [dict(msg) for msg in prompt_messages]
            canonical_messages.append({"role": "assistant", "content": canonical_target_json})
            normalized_rows.append(
                {
                    "text": build_training_text(tokenizer, canonical_messages),
                    "messages_json": json.dumps(canonical_messages, ensure_ascii=False),
                    "prompt_json": json.dumps(prompt_messages, ensure_ascii=False),
                    "prompt_text": build_generation_prompt(tokenizer, prompt_messages),
                    "reference_assistant": canonical_target_json,
                    "reference_plaintext": reference_assistant,
                    "line_num": line_num,
                    "source": dataset_path.name,
                }
            )

    if not normalized_rows:
        raise ValueError(f"No valid records found in {dataset_path}")

    maybe_write_prepared_dataset(prepared_dataset_out, normalized_rows)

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

    summary = {
        "mode": "messages_jsonl",
        "records": len(normalized_rows),
        "skipped": skipped,
        "converted_targets": converted_targets,
        "passthrough_json_targets": passthrough_json_targets,
    }
    print(f"  - Loaded {len(train_dataset)} training examples, {len(eval_dataset)} validation examples")
    print(f"  - Skipped {skipped} invalid lines")
    print(f"  - Canonical JSON targets reused: {passthrough_json_targets}")
    print(f"  - Plain-text assistant targets converted to JSON: {converted_targets}")
    return train_dataset, eval_dataset, summary


def load_and_validate_dataset(args: argparse.Namespace, tokenizer: Any) -> Tuple[Dataset, Dataset, Dict[str, Any], Optional[tempfile.TemporaryDirectory]]:
    dataset_kind, resolved_path, temp_dir = resolve_dataset_root(Path(args.dataset_path), args.dataset_format)
    if dataset_kind == "persona_root":
        train_dataset, eval_dataset, summary = load_persona_root_dataset(
            resolved_path,
            tokenizer,
            args.eval_fraction,
            args.seed,
            args.prepared_dataset_out,
            args.max_persona_files,
        )
        return train_dataset, eval_dataset, summary, temp_dir

    train_dataset, eval_dataset, summary = load_legacy_messages_dataset(
        resolved_path,
        tokenizer,
        args.eval_fraction,
        args.seed,
        args.prepared_dataset_out,
    )
    return train_dataset, eval_dataset, summary, temp_dir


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


def resolve_merge_base_model_name(base_model_name: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if base_model_name.endswith("-bnb-4bit"):
        return base_model_name[: -len("-bnb-4bit")]
    return base_model_name


def merge_model_to_fp16(args: argparse.Namespace, trained_model: Any, tokenizer: Any, lora_path: Path) -> Path:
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
    candidates = [llama_cpp_dir / "convert_hf_to_gguf.py", llama_cpp_dir / "convert-hf-to-gguf.py"]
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
    run_cmd([
        sys.executable,
        str(convert_script),
        str(merged_path),
        "--outfile",
        str(gguf_fp16),
        "--outtype",
        "f16",
    ])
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


def save_output_schema(output_dir: Path, schema: Dict[str, Any], mode: str) -> Path:
    path = output_dir / ("simulator_output_schema.json" if mode == "persona_root" else "legacy_output_schema.json")
    path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_llama(model_path: Path):
    from llama_cpp import Llama
    n_gpu_layers = -1 if torch.cuda.is_available() else 0
    llm = Llama(
        model_path=str(model_path),
        n_ctx=2048,
        n_gpu_layers=n_gpu_layers,
        temperature=0.0,
        verbose=False,
        chat_format="chatml",
    )
    return llm


def generate_structured_json(llm, messages: List[Dict[str, str]], schema: Dict[str, Any], max_tokens: int = 384) -> str:
    response_format = {"type": "json_object", "schema": schema}
    if hasattr(llm, "create_chat_completion"):
        response = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.0,
            response_format=response_format,
        )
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

    prompt_parts = []
    for msg in messages:
        prompt_parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")
    prompt = "\n".join(prompt_parts)
    response = llm(
        prompt=prompt,
        max_tokens=max_tokens,
        stop=["<|im_end|>", "</s>"],
        echo=False,
        temperature=0.0,
    )
    return response["choices"][0]["text"].strip()


def build_smoke_messages(mode: str) -> List[Dict[str, str]]:
    if mode == "persona_root":
        sample_payload = {
            "requestId": "sim_req_smoke_001",
            "mode": "DecideNextAction",
            "persona": {
                "personaId": "persona_smoke",
                "archetype": "BurnedOutSpecialist",
                "age": 33,
                "gender": "Female",
                "occupation": "Software Engineer",
                "traits": {
                    "discipline": 0.58,
                    "anxiety": 0.72,
                    "conscientiousness": 0.79,
                    "impulsivity": 0.31,
                    "socialNeed": 0.38,
                },
                "behaviorModel": {
                    "deadlineSensitivity": 0.84,
                    "sleepDebtImpact": 0.81,
                    "prefersShortTasksWhenStressed": True,
                    "avoidsAmbiguousTasks": True,
                },
                "goals": [
                    {"goalId": "goal_health", "title": "Recover energy", "importance": 0.91, "horizon": "Month", "progress": 0.24},
                    {"goalId": "goal_career", "title": "Ship a critical feature", "importance": 0.85, "horizon": "Quarter", "progress": 0.46},
                ],
            },
            "timeContext": {
                "timezone": "America/New_York",
                "locale": "en-US",
                "localDateTime": "2026-04-07T09:10:00",
                "dayOfWeek": "Tuesday",
                "partOfDay": "Morning",
                "isWeekend": False,
            },
            "currentState": {
                "energy": 0.29,
                "stress": 0.82,
                "focusCapacity": 0.31,
                "sleepHoursLastNight": 4.9,
                "sleepRecovery": 0.27,
                "motivation": 0.55,
                "backlogPressure": 0.74,
                "activeContexts": ["Work", "Recovery"],
            },
            "environment": {
                "workday": True,
                "meetingsNext2Hours": 3,
                "commute": False,
                "weatherImpact": 0.18,
                "familyInterruptionsExpected": 0,
                "locationType": "Home",
            },
            "openTasks": [
                {
                    "taskId": "task_001",
                    "title": "Reply to three urgent emails",
                    "relatedGoalId": "goal_career",
                    "estimatedEffort": "Low",
                    "ambiguity": 0.18,
                    "deadlineHoursLeft": 3,
                    "score": {
                        "totalScore": 2.42,
                        "goalImpact": 0.63,
                        "urgency": 0.98,
                        "energyMatch": 0.74,
                        "completionBias": 0.71,
                        "frictionPenalty": 0.18,
                    },
                    "reasonCodes": ["DeadlineNear", "EasyWin", "ContextFit"],
                },
                {
                    "taskId": "task_002",
                    "title": "Design the new architecture proposal",
                    "relatedGoalId": "goal_career",
                    "estimatedEffort": "High",
                    "ambiguity": 0.82,
                    "deadlineHoursLeft": 26,
                    "score": {
                        "totalScore": 1.66,
                        "goalImpact": 0.91,
                        "urgency": 0.53,
                        "energyMatch": 0.18,
                        "completionBias": 0.28,
                        "frictionPenalty": 0.78,
                    },
                    "reasonCodes": ["GoalHigh", "LowEnergyMismatch", "HighFriction"],
                },
            ],
            "lifeOsRecommendation": {
                "taskId": "task_001",
                "title": "Reply to three urgent emails",
                "relatedGoalId": "goal_career",
                "reasonCodes": ["DeadlineNear", "EasyWin"],
                "deterministicRank": 1,
                "score": 2.42,
            },
            "recentHistory": [
                "slept badly",
                "postponed one complex task yesterday",
                "accepted one short recommendation yesterday",
            ],
            "recentMetrics": {
                "completedTasksLast7Days": 11,
                "missedTasksLast7Days": 8,
                "positiveFeedbackRate": 0.57,
                "negativeFeedbackRate": 0.33,
                "recommendationAcceptanceRate": 0.61,
            },
            "instructions": {
                "returnJsonOnly": True,
                "maxActions": 3,
                "doNotInventUnavailableFacts": True,
                "preferHumanLikelyBehavior": True,
                "responseLanguage": "en-US",
            },
        }
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(sample_payload, ensure_ascii=False, separators=(",", ":"))},
        ]

    return [
        {"role": "system", "content": "Ты — ассистент LifeOS. Отвечай только JSON по заданной схеме."},
        {"role": "user", "content": "Задача: Утренняя прогулка. Причины высокого приоритета: GoalHigh, EnergyMatch, LowFriction. Верни explanationText, referencedFactors, confidenceHint, modelNotes."},
    ]


def smoke_test(model_path: Path, schema: Dict[str, Any], mode: str) -> None:
    print("\n[Smoke test] Running 1 prompt against the quantized model...")
    llm = load_llama(model_path)
    messages = build_smoke_messages(mode)
    start = time.time()
    text = generate_structured_json(llm, messages, schema=schema, max_tokens=384)
    latency_ms = (time.time() - start) * 1000.0
    print(f"  - Smoke latency: {latency_ms:.2f} ms")
    print(f"  - Smoke output: {text}")


def test_model(args: argparse.Namespace, model_path: Path, eval_dataset: Dataset, schema: Dict[str, Any], mode: str) -> Dict[str, Any]:
    print(f"\n[Validation] Testing model: {model_path}")
    if len(eval_dataset) == 0:
        print("  - Validation split is empty; skipping evaluation.")
        return {}

    llm = load_llama(model_path)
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
        pred_text = generate_structured_json(llm, prompt_messages, schema=schema, max_tokens=384)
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

    if mode == "persona_root":
        action_type_hits = 0
        task_hits = 0
        acceptance_hits = 0
        satisfaction_abs_err = 0.0
        for pred, ref in zip(predictions, references):
            if pred.get("selectedAction", {}).get("actionType") == ref.get("selectedAction", {}).get("actionType"):
                action_type_hits += 1
            if pred.get("selectedAction", {}).get("taskId") == ref.get("selectedAction", {}).get("taskId"):
                task_hits += 1
            if pred.get("simulatedFeedback", {}).get("wouldAcceptLifeOsRecommendation") == ref.get("simulatedFeedback", {}).get("wouldAcceptLifeOsRecommendation"):
                acceptance_hits += 1
            try:
                satisfaction_abs_err += abs(
                    float(pred.get("simulatedFeedback", {}).get("expectedSatisfaction", 0.0))
                    - float(ref.get("simulatedFeedback", {}).get("expectedSatisfaction", 0.0))
                )
            except Exception:
                satisfaction_abs_err += 1.0

        report = {
            "selected_action_type_accuracy": action_type_hits / len(predictions),
            "selected_task_match_rate": task_hits / len(predictions),
            "acceptance_match_rate": acceptance_hits / len(predictions),
            "mean_abs_satisfaction_error": satisfaction_abs_err / len(predictions),
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "total_samples": len(predictions),
            "parse_errors": parse_errors,
        }
    else:
        jaccard_scores: List[float] = []
        exact_factor_match = 0
        for pred, ref in zip(predictions, references):
            p_vals = pred.get("referencedFactors", []) if isinstance(pred, dict) else []
            r_vals = ref.get("referencedFactors", []) if isinstance(ref, dict) else []
            p_set = {str(v).strip().lower() for v in p_vals if str(v).strip()}
            r_set = {str(v).strip().lower() for v in r_vals if str(v).strip()}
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
    for k, v in report.items():
        if isinstance(v, float):
            print(f"  - {k}: {v:.4f}")
        else:
            print(f"  - {k}: {v}")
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

    temp_dir: Optional[tempfile.TemporaryDirectory] = None
    try:
        train_dataset, eval_dataset, dataset_summary, temp_dir = load_and_validate_dataset(args, tokenizer_for_dataset)
        mode = dataset_summary.get("mode", "persona_root")
        active_schema = OUTPUT_JSON_SCHEMA if mode == "persona_root" else LEGACY_EXPLANATION_SCHEMA
        schema_path = save_output_schema(output_dir, active_schema, mode)
        print(f"  - Active output schema saved to {schema_path}")
    finally:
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
    smoke_test(gguf_path, active_schema, mode=dataset_summary.get("mode", "persona_root"))

    if args.test_after:
        test_model(args, gguf_path, eval_dataset, active_schema, mode=dataset_summary.get("mode", "persona_root"))

    if temp_dir is not None:
        temp_dir.cleanup()

    print("\n" + "=" * 72)
    print(f"Pipeline completed. Final model: {gguf_path}")
    print(f"Dataset summary: {json.dumps(dataset_summary, ensure_ascii=False)}")
    print("=" * 72)


if __name__ == "__main__":
    random.seed(42)
    main()