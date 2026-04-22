"""
Evaluation Pipeline
Compares: Base Model vs SFT Model vs DPO-Aligned Model
Metrics:
  - Reward scores (using trained reward model)
  - ROUGE / BLEU (for factual domains)
  - Win rate (pairwise comparison via reward model)
  - Perplexity
"""

import os
import json
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)
from peft import PeftModel
from datasets import load_dataset
from rouge_score import rouge_scorer
import pandas as pd
from tqdm import tqdm


@dataclass
class EvalConfig:
    base_model_name: str = "mistralai/Mistral-7B-v0.1"
    sft_model_path: str = "./outputs/sft_model"
    dpo_model_path: str = "./outputs/dpo_model"
    reward_model_path: str = "./outputs/reward_model"

    # Eval dataset
    dataset_name: str = "medalpaca/medical_meadow_medqa"
    num_eval_samples: int = 100
    max_new_tokens: int = 256
    temperature: float = 0.7

    output_dir: str = "./outputs/eval_results"


# ─────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────

def load_generator(model_path: str, tokenizer_path: str = None, is_base: bool = False):
    """Load a causal LM for text generation."""
    tp = tokenizer_path or model_path
    tokenizer = AutoTokenizer.from_pretrained(tp)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """Generate a single response from a model."""
    instruction = f"### Instruction:\n{prompt}\n\n### Response:\n"
    inputs = tokenizer(instruction, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only new tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ─────────────────────────────────────────────
# Reward scoring
# ─────────────────────────────────────────────

def load_reward_model(reward_path: str):
    """Load reward model for scoring responses."""
    tokenizer = AutoTokenizer.from_pretrained(reward_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        reward_path,
        num_labels=1,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def score_response(reward_model, reward_tokenizer, prompt: str, response: str) -> float:
    """Get scalar reward score for a (prompt, response) pair."""
    text = f"### Instruction:\n{prompt}\n\n### Response:\n{response}"
    inputs = reward_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(reward_model.device)

    with torch.no_grad():
        score = reward_model(**inputs).logits.squeeze().item()
    return score


# ─────────────────────────────────────────────
# ROUGE scoring
# ─────────────────────────────────────────────

def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for k in scores:
            scores[k].append(result[k].fmeasure)
    return {k: np.mean(v) for k, v in scores.items()}


# ─────────────────────────────────────────────
# Perplexity
# ─────────────────────────────────────────────

def compute_perplexity(model, tokenizer, texts: List[str]) -> float:
    """Compute average perplexity on a list of texts."""
    ppls = []
    for text in tqdm(texts, desc="Computing perplexity"):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        input_ids = inputs["input_ids"].to(model.device)
        with torch.no_grad():
            loss = model(input_ids, labels=input_ids).loss
        ppls.append(torch.exp(loss).item())
    return float(np.mean(ppls))


# ─────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────

def run_evaluation(cfg: EvalConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("[EVAL] Loading evaluation dataset...")
    raw = load_dataset(cfg.dataset_name, split="train")
    eval_samples = raw.select(range(cfg.num_eval_samples))
    prompts = [s.get("instruction", s.get("question", "")) for s in eval_samples]
    references = [s.get("output", s.get("answer", "")) for s in eval_samples]

    print("[EVAL] Loading models...")
    base_model, base_tok = load_generator(cfg.base_model_name, is_base=True)
    sft_model, sft_tok = load_generator(cfg.sft_model_path)
    dpo_model, dpo_tok = load_generator(cfg.dpo_model_path)
    reward_model, reward_tok = load_reward_model(cfg.reward_model_path)

    model_configs = [
        ("base", base_model, base_tok),
        ("sft", sft_model, sft_tok),
        ("dpo", dpo_model, dpo_tok),
    ]

    all_results = {}

    for model_name, model, tokenizer in model_configs:
        print(f"\n[EVAL] Generating responses: {model_name}")
        responses = []
        reward_scores = []

        for prompt in tqdm(prompts, desc=f"{model_name} inference"):
            resp = generate_response(model, tokenizer, prompt, cfg.max_new_tokens, cfg.temperature)
            responses.append(resp)
            score = score_response(reward_model, reward_tok, prompt, resp)
            reward_scores.append(score)

        rouge = compute_rouge(responses, references)
        ppl = compute_perplexity(model, tokenizer, responses[:20])  # PPL on subset

        results = {
            "mean_reward": float(np.mean(reward_scores)),
            "std_reward": float(np.std(reward_scores)),
            "perplexity": ppl,
            **rouge,
            "responses": responses[:10],  # Save first 10 for qualitative analysis
        }
        all_results[model_name] = results
        print(f"  Reward: {results['mean_reward']:.3f} | PPL: {ppl:.2f} | ROUGE-L: {rouge['rougeL']:.3f}")

    # ── Win rate: DPO vs SFT ──
    print("\n[EVAL] Computing win rate: DPO vs SFT")
    dpo_rewards = []
    sft_rewards = []
    for prompt in tqdm(prompts, desc="Win rate"):
        dpo_resp = generate_response(dpo_model, dpo_tok, prompt)
        sft_resp = generate_response(sft_model, sft_tok, prompt)
        dpo_rewards.append(score_response(reward_model, reward_tok, prompt, dpo_resp))
        sft_rewards.append(score_response(reward_model, reward_tok, prompt, sft_resp))

    win_rate = np.mean(np.array(dpo_rewards) > np.array(sft_rewards))
    all_results["win_rate_dpo_vs_sft"] = float(win_rate)
    print(f"  DPO Win Rate vs SFT: {win_rate:.1%}")

    # Save all results
    results_path = os.path.join(cfg.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Save summary table
    summary = pd.DataFrame([
        {
            "Model": name,
            "Mean Reward": all_results[name]["mean_reward"],
            "Perplexity": all_results[name]["perplexity"],
            "ROUGE-1": all_results[name]["rouge1"],
            "ROUGE-L": all_results[name]["rougeL"],
        }
        for name in ["base", "sft", "dpo"]
    ])
    summary_path = os.path.join(cfg.output_dir, "summary_table.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\n[EVAL] Results saved to {cfg.output_dir}")
    print(summary.to_string(index=False))

    return all_results


if __name__ == "__main__":
    cfg = EvalConfig()
    run_evaluation(cfg)
