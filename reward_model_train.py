"""
Reward Model Training
Trains a reward model on human preference pairs (chosen vs rejected responses).
This is Step 2 of the RLHF pipeline.
"""

import os
import json
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional, Dict, List

from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    PreTrainedTokenizerBase,
)
from peft import LoraConfig, get_peft_model, TaskType
import numpy as np
from scipy.stats import spearmanr


@dataclass
class RewardModelConfig:
    # Use SFT model as base for reward model
    base_model_path: str = "./outputs/sft_model"
    output_dir: str = "./outputs/reward_model"

    # Dataset with preference pairs
    # HH-RLHF: contains chosen/rejected human-preference pairs
    dataset_name: str = "Anthropic/hh-rlhf"
    max_length: int = 512

    # Training
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 4
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    eval_steps: int = 100
    seed: int = 42

    # LoRA for reward model
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16


class RewardDataCollator:
    """Collates chosen/rejected pairs for reward model training."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, samples: List[Dict]) -> Dict[str, torch.Tensor]:
        chosen_input_ids, chosen_masks = [], []
        rejected_input_ids, rejected_masks = [], []

        for s in samples:
            chosen = self.tokenizer(
                s["chosen"],
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            rejected = self.tokenizer(
                s["rejected"],
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            chosen_input_ids.append(chosen["input_ids"])
            chosen_masks.append(chosen["attention_mask"])
            rejected_input_ids.append(rejected["input_ids"])
            rejected_masks.append(rejected["attention_mask"])

        return {
            "chosen_input_ids": torch.cat(chosen_input_ids),
            "chosen_attention_mask": torch.cat(chosen_masks),
            "rejected_input_ids": torch.cat(rejected_input_ids),
            "rejected_attention_mask": torch.cat(rejected_masks),
        }


class RewardTrainer(Trainer):
    """Custom Trainer using Bradley-Terry preference loss."""

    def compute_loss(self, model, inputs, return_outputs=False):
        chosen_rewards = model(
            input_ids=inputs["chosen_input_ids"],
            attention_mask=inputs["chosen_attention_mask"],
        ).logits

        rejected_rewards = model(
            input_ids=inputs["rejected_input_ids"],
            attention_mask=inputs["rejected_attention_mask"],
        ).logits

        # Bradley-Terry loss: log-sigmoid of reward difference
        # Encourages chosen reward > rejected reward
        loss = -torch.nn.functional.logsigmoid(chosen_rewards - rejected_rewards).mean()

        if return_outputs:
            return loss, {"chosen_rewards": chosen_rewards, "rejected_rewards": rejected_rewards}
        return loss


def compute_reward_metrics(eval_pred):
    """Compute accuracy of reward model: how often chosen > rejected."""
    chosen_rewards, rejected_rewards = eval_pred.predictions
    accuracy = np.mean(chosen_rewards > rejected_rewards)
    reward_margin = np.mean(chosen_rewards - rejected_rewards)
    return {
        "accuracy": accuracy,
        "reward_margin": reward_margin,
    }


def train_reward_model(cfg: RewardModelConfig):
    """Train reward model on preference pairs."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    print(f"[RM] Loading tokenizer from: {cfg.base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_path)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"[RM] Loading base model for reward modeling")
    # num_labels=1 → single scalar reward output
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model_path,
        num_labels=1,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if cfg.use_lora:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            task_type=TaskType.SEQ_CLS,
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    print(f"[RM] Loading preference dataset: {cfg.dataset_name}")
    dataset = load_dataset(cfg.dataset_name)
    train_ds = dataset["train"]
    eval_ds = dataset["test"].select(range(min(1000, len(dataset["test"]))))

    collator = RewardDataCollator(tokenizer, cfg.max_length)

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        fp16=True,
        logging_steps=cfg.logging_steps,
        eval_steps=cfg.eval_steps,
        evaluation_strategy="steps",
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="tensorboard",
        seed=cfg.seed,
    )

    trainer = RewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    print("[RM] Training reward model...")
    trainer.train()

    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    with open(os.path.join(cfg.output_dir, "rm_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

    print(f"[RM] Reward model saved to {cfg.output_dir}")
    return cfg.output_dir


if __name__ == "__main__":
    cfg = RewardModelConfig()
    train_reward_model(cfg)
