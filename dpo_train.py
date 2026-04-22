"""
DPO (Direct Preference Optimization) Training
Modern RLHF alignment WITHOUT needing a PPO loop.
Uses the TRL library's DPOTrainer.

DPO directly optimizes the policy to prefer "chosen" responses
over "rejected" responses using a closed-form objective derived
from the RLHF reward maximization problem.

Paper: https://arxiv.org/abs/2305.18290
"""

import os
import json
import torch
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
    TaskType,
)
from trl import DPOTrainer, DPOConfig


@dataclass
class DPOTrainingConfig:
    # SFT model as the policy (reference and trained)
    sft_model_path: str = "./outputs/sft_model"
    output_dir: str = "./outputs/dpo_model"

    # Preference dataset
    dataset_name: str = "Anthropic/hh-rlhf"
    max_length: int = 512
    max_prompt_length: int = 256

    # DPO hyperparams
    beta: float = 0.1           # KL penalty coefficient (lower = more drift from SFT)
    loss_type: str = "sigmoid"  # Options: sigmoid, hinge, ipo, kto_pair

    # Training
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    eval_steps: int = 100
    use_4bit: bool = True
    seed: int = 42

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )


def format_preference_dataset(dataset, tokenizer):
    """
    Transform raw preference dataset into DPO format:
    Each sample needs: prompt, chosen, rejected
    """
    def split_prompt_response(text: str):
        """Split HH-RLHF format into prompt and response."""
        # HH-RLHF format: "\n\nHuman: ...\n\nAssistant: ..."
        if "\n\nAssistant:" in text:
            parts = text.rsplit("\n\nAssistant:", 1)
            return parts[0] + "\n\nAssistant:", parts[1].strip()
        return text, ""

    def format_sample(sample):
        prompt, chosen_response = split_prompt_response(sample["chosen"])
        _, rejected_response = split_prompt_response(sample["rejected"])
        return {
            "prompt": prompt,
            "chosen": chosen_response,
            "rejected": rejected_response,
        }

    return dataset.map(format_sample, remove_columns=dataset.column_names)


def build_model_for_dpo(cfg: DPOTrainingConfig):
    """Load SFT model with LoRA for DPO fine-tuning."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # DPO requires left padding

    if cfg.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.sft_model_path,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.sft_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    return model, tokenizer


def train_dpo(cfg: DPOTrainingConfig):
    """Main DPO training loop."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    model, tokenizer = build_model_for_dpo(cfg)

    print(f"[DPO] Loading preference dataset: {cfg.dataset_name}")
    raw = load_dataset(cfg.dataset_name)
    train_ds = format_preference_dataset(raw["train"], tokenizer)
    eval_ds = format_preference_dataset(
        raw["test"].select(range(min(500, len(raw["test"])))), tokenizer
    )

    print(f"[DPO] Train: {len(train_ds)} | Eval: {len(eval_ds)}")
    print(f"[DPO] Using beta={cfg.beta}, loss_type={cfg.loss_type}")

    dpo_config = DPOConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        fp16=True,
        logging_steps=cfg.logging_steps,
        eval_steps=cfg.eval_steps,
        evaluation_strategy="steps",
        beta=cfg.beta,
        loss_type=cfg.loss_type,
        max_length=cfg.max_length,
        max_prompt_length=cfg.max_prompt_length,
        save_total_limit=2,
        report_to="tensorboard",
        seed=cfg.seed,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,   # None = use frozen copy of initial model as reference
        args=dpo_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
    )

    print("[DPO] Starting DPO training...")
    trainer.train()

    print(f"[DPO] Saving aligned model to {cfg.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(cfg.output_dir)

    with open(os.path.join(cfg.output_dir, "dpo_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

    print("[DPO] DPO alignment complete!")
    return cfg.output_dir


if __name__ == "__main__":
    cfg = DPOTrainingConfig()
    train_dpo(cfg)
