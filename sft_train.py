"""
SFT (Supervised Fine-Tuning) Training Script
Fine-tunes a small LLM (e.g. GPT-2 / LLaMA-style) on domain-specific instruction data
using HuggingFace Transformers + PEFT (LoRA).
"""

import os
import json
import torch
from dataclasses import dataclass, field
from typing import Optional, List

from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)
import transformers


@dataclass
class SFTConfig:
    # Model
    model_name: str = "mistralai/Mistral-7B-v0.1"  # or "meta-llama/Llama-3.2-3B"
    use_4bit: bool = True                            # QLoRA: quantize to 4-bit
    bnb_4bit_compute_dtype: str = "float16"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Data
    dataset_name: str = "medalpaca/medical_meadow_medqa"  # medical Q&A domain
    max_seq_length: int = 512
    train_split: float = 0.9

    # Training
    output_dir: str = "./outputs/sft_model"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    seed: int = 42


INSTRUCTION_TEMPLATE = """### Instruction:
{instruction}

### Response:
{output}"""


def format_sample(sample):
    """Format dataset sample into instruction-following format."""
    instruction = sample.get("instruction", sample.get("question", ""))
    output = sample.get("output", sample.get("answer", ""))
    return {"text": INSTRUCTION_TEMPLATE.format(instruction=instruction, output=output)}


def load_and_prepare_dataset(cfg: SFTConfig, tokenizer):
    """Load domain dataset and tokenize."""
    print(f"[SFT] Loading dataset: {cfg.dataset_name}")
    raw = load_dataset(cfg.dataset_name, split="train")

    # Format to instruction template
    formatted = raw.map(format_sample, remove_columns=raw.column_names)

    def tokenize(sample):
        tokens = tokenizer(
            sample["text"],
            truncation=True,
            max_length=cfg.max_seq_length,
            padding=False,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = formatted.map(tokenize, remove_columns=["text"])

    # Train / eval split
    split = tokenized.train_test_split(test_size=1 - cfg.train_split, seed=cfg.seed)
    return split["train"], split["test"]


def build_model_and_tokenizer(cfg: SFTConfig):
    """Load base model with optional 4-bit quantization + LoRA adapters."""
    print(f"[SFT] Loading base model: {cfg.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if cfg.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=torch.float16, device_map="auto"
        )

    # Apply LoRA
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


def train_sft(cfg: SFTConfig):
    """Main SFT training loop."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    model, tokenizer = build_model_and_tokenizer(cfg)
    train_ds, eval_ds = load_and_prepare_dataset(cfg, tokenizer)

    print(f"[SFT] Train samples: {len(train_ds)} | Eval samples: {len(eval_ds)}")

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        fp16=True,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_steps=cfg.eval_steps,
        evaluation_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="tensorboard",
        seed=cfg.seed,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, padding=True, pad_to_multiple_of=8
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
    )

    print("[SFT] Starting training...")
    trainer.train()

    print(f"[SFT] Saving model to {cfg.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(cfg.output_dir)

    # Save training config
    with open(os.path.join(cfg.output_dir, "sft_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

    print("[SFT] Training complete!")
    return cfg.output_dir


if __name__ == "__main__":
    cfg = SFTConfig()
    train_sft(cfg)
