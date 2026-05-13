"""
LLM Fine-Tuning Pipeline with LoRA/QLoRA
Supports: Mistral, Llama-2, Falcon, GPT-NeoX architectures
"""

import argparse
import torch
import wandb
from dataclasses import dataclass, field
from typing import List, Optional

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset


@dataclass
class TrainingConfig:
    model_name: str = "mistralai/Mistral-7B-v0.1"
    dataset: str = "tatsu-lab/alpaca"
    output_dir: str = "./checkpoints"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    use_4bit: bool = True
    use_nested_quant: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    max_seq_length: int = 2048
    num_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    eval_steps: int = 200
    save_steps: int = 200
    logging_steps: int = 10
    wandb_project: str = "llm-finetuning"


def get_bnb_config(cfg: TrainingConfig) -> Optional[BitsAndBytesConfig]:
    """Build BitsAndBytes quantization config."""
    if not cfg.use_4bit:
        return None
    compute_dtype = getattr(torch, cfg.bnb_4bit_compute_dtype)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.use_nested_quant,
    )


def load_model_and_tokenizer(cfg: TrainingConfig):
    """Load model with optional quantization and LoRA adapters."""
    bnb_config = get_bnb_config(cfg)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def format_alpaca_prompt(example: dict) -> str:
    """Format Alpaca-style instruction tuning examples."""
    if example.get("input"):
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )


def load_dataset_for_training(cfg: TrainingConfig, tokenizer):
    """Load and preprocess dataset."""
    dataset = load_dataset(cfg.dataset, split="train")

    if "alpaca" in cfg.dataset:
        dataset = dataset.map(
            lambda x: {"text": format_alpaca_prompt(x)},
            remove_columns=dataset.column_names,
        )

    dataset = dataset.train_test_split(test_size=0.05, seed=42)
    return dataset["train"], dataset["test"]


def train(cfg: TrainingConfig):
    """Main training function."""
    wandb.init(project=cfg.wandb_project, config=cfg.__dict__)

    model, tokenizer = load_model_and_tokenizer(cfg)
    train_dataset, eval_dataset = load_dataset_for_training(cfg, tokenizer)

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        optim="paged_adamw_32bit",
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        evaluation_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        logging_steps=cfg.logging_steps,
        fp16=False,
        bf16=True,
        max_grad_norm=0.3,
        group_by_length=True,
        report_to="wandb",
        load_best_model_at_end=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        packing=False,
    )

    print("Starting training...")
    trainer.train()

    final_path = f"{cfg.output_dir}/final"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)

    wandb.finish()
    print(f"Training complete. Model saved to {final_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="LLM Fine-Tuning with LoRA/QLoRA")
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca")
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--use_4bit", action="store_true", default=True)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = TrainingConfig(
        model_name=args.model_name,
        dataset=args.dataset,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_4bit=args.use_4bit,
        max_seq_length=args.max_seq_length,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
    )
    train(cfg)
