#!/usr/bin/env python3
"""
Baseline full fine-tuning script for Qwen3-0.6B on FineWeb-Edu.

This script demonstrates a complete training pipeline:
- Loads FineWeb-Edu subset from HuggingFace (streaming mode - no disk space needed)
- Tokenizes data on-the-fly with proper formatting
- Fine-tunes all model parameters (full fine-tuning)
- Saves checkpoints and logs metrics
- Designed for single GPU, extensible to multi-GPU

Usage:
    python scripts/train_baseline.py --max_steps 1000 --output_dir ./checkpoints/baseline
"""

import argparse
import os
import sys
from pathlib import Path
import logging
from datetime import datetime

# Add project root to Python path for importing experiments module
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)

from qwen3_local.config import MODEL_ID, DTYPE, DEVICE
from qwen3_local.utils import get_gpu_memory_info

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Qwen3-0.6B on FineWeb-Edu")
    
    # Data arguments
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="Dataset name on HuggingFace Hub"
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        default="sample-10BT",
        help="Dataset configuration (sample-10BT, sample-100BT, sample-350BT)"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=100000,
        help="Maximum number of samples to use (for quick testing)"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="Maximum sequence length for training"
    )
    
    # Training arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints/baseline",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=1000,
        help="Maximum training steps (overrides num_epochs)"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=1,
        help="Number of training epochs (ignored if max_steps is set)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Per-device training batch size"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps (effective batch = batch_size * grad_accum)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=100,
        help="Number of warmup steps"
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Log every N steps"
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps"
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=500,
        help="Evaluate every N steps"
    )
    
    # System arguments
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="qwen3-fineweb-edu",
        help="W&B project name"
    )
    
    # Model architecture modification
    parser.add_argument(
        "--replace_layers",
        type=str,
        default=None,
        help="Replace layers with custom MLP (format: 'start-end', e.g., '10-20')"
    )
    
    return parser.parse_args()


class ProgressLoggingCallback(TrainerCallback):
    """Custom callback for detailed progress logging."""
    
    def __init__(self, total_steps):
        self.total_steps = total_steps
        self.start_time = None
    
    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = datetime.now()
        logging.info("=" * 70)
        logging.info("TRAINING STARTED")
        logging.info(f"Total steps to train: {self.total_steps}")
        logging.info("=" * 70)
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            current_step = state.global_step
            progress_pct = (current_step / self.total_steps) * 100
            
            elapsed = datetime.now() - self.start_time
            steps_per_sec = current_step / elapsed.total_seconds() if elapsed.total_seconds() > 0 else 0
            eta_seconds = (self.total_steps - current_step) / steps_per_sec if steps_per_sec > 0 else 0
            eta_minutes = eta_seconds / 60
            
            logging.info(
                f"Step {current_step}/{self.total_steps} ({progress_pct:.1f}%) | "
                f"Loss: {logs['loss']:.4f} | "
                f"LR: {logs.get('learning_rate', 0):.2e} | "
                f"ETA: {eta_minutes:.1f} min"
            )
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            logging.info("-" * 70)
            logging.info(f"EVALUATION at step {state.global_step}")
            logging.info(f"  Eval Loss: {metrics.get('eval_loss', 'N/A'):.4f}")
            if 'eval_loss' in metrics:
                perplexity = torch.exp(torch.tensor(metrics['eval_loss']))
                logging.info(f"  Eval Perplexity: {perplexity:.2f}")
            logging.info("-" * 70)
    
    def on_save(self, args, state, control, **kwargs):
        logging.info(f"💾 Checkpoint saved at step {state.global_step}")
    
    def on_train_end(self, args, state, control, **kwargs):
        elapsed = datetime.now() - self.start_time
        logging.info("=" * 70)
        logging.info("TRAINING COMPLETED")
        logging.info(f"Total time: {elapsed}")
        logging.info("=" * 70)


def load_and_prepare_dataset(args, tokenizer):
    """Load FineWeb-Edu and prepare for training."""
    logging.info("=" * 70)
    logging.info("DATASET PREPARATION")
    logging.info(f"Dataset: {args.dataset_name}")
    logging.info(f"Configuration: {args.dataset_config}")
    logging.info(f"Max samples: {args.max_samples}")
    logging.info("=" * 70)
    
    # Load dataset
    logging.info("📥 Loading dataset from HuggingFace Hub (streaming mode)...")
    dataset = load_dataset(
        args.dataset_name,
        name=args.dataset_config,
        split="train",
        streaming=True,  # Streaming mode - no disk space needed
    )
    logging.info(f"✓ Dataset stream opened")
    
    # Take subset for quick testing
    if args.max_samples:
        logging.info(f"📊 Taking {args.max_samples} samples from stream...")
        dataset = dataset.take(args.max_samples)
        logging.info(f"✓ Samples limited to {args.max_samples}")
    
    # Split into train/eval (90/10 split)
    logging.info("🔀 Splitting dataset into train/eval (90/10)...")
    
    # For streaming, we need to shuffle then split manually
    dataset_shuffled = dataset.shuffle(seed=args.seed, buffer_size=10000)
    
    # Calculate split sizes
    if args.max_samples:
        train_size = int(0.9 * args.max_samples)
        eval_size = args.max_samples - train_size
    else:
        # For unlimited streaming, use a fixed eval size
        train_size = 90000
        eval_size = 10000
    
    # Split using skip/take
    train_dataset = dataset_shuffled.skip(eval_size)
    eval_dataset = dataset_shuffled.take(eval_size)
    
    logging.info(f"✓ Train samples: ~{train_size}")
    logging.info(f"✓ Eval samples: ~{eval_size}")
    
    # Tokenization function
    def tokenize_function(examples):
        """Tokenize text with proper padding and truncation."""
        # FineWeb-Edu has 'text' field
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,  # DataCollator will handle padding
            return_attention_mask=True,
        )
    
    # Tokenize datasets
    logging.info("🔤 Tokenizing training dataset...")
    tokenized_train = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],  # Remove text column, keep only tokenized data
    )
    
    logging.info("🔤 Tokenizing evaluation dataset...")
    tokenized_eval = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )
    
    logging.info(f"✓ Tokenization complete!")
    logging.info(f"✓ Streaming mode: data will be processed on-the-fly during training")
    
    return tokenized_train, tokenized_eval


def main():
    args = parse_args()
    
    logging.info("\n" + "=" * 70)
    logging.info("QWEN3-0.6B BASELINE TRAINING")
    logging.info("=" * 70)
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Max steps: {args.max_steps}")
    logging.info(f"Batch size: {args.batch_size}")
    logging.info(f"Gradient accumulation: {args.gradient_accumulation_steps}")
    logging.info(f"Learning rate: {args.learning_rate}")
    logging.info("=" * 70)
    
    # Set seed
    logging.info(f"🎲 Setting random seed: {args.seed}")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Print GPU info
    if torch.cuda.is_available():
        gpu_info = get_gpu_memory_info()
        logging.info("\n" + "=" * 70)
        logging.info("GPU MEMORY STATUS")
        logging.info(f"  Total: {gpu_info['total_gb']:.2f} GB")
        logging.info(f"  Free: {gpu_info['free_gb']:.2f} GB")
        logging.info(f"  Allocated: {gpu_info['allocated_gb']:.2f} GB")
        logging.info("=" * 70 + "\n")
    
    # Load tokenizer
    logging.info(f"📚 Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    
    # Set pad token if not set (Qwen models usually use eos_token as pad)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logging.info(f"✓ Set pad_token to eos_token: {tokenizer.eos_token}")
    else:
        logging.info(f"✓ Tokenizer loaded")
    
    # Load and prepare dataset
    train_dataset, eval_dataset = load_and_prepare_dataset(args, tokenizer)
    
    # Load model
    logging.info(f"\n🤖 Loading model: {MODEL_ID}")
    logging.info("⏳ This may take a minute...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        device_map="auto",  # Auto device placement
    )
    logging.info("✓ Model loaded successfully")
    
    # === CUSTOM LAYER REPLACEMENT ===
    if args.replace_layers:
        logging.info("\n" + "=" * 70)
        logging.info("CUSTOM LAYER REPLACEMENT")
        logging.info("=" * 70)
        
        from experiments.layer_surgery_placeholder import Qwen3LayerSurgery
        
        surgery = Qwen3LayerSurgery(model)
        logging.info(f"Model has {surgery.num_layers} layers")
        
        # Parse layer range
        start_layer, end_layer = map(int, args.replace_layers.split('-'))
        layer_range = range(start_layer, end_layer + 1)
        
        logging.info(f"🔧 Replacing layers {start_layer}-{end_layer} with CustomQwen3DecoderLayer (Simple GELU MLP)")
        replaced_count = surgery.replace_with_custom_mlp(layer_range)
        logging.info(f"✓ Successfully replaced {replaced_count} layers")
        logging.info("=" * 70 + "\n")
    # === END OF CUSTOM LAYER REPLACEMENT ===


    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("\n" + "=" * 70)
    logging.info("MODEL INFORMATION")
    logging.info(f"  Total parameters: {total_params:,}")
    logging.info(f"  Trainable parameters: {trainable_params:,}")
    logging.info(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")
    logging.info("=" * 70 + "\n")
    
    # Data collator for language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        
        # Training schedule
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        num_train_epochs=args.num_epochs if args.max_steps <= 0 else 1,
        
        # Batch size and accumulation
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        
        # Optimizer
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        
        # Logging
        logging_dir=f"{args.output_dir}/logs",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to=["tensorboard"] + (["wandb"] if args.use_wandb else []),
        
        # Evaluation
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        
        # Checkpointing
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,  # Keep only last 3 checkpoints
        
        # Performance
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        bf16=True,  # Use bfloat16 for L40S
        bf16_full_eval=True,
        
        # Misc
        seed=args.seed,
        load_best_model_at_end=False,
        metric_for_best_model="loss",
        greater_is_better=False,
        remove_unused_columns=True,
        
        # Disable some features for speed
        push_to_hub=False,
        resume_from_checkpoint=None,
    )
    
    # Initialize W&B if requested
    if args.use_wandb:
        import wandb
        logging.info("🔗 Initializing Weights & Biases...")
        wandb.init(
            project=args.wandb_project,
            name=f"baseline-{args.max_steps}steps",
            config=vars(args),
        )
        logging.info("✓ W&B initialized")
    
    # Initialize Trainer
    logging.info("⚙️  Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[ProgressLoggingCallback(args.max_steps)],
    )
    logging.info("✓ Trainer initialized")
    
    # Print training plan
    effective_batch_size = (
        args.batch_size * args.gradient_accumulation_steps * 
        (torch.cuda.device_count() if torch.cuda.is_available() else 1)
    )
    logging.info("\n" + "=" * 70)
    logging.info("TRAINING PLAN")
    logging.info(f"  Max steps: {args.max_steps}")
    logging.info(f"  Per-device batch size: {args.batch_size}")
    logging.info(f"  Gradient accumulation: {args.gradient_accumulation_steps}")
    logging.info(f"  Effective batch size: {effective_batch_size}")
    logging.info(f"  Learning rate: {args.learning_rate}")
    logging.info(f"  Warmup steps: {args.warmup_steps}")
    logging.info(f"  Max sequence length: {args.max_seq_length}")
    logging.info(f"  Estimated time: {args.max_steps * effective_batch_size // 60} - {args.max_steps * effective_batch_size // 30} minutes")
    logging.info("=" * 70 + "\n")
    
    # Train
    train_result = trainer.train()
    
    # Save final model
    logging.info("\n💾 Saving final model...")
    trainer.save_model(f"{args.output_dir}/final")
    tokenizer.save_pretrained(f"{args.output_dir}/final")
    logging.info(f"✓ Model saved to: {args.output_dir}/final")
    
    # Print training summary
    logging.info("\n" + "=" * 70)
    logging.info("TRAINING SUMMARY")
    logging.info(f"  Total steps: {train_result.global_step}")
    logging.info(f"  Training loss: {train_result.training_loss:.4f}")
    logging.info(f"  Training time: {train_result.metrics['train_runtime']:.2f} seconds ({train_result.metrics['train_runtime']/60:.1f} minutes)")
    logging.info(f"  Samples/second: {train_result.metrics['train_samples_per_second']:.2f}")
    logging.info(f"  Steps/second: {train_result.metrics['train_steps_per_second']:.2f}")
    logging.info("=" * 70 + "\n")
    
    # Final evaluation
    logging.info("📊 Running final evaluation...")
    eval_result = trainer.evaluate()
    logging.info("\n" + "=" * 70)
    logging.info("FINAL EVALUATION RESULTS")
    logging.info(f"  Eval loss: {eval_result['eval_loss']:.4f}")
    logging.info(f"  Eval perplexity: {torch.exp(torch.tensor(eval_result['eval_loss'])):.2f}")
    logging.info("=" * 70 + "\n")
    
    # Save metrics
    logging.info("💾 Saving metrics...")
    metrics_file = Path(args.output_dir) / "final" / "metrics.txt"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w") as f:
        f.write(f"Training Loss: {train_result.training_loss:.4f}\n")
        f.write(f"Eval Loss: {eval_result['eval_loss']:.4f}\n")
        f.write(f"Eval Perplexity: {torch.exp(torch.tensor(eval_result['eval_loss'])):.2f}\n")
        f.write(f"Total Steps: {train_result.global_step}\n")
        f.write(f"Training Time: {train_result.metrics['train_runtime']:.2f}s\n")
    
    logging.info(f"✓ Metrics saved to: {metrics_file}")
    
    if args.use_wandb:
        wandb.finish()
        logging.info("✓ W&B session closed")
    
    logging.info("\n" + "=" * 70)
    logging.info("🎉 ALL DONE! Training pipeline completed successfully.")
    logging.info("=" * 70)


if __name__ == "__main__":
    main()
