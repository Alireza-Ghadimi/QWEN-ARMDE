# Qwen3-0.6B Local Deployment

Minimal, reproducible local deployment and validation setup for Qwen/Qwen3-0.6B on GPU servers.

## Model Overview

- **Model**: Qwen/Qwen3-0.6B
- **Architecture**: Dense (non-MoE) decoder-only transformer
- **Parameters**: 0.6B (0.44B non-embedding)
- **Layers**: 28
- **Hidden size**: 1024
- **Attention heads**: 16 query, 8 key/value (Grouped Query Attention)
- **Head dimension**: 128
- **Vocabulary**: 151,936 tokens
- **Max context**: 32,768 tokens (config supports up to 40,960)
- **Dtype**: bfloat16 (recommended)

## Quick Start

### 1. Get GPU Allocation

```bash
# Adjust time as needed
salloc --account=aip-aghodsib --time=01:00:00 --cpus-per-task=8 --mem=32G --gres=gpu:1
```

### 2. Activate Environment

```bash
cd ~/projects/aip-aghodsib/ghadimi/QWen3/qwen3_0p6b
source .venv/bin/activate
```

### 3. Run Basic Inference

```bash
python scripts/run_inference.py
```

### 4. Run Full Validation Suite

```bash
python scripts/validate_qwen3.py
```

## Project Structure

```
qwen3_0p6b/
├── pyproject.toml          # Project dependencies (managed by uv)
├── README.md               # This file
├── salloc.sh              # GPU allocation helper script
├── src/
│   └── qwen3_local/       # Core utilities
│       ├── __init__.py
│       ├── config.py      # Model/runtime configuration
│       ├── load.py        # Model/tokenizer loading
│       └── utils.py       # Memory/timing utilities
├── scripts/
│   ├── run_inference.py   # Basic inference test
│   ├── validate_qwen3.py  # Comprehensive smoke tests
│   └── train_baseline.py  # Full fine-tuning on FineWeb-Edu
└── experiments/
    └── layer_surgery_placeholder.py  # Future architecture modification utilities

```

## Validation Tests

The `validate_qwen3.py` script runs 7 smoke tests:

1. **Tokenizer Round-Trip**: Encode/decode consistency
2. **Forward Pass**: Shape validation
3. **Basic Generation**: Text generation capability
4. **Deterministic Generation**: Reproducibility check
5. **Memory Usage**: GPU/CPU memory reporting
6. **Context Length**: Modest context handling (~2048 tokens)
7. **Throughput**: Rough tokens/sec benchmark

## Training

### Baseline Fine-Tuning on FineWeb-Edu

The `train_baseline.py` script demonstrates full parameter fine-tuning:

```bash
# Quick test run (~30-60 minutes on L40S)
python scripts/train_baseline.py \
  --max_steps 1000 \
  --batch_size 4 \
  --gradient_accumulation_steps 8 \
  --max_samples 100000 \
  --output_dir ./checkpoints/baseline

# With W&B logging
python scripts/train_baseline.py \
  --max_steps 1000 \
  --use_wandb \
  --wandb_project qwen3-fineweb-edu \
  --output_dir ./checkpoints/baseline
```

**Key Parameters:**
- `--max_steps`: Total training steps (1000 = ~30-60 min)
- `--batch_size`: Per-device batch size (4 works on L40S)
- `--gradient_accumulation_steps`: Effective batch = 4 × 8 = 32
- `--max_samples`: Limit dataset size for quick testing (100K default)
- `--dataset_config`: FineWeb-Edu subset (`sample-10BT`, `sample-100BT`, `sample-350BT`)
- `--max_seq_length`: Maximum sequence length (2048 default)
- `--learning_rate`: Learning rate (2e-5 default)

**What the script does:**
1. Downloads FineWeb-Edu subset from HuggingFace
2. Tokenizes with Qwen3 tokenizer (max 2048 tokens)
3. Splits into train/eval (90/10)
4. Fine-tunes all 0.6B parameters (full fine-tuning, not LoRA)
5. Saves checkpoints every 500 steps
6. Logs to TensorBoard (+ W&B if `--use_wandb`)
7. Saves final model to `{output_dir}/final/`

**Memory requirements:**
- Model: ~1.2GB (bfloat16)
- Optimizer states (Adam): ~2.4GB
- Gradients: ~1.2GB
- Activations: ~2-4GB (depends on batch size)
- **Total: ~7-9GB** (fits comfortably on L40S 44GB)

**Expected outputs:**
```
checkpoints/baseline/
├── checkpoint-500/     # Intermediate checkpoint
├── checkpoint-1000/    # Final checkpoint
├── final/              # Final saved model
│   ├── model.safetensors
│   ├── config.json
│   ├── tokenizer.json
│   └── metrics.txt
└── logs/               # TensorBoard logs
```

**View training logs:**
```bash
# TensorBoard
tensorboard --logdir checkpoints/baseline/logs --port 6006

# Then open browser to: http://localhost:6006
```

**Load trained model:**
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "./checkpoints/baseline/final",
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("./checkpoints/baseline/final")
```

## Environment Details

- **Python**: 3.12
- **PyTorch**: 2.11.0+cu128 (CUDA 12.8)
- **Transformers**: ≥5.5.4 (requires ≥4.51.0 for Qwen3 support)
- **Device**: NVIDIA L40S (44GB VRAM, compute capability 8.9)
- **Dtype**: bfloat16 (native support confirmed)

## Dependencies

Managed via `pyproject.toml`:

```toml
dependencies = [
  "torch",                 # CUDA 12.8 build via pytorch-cu128 index
  "torchvision",
  "torchaudio",
  "transformers>=4.51.0",  # Qwen3 support
  "accelerate",            # Device placement helpers
  "safetensors",           # Model format
  "huggingface_hub",       # Model downloads
  "sentencepiece",         # Tokenizer backend
  "psutil",                # Memory reporting
  "datasets",              # Dataset loading for training
  "tensorboard",           # Training logging
  "wandb",                 # Optional W&B integration
  "tqdm",                  # Progress bars
]
```

To sync environment:

```bash
uv sync --no-install-project
```

## Future Architecture Modifications

For later transformer layer replacement or inspection:

1. See `experiments/layer_surgery_placeholder.py` for utilities
2. Key access path for Qwen3ForCausalLM:
   - `model.model.layers[i]` → Qwen3DecoderLayer at index i
   - `model.model.layers[i].self_attn` → Qwen3Attention
   - `model.model.layers[i].mlp` → Qwen3MLP

3. Upstream implementation:
   - [modeling_qwen3.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
   - Classes: `Qwen3ForCausalLM`, `Qwen3Model`, `Qwen3DecoderLayer`, `Qwen3Attention`, `Qwen3MLP`

## Troubleshooting

### CUDA Version Mismatch

If you see:
```
UserWarning: The NVIDIA driver on your system is too old
```

The PyTorch wheel CUDA version doesn't match your driver. Check:

```bash
nvidia-smi  # Look for "CUDA Version: X.Y"
```

Then update `pyproject.toml` index to match (e.g., `pytorch-cu128` for CUDA 12.8).

### Out of Memory

The 0.6B model in bfloat16 uses roughly:
- Model weights: ~1.2 GB
- KV cache (varies with sequence length)
- Activation memory during generation

For L40S (44GB), memory should not be a constraint. If OOM occurs:
- Reduce batch size (currently 1)
- Reduce context length
- Reduce `max_new_tokens`

### Login Node vs Compute Node

Always run GPU-dependent scripts on a compute node with GPU allocation, not the login node.

## References

- Model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Transformers docs: https://huggingface.co/docs/transformers/model_doc/qwen3
- Qwen3 GitHub: https://github.com/QwenLM/qwen3
- Implementation: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py
