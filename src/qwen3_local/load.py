"""Model and tokenizer loading utilities."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .config import MODEL_ID, DEVICE, DTYPE
from .utils import get_gpu_memory_info, Timer


def load_tokenizer():
    """Load Qwen3-0.6B tokenizer."""
    print(f"Loading tokenizer from {MODEL_ID}...")
    with Timer("Tokenizer load"):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return tokenizer


def load_model():
    """Load Qwen3-0.6B model."""
    print(f"Loading model from {MODEL_ID}...")
    print(f"Target device: {DEVICE}")
    print(f"Target dtype: {DTYPE}")
    
    with Timer("Model load"):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            device_map=DEVICE if DEVICE == "cuda" else None,
        )
        
        if DEVICE == "cpu":
            model = model.to(DEVICE)
    
    return model


def print_model_summary(model):
    """Print detailed model summary."""
    config = model.config
    
    print("\n" + "=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Class name: {model.__class__.__name__}")
    print(f"Architecture: {config.model_type}")
    print(f"Number of layers: {config.num_hidden_layers}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Intermediate size: {config.intermediate_size}")
    print(f"Number of attention heads: {config.num_attention_heads}")
    print(f"Number of KV heads: {config.num_key_value_heads}")
    print(f"Head dimension: {getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)}")
    print(f"Vocabulary size: {config.vocab_size}")
    print(f"Max position embeddings: {config.max_position_embeddings}")
    print(f"RMS norm epsilon: {config.rms_norm_eps}")
    print(f"Use sliding window: {config.use_sliding_window}")
    
    # Check first parameter for actual dtype and device
    first_param = next(model.parameters())
    print(f"\nActual dtype: {first_param.dtype}")
    print(f"Actual device: {first_param.device}")
    
    # Memory info
    if torch.cuda.is_available():
        mem_info = get_gpu_memory_info()
        print(f"\nGPU Memory:")
        print(f"  Allocated: {mem_info['allocated_gb']} GB")
        print(f"  Reserved: {mem_info['reserved_gb']} GB")
        print(f"  Total: {mem_info['total_gb']} GB")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Parameters (billions): {total_params / 1e9:.2f}B")
    print("=" * 60 + "\n")
