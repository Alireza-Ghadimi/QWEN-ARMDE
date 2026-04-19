#!/usr/bin/env python3
"""Basic inference script for Qwen3-0.6B."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from qwen3_local.load import load_tokenizer, load_model, print_model_summary
from qwen3_local.config import TEST_PROMPT, DEFAULT_MAX_NEW_TOKENS
from qwen3_local.utils import Timer, get_gpu_memory_info


def main():
    """Run basic inference test."""
    print("\n" + "=" * 60)
    print("QWEN3-0.6B BASIC INFERENCE TEST")
    print("=" * 60 + "\n")
    
    # Load tokenizer and model
    tokenizer = load_tokenizer()
    model = load_model()
    
    # Print model summary
    print_model_summary(model)
    
    # Prepare input
    prompt = TEST_PROMPT
    print(f"Prompt: {prompt}")
    
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False  # Non-thinking mode for simplicity
    )
    
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    print(f"\nInput tokens: {inputs.input_ids.shape[1]}")
    
    # Generate
    print(f"\nGenerating (max_new_tokens={DEFAULT_MAX_NEW_TOKENS})...")
    with Timer("Generation"):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                do_sample=True,
            )
    
    # Decode
    generated_ids = outputs[0][len(inputs.input_ids[0]):]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    print("\n" + "=" * 60)
    print("RESPONSE")
    print("=" * 60)
    print(response)
    print("=" * 60 + "\n")
    
    # Memory info
    if torch.cuda.is_available():
        mem_info = get_gpu_memory_info()
        print(f"GPU Memory after generation:")
        print(f"  Allocated: {mem_info['allocated_gb']} GB")
        print(f"  Reserved: {mem_info['reserved_gb']} GB")
    
    print("\n✓ Inference test completed successfully")


if __name__ == "__main__":
    main()
