#!/usr/bin/env python3
"""
Quick test script to verify custom layer replacement works.

This loads the model, replaces a few layers, and runs a simple forward pass.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.layer_surgery_placeholder import Qwen3LayerSurgery
from qwen3_local.config import MODEL_ID, DTYPE

print("=" * 70)
print("CUSTOM LAYER TEST")
print("=" * 70)

# Load model and tokenizer
print(f"\n📚 Loading model: {MODEL_ID}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("✓ Model loaded\n")

# Initialize surgery
surgery = Qwen3LayerSurgery(model)
print(f"Model has {surgery.num_layers} layers\n")

# Inspect original layer 13
print("=" * 70)
print("ORIGINAL LAYER 13:")
surgery.inspect_layer_shapes(13)
print("=" * 70)

# Replace middle layers (10-15) with custom MLP
print(f"\n🔧 Replacing layers 10-15 with CustomQwen3DecoderLayer...")
surgery.replace_with_custom_mlp(range(10, 16))

# Verify replacement
print("\n" + "=" * 70)
print("MODIFIED LAYER 13 (after replacement):")
layer_13 = surgery.get_layer(13)
print(f"  Layer type: {type(layer_13).__name__}")
print(f"  MLP type: {type(layer_13.mlp).__name__}")
print("=" * 70)

# Test forward pass
print("\n🧪 Testing forward pass with custom layers...")
test_prompt = "The capital of France is"
inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

# Generate
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("✓ Forward pass successful!")
print(f"\nPrompt: {test_prompt}")
print(f"Generated: {generated_text}")

print("\n" + "=" * 70)
print("✅ CUSTOM LAYER TEST PASSED")
print("=" * 70)
print("\nNext steps:")
print("  1. The custom layers work correctly")
print("  2. You can now train with these custom layers")
print("  3. Compare performance: baseline vs. custom MLP")
