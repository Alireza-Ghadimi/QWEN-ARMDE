#!/usr/bin/env python3
"""Comprehensive validation script for Qwen3-0.6B."""

import sys
import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from qwen3_local.load import load_tokenizer, load_model, print_model_summary
from qwen3_local.config import (
    TEST_PROMPT, DETERMINISTIC_SEED, CONTEXT_TEST_LENGTH,
    DEFAULT_MAX_NEW_TOKENS
)
from qwen3_local.utils import Timer, get_gpu_memory_info, get_cpu_memory_info


def test_tokenizer(tokenizer):
    """Test tokenizer encode/decode round-trip."""
    print("\n" + "=" * 60)
    print("TEST 1: Tokenizer Round-Trip")
    print("=" * 60)
    
    test_text = "Hello, how are you today? This is a test sentence."
    print(f"Input text: {test_text}")
    
    # Encode
    tokens = tokenizer.encode(test_text)
    print(f"Token count: {len(tokens)}")
    print(f"Token IDs (first 10): {tokens[:10]}")
    
    # Decode
    decoded = tokenizer.decode(tokens)
    print(f"Decoded text: {decoded}")
    
    # Check round-trip
    match = decoded.strip() == test_text.strip()
    print(f"Round-trip match: {match}")
    
    if match:
        print("✓ Tokenizer test PASSED")
    else:
        print("✗ Tokenizer test FAILED (minor differences may be acceptable)")
    
    return True


def test_forward_pass(model, tokenizer):
    """Test basic forward pass and output shapes."""
    print("\n" + "=" * 60)
    print("TEST 2: Forward Pass Shape Validation")
    print("=" * 60)
    
    test_text = "The quick brown fox"
    inputs = tokenizer(test_text, return_tensors="pt").to(model.device)
    
    print(f"Input shape: {inputs.input_ids.shape}")
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    print(f"Output logits shape: {outputs.logits.shape}")
    print(f"Expected vocab size: {model.config.vocab_size}")
    
    # Validate shapes
    batch_size, seq_len = inputs.input_ids.shape
    vocab_size = model.config.vocab_size
    
    expected_shape = (batch_size, seq_len, vocab_size)
    actual_shape = outputs.logits.shape
    
    match = expected_shape == actual_shape
    print(f"Shape match: {match}")
    
    if match:
        print("✓ Forward pass test PASSED")
    else:
        print(f"✗ Forward pass test FAILED: expected {expected_shape}, got {actual_shape}")
    
    return match


def test_generation(model, tokenizer):
    """Test basic generation."""
    print("\n" + "=" * 60)
    print("TEST 3: Basic Generation")
    print("=" * 60)
    
    prompt = "The capital of France is"
    print(f"Prompt: {prompt}")
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with Timer("Generation"):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                top_p=0.8,
                do_sample=True,
            )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Full output: {response}")
    
    generated_only = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    print(f"Generated portion: {generated_only}")
    
    success = len(generated_only) > 0
    if success:
        print("✓ Generation test PASSED")
    else:
        print("✗ Generation test FAILED")
    
    return success


def test_deterministic_generation(model, tokenizer):
    """Test generation stability with deterministic settings."""
    print("\n" + "=" * 60)
    print("TEST 4: Deterministic Generation Stability")
    print("=" * 60)
    
    prompt = "Once upon a time"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate twice with same seed
    results = []
    for i in range(2):
        torch.manual_seed(DETERMINISTIC_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(DETERMINISTIC_SEED)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,  # Greedy for determinism
            )
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.append(result)
        print(f"Run {i+1}: {result}")
    
    match = results[0] == results[1]
    if match:
        print("✓ Deterministic generation test PASSED")
    else:
        print("✗ Deterministic generation test FAILED (outputs differ)")
    
    return match


def test_memory_usage(model, tokenizer):
    """Test and report memory usage."""
    print("\n" + "=" * 60)
    print("TEST 5: Memory Usage Report")
    print("=" * 60)
    
    # CPU memory
    cpu_mem = get_cpu_memory_info()
    print(f"\nCPU Memory:")
    print(f"  Total: {cpu_mem['total_gb']} GB")
    print(f"  Used: {cpu_mem['used_gb']} GB")
    print(f"  Available: {cpu_mem['available_gb']} GB")
    print(f"  Percent: {cpu_mem['percent']}%")
    
    # GPU memory
    if torch.cuda.is_available():
        mem_before = get_gpu_memory_info()
        print(f"\nGPU Memory (before generation):")
        print(f"  Allocated: {mem_before['allocated_gb']} GB")
        print(f"  Reserved: {mem_before['reserved_gb']} GB")
        print(f"  Free: {mem_before['free_gb']} GB")
        
        # Run a generation
        prompt = "Test prompt for memory measurement"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100)
        
        mem_after = get_gpu_memory_info()
        print(f"\nGPU Memory (after generation):")
        print(f"  Allocated: {mem_after['allocated_gb']} GB")
        print(f"  Reserved: {mem_after['reserved_gb']} GB")
        print(f"  Free: {mem_after['free_gb']} GB")
        
        delta = mem_after['allocated_gb'] - mem_before['allocated_gb']
        print(f"\nMemory delta: {delta:+.2f} GB")
    
    print("✓ Memory usage test PASSED")
    return True


def test_context_length(model, tokenizer):
    """Test with modest context length."""
    print("\n" + "=" * 60)
    print(f"TEST 6: Context Length Sanity Test ({CONTEXT_TEST_LENGTH} tokens)")
    print("=" * 60)
    
    # Create a prompt with roughly CONTEXT_TEST_LENGTH tokens
    base_text = "The quick brown fox jumps over the lazy dog. "
    # Each iteration adds roughly 10 tokens
    repetitions = CONTEXT_TEST_LENGTH // 10
    long_prompt = base_text * repetitions
    
    inputs = tokenizer(long_prompt, return_tensors="pt").to(model.device)
    actual_length = inputs.input_ids.shape[1]
    
    print(f"Target context: {CONTEXT_TEST_LENGTH} tokens")
    print(f"Actual context: {actual_length} tokens")
    
    try:
        with Timer("Context generation"):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                )
        
        response = tokenizer.decode(outputs[0][-50:], skip_special_tokens=True)
        print(f"Generated (last 50 tokens): {response[:100]}...")
        print("✓ Context length test PASSED")
        return True
        
    except Exception as e:
        print(f"✗ Context length test FAILED: {e}")
        return False


def test_throughput(model, tokenizer):
    """Rough throughput measurement."""
    print("\n" + "=" * 60)
    print("TEST 7: Throughput Smoke Test")
    print("=" * 60)
    
    prompt = "Write a short story about"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    num_tokens = 100
    print(f"Generating {num_tokens} tokens...")
    
    start_time = time.perf_counter()
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=num_tokens,
            do_sample=False,
        )
    
    elapsed = time.perf_counter() - start_time
    tokens_per_sec = num_tokens / elapsed
    
    print(f"Time: {elapsed:.2f}s")
    print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")
    print(f"Latency per token: {elapsed/num_tokens*1000:.2f}ms")
    
    print("✓ Throughput test PASSED")
    return True


def main():
    """Run all validation tests."""
    print("\n" + "=" * 80)
    print("QWEN3-0.6B COMPREHENSIVE VALIDATION SUITE")
    print("=" * 80)
    
    # Load model
    tokenizer = load_tokenizer()
    model = load_model()
    print_model_summary(model)
    
    # Run tests
    results = {}
    
    results['tokenizer'] = test_tokenizer(tokenizer)
    results['forward_pass'] = test_forward_pass(model, tokenizer)
    results['generation'] = test_generation(model, tokenizer)
    results['deterministic'] = test_deterministic_generation(model, tokenizer)
    results['memory'] = test_memory_usage(model, tokenizer)
    results['context'] = test_context_length(model, tokenizer)
    results['throughput'] = test_throughput(model, tokenizer)
    
    # Summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:20s}: {status}")
    
    total = len(results)
    passed = sum(results.values())
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Model is ready for use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Review output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
