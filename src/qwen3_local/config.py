"""Configuration for Qwen3-0.6B deployment."""

import torch

# Model configuration
MODEL_ID = "Qwen/Qwen3-0.6B"

# Device and dtype configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

# Generation defaults (non-thinking mode for validation)
DEFAULT_MAX_NEW_TOKENS = 100
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.8
DEFAULT_TOP_K = 20

# Test configuration
TEST_PROMPT = "The key to effective reasoning is"
DETERMINISTIC_SEED = 42
CONTEXT_TEST_LENGTH = 2048  # modest context test, not pushing to max immediately
