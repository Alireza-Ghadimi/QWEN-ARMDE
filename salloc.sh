#!/bin/bash
# GPU allocation script for Qwen3-0.6B deployment
# Adjust --time as needed for your workflow

salloc --account=aip-aghodsib --time=00:30:00 --cpus-per-task=8 --mem=32G --gres=gpu:1

# After allocation, activate environment:
# source ~/projects/aip-aghodsib/ghadimi/QWen3/qwen3_0p6b/.venv/bin/activate