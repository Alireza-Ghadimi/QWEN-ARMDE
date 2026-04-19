"""Placeholder for future model architecture experiments."""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from typing import Optional, Tuple


class SimpleMLPLayer(nn.Module):
    """
    Simplified MLP layer to replace Qwen3's default SwiGLU MLP.
    
    This is a basic 2-layer MLP with GELU activation instead of SwiGLU.
    Useful for experiments comparing different MLP architectures.
    """
    
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        # Simple 2-layer MLP: hidden -> intermediate -> hidden
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.GELU()  # Standard GELU instead of SwiGLU
    
    def forward(self, x):
        # Up projection + activation
        hidden = self.act_fn(self.up_proj(x))
        # Down projection
        return self.down_proj(hidden)


class CustomQwen3DecoderLayer(nn.Module):
    """
    Custom decoder layer that replaces Qwen3's MLP with a simpler version.
    
    This layer:
    - Keeps the original Qwen3Attention module
    - Replaces the SwiGLU MLP with a simple 2-layer GELU MLP
    - Maintains all other components (layernorms, residual connections)
    
    Compatible with Qwen3ForCausalLM - can be directly swapped in.
    """
    
    def __init__(self, original_layer):
        """
        Initialize from an existing Qwen3DecoderLayer.
        
        Args:
            original_layer: Original Qwen3DecoderLayer to copy attention from
        """
        super().__init__()
        
        # Copy attention module and layernorms from original
        self.self_attn = original_layer.self_attn
        self.input_layernorm = original_layer.input_layernorm
        self.post_attention_layernorm = original_layer.post_attention_layernorm
        
        # Replace MLP with simplified version
        config = original_layer.mlp.config if hasattr(original_layer.mlp, 'config') else None
        if config is None:
            # Infer config from layer shapes
            class SimpleConfig:
                pass
            config = SimpleConfig()
            config.hidden_size = original_layer.mlp.down_proj.in_features
            config.intermediate_size = original_layer.mlp.gate_proj.out_features
        
        self.mlp = SimpleMLPLayer(config)
        
        print(f"  ✓ Created CustomQwen3DecoderLayer (Simple MLP with GELU)")
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values = None,
        use_cache: bool | None = False,
        position_embeddings = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass matching Qwen3DecoderLayer signature.
        Returns a single tensor (not a tuple).
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        
        # Fully Connected (MLP)
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states


class Qwen3LayerSurgery:
    """
    Utility class for inspecting and modifying Qwen3 transformer layers.
    
    This is a placeholder for future architecture modification experiments.
    When you need to replace or modify middle transformer blocks, this is
    where that logic should live.
    
    Key access paths for Qwen3ForCausalLM:
    - model.model.layers[i] -> Qwen3DecoderLayer at index i
    - model.model.layers[i].self_attn -> Qwen3Attention
    - model.model.layers[i].mlp -> Qwen3MLP
    - model.model.layers[i].input_layernorm -> Qwen3RMSNorm
    - model.model.layers[i].post_attention_layernorm -> Qwen3RMSNorm
    
    Upstream implementation reference:
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py
    """
    
    def __init__(self, model: AutoModelForCausalLM):
        """
        Initialize with a loaded Qwen3ForCausalLM model.
        
        Args:
            model: Loaded Qwen3ForCausalLM instance
        """
        self.model = model
        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
    
    def get_layer(self, layer_idx: int):
        """
        Get a specific decoder layer.
        
        Args:
            layer_idx: Layer index (0 to num_layers-1)
        
        Returns:
            Qwen3DecoderLayer instance
        """
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"Layer index {layer_idx} out of range [0, {self.num_layers})")
        
        return self.model.model.layers[layer_idx]
    
    def get_attention(self, layer_idx: int):
        """Get the attention module from a specific layer."""
        return self.get_layer(layer_idx).self_attn
    
    def get_mlp(self, layer_idx: int):
        """Get the MLP module from a specific layer."""
        return self.get_layer(layer_idx).mlp
    
    def inspect_layer_shapes(self, layer_idx: int):
        """
        Print detailed shape information for a specific layer.
        
        Args:
            layer_idx: Layer index to inspect
        """
        layer = self.get_layer(layer_idx)
        
        print(f"\nLayer {layer_idx} Architecture:")
        print(f"  Attention Q proj: {layer.self_attn.q_proj.weight.shape}")
        print(f"  Attention K proj: {layer.self_attn.k_proj.weight.shape}")
        print(f"  Attention V proj: {layer.self_attn.v_proj.weight.shape}")
        print(f"  Attention O proj: {layer.self_attn.o_proj.weight.shape}")
        print(f"  MLP gate proj: {layer.mlp.gate_proj.weight.shape}")
        print(f"  MLP up proj: {layer.mlp.up_proj.weight.shape}")
        print(f"  MLP down proj: {layer.mlp.down_proj.weight.shape}")
        print(f"  Input layernorm: {layer.input_layernorm.weight.shape}")
        print(f"  Post-attn layernorm: {layer.post_attention_layernorm.weight.shape}")
    
    def replace_layer(self, layer_idx: int, new_layer):
        """
        Replace a complete decoder layer (advanced use).
        
        Args:
            layer_idx: Layer index to replace
            new_layer: New Qwen3DecoderLayer instance
        
        Warning: This is an advanced operation. Ensure the new layer
        has compatible shapes and configuration.
        """
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"Layer index {layer_idx} out of range")
        
        self.model.model.layers[layer_idx] = new_layer
        print(f"✓ Replaced layer {layer_idx}")
    
    def inject_hook(self, layer_idx: int, hook_fn, hook_type="forward"):
        """
        Inject a forward or backward hook into a layer.
        
        Args:
            layer_idx: Layer index
            hook_fn: Hook function
            hook_type: "forward" or "backward"
        
        Returns:
            Hook handle (save this to remove the hook later)
        """
        layer = self.get_layer(layer_idx)
        
        if hook_type == "forward":
            handle = layer.register_forward_hook(hook_fn)
        elif hook_type == "backward":
            handle = layer.register_full_backward_hook(hook_fn)
        else:
            raise ValueError(f"Unknown hook type: {hook_type}")
        
        return handle
    
    def replace_with_custom_mlp(self, layer_indices):
        """
        Replace specified layers with CustomQwen3DecoderLayer (simple MLP).
        
        Args:
            layer_indices: List of layer indices to replace, or tuple (start, end)
        
        Example:
            # Replace layers 10-20
            surgery.replace_with_custom_mlp(range(10, 21))
            
            # Replace specific layers
            surgery.replace_with_custom_mlp([5, 10, 15, 20])
        """
        if isinstance(layer_indices, tuple) and len(layer_indices) == 2:
            layer_indices = range(layer_indices[0], layer_indices[1])
        
        replaced_count = 0
        for idx in layer_indices:
            if idx < 0 or idx >= self.num_layers:
                print(f"  ⚠️  Skipping layer {idx} (out of range)")
                continue
            
            original_layer = self.get_layer(idx)
            custom_layer = CustomQwen3DecoderLayer(original_layer)
            self.replace_layer(idx, custom_layer)
            replaced_count += 1
        
        print(f"\n✓ Replaced {replaced_count} layers with CustomQwen3DecoderLayer")
        return replaced_count


# Example usage patterns:
"""
from transformers import AutoModelForCausalLM
from experiments.layer_surgery_placeholder import Qwen3LayerSurgery

# Load model
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype="auto", device_map="auto")

# Initialize surgery utility
surgery = Qwen3LayerSurgery(model)

# === EXAMPLE 1: Inspect a layer ===
surgery.inspect_layer_shapes(15)

# === EXAMPLE 2: Replace middle layers with custom MLP ===
# Replace layers 10-20 with simplified GELU MLP
surgery.replace_with_custom_mlp(range(10, 21))

# Now the model has:
# - Layers 0-9: Original Qwen3 layers (SwiGLU MLP)
# - Layers 10-20: Custom layers (Simple GELU MLP)  <-- Modified!
# - Layers 21-27: Original Qwen3 layers (SwiGLU MLP)

# === EXAMPLE 3: Inject hooks to observe activations ===
def activation_hook(module, input, output):
    print(f"Layer 15 output shape: {output[0].shape}")
    return output

handle = surgery.inject_hook(15, activation_hook, "forward")

# Run inference...
# (activations will be printed)

# Remove hook when done
handle.remove()

# === EXAMPLE 4: Use in training script ===
# In train_baseline.py, after loading model:

from experiments.layer_surgery_placeholder import Qwen3LayerSurgery

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, ...)
surgery = Qwen3LayerSurgery(model)

# Replace middle 10 layers with custom MLP
surgery.replace_with_custom_mlp(range(10, 20))

# Now train as normal - the custom layers will be trained!
trainer = Trainer(model=model, ...)
trainer.train()
"""
