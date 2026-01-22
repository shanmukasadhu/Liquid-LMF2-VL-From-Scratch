"""PyTorch LFM2-VL model - FIXED VERSION"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from transformers import PreTrainedModel
from transformers.modeling_outputs import ModelOutput


from .configuration_lfm2_vl import Lfm2VlConfig
from .modeling_siglip2 import Siglip2VisionModel




class RMSNorm(nn.Module):
    # RMS Normalization function. Very common for language models.
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x


class RotaryEmbedding(nn.Module):
    # Use RoPE embeddings, very common in LLMs. 
    # More effecient than conventional Positional Embeddings
    def __init__(self, dim, max_position_embeddings=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Precompute frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids):
        # x: [batch, num_heads, seq_len, head_dim]
        # position_ids: [batch, seq_len]
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        batch_size, seq_len = position_ids.shape

        # Compute frequencies: [batch, seq_len, dim/2]
        freqs = torch.einsum('bs,d->bsd', position_ids.float(), self.inv_freq)

        # Duplicate for cos/sin: [batch, seq_len, dim]
        emb = torch.cat([freqs, freqs], dim=-1)

        cos = emb.cos()  # [batch, seq_len, dim]
        sin = emb.sin()  # [batch, seq_len, dim]

        # Add head dimension: [batch, 1, seq_len, dim]
        return cos.unsqueeze(1), sin.unsqueeze(1)




def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class LFM2Attention(nn.Module):
    # basic Grouped-Query Attention with RoPE as well
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config['hidden_size'] #1024
        self.num_heads = config['num_attention_heads']#16
        self.num_key_value_heads = config['num_key_value_heads']#8 (if key_val_heads=1, then MQA)
        self.head_dim = self.hidden_size // self.num_heads # 1024/16 = 64
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads # 16/8=2

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        # QK layernorm
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.get('norm_eps', 1e-5))
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.get('norm_eps', 1e-5))

    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        batch_size, seq_len, embed_dim = hidden_states.shape

        # project to query, key, and value
        query_projection = self.q_proj(hidden_states)
        key_projection = self.k_proj(hidden_states)
        val_projection = self.v_proj(hidden_states)

        # Reshape for Grouped-Query Attention
        q_mha = query_projection.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_gqa = key_projection.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v_gqa = val_projection.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # layer norm for query and key values
        q = self.q_layernorm(q_mha)
        k = self.k_layernorm(k_gqa)

        # get cos and sin from positional embeddings
        cos, sin = position_embeddings

        
        #apply rope to the query and key matrices, RoPE
        def rotate_half(x):
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat([-x2, x1], dim=-1)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        
        
    

        # repeat kv for KV caching
        k = repeat_kv(k, self.num_key_value_groups)
        v_gqa = repeat_kv(v_gqa, self.num_key_value_groups)

        # Scaled dot product Attention calculation in one line
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # apply attention mask to enforce casuality
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # apply softmax and multiply by value
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(v_gqa.dtype)
        attn_output = torch.matmul(attn_weights, v_gqa)

        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        attn_output = self.out_proj(attn_output)

        return attn_output


class LFM2Conv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size'] #1024
        conv_dim = config.get('conv_dim', self.hidden_size)
        conv_dim_out = config.get('conv_dim_out', self.hidden_size)
        L_cache = config.get('conv_L_cache', 3)

        # in_proj expands to 3x hidden size (like SwiGLU)
        self.in_proj = nn.Linear(self.hidden_size, 3 * conv_dim, bias=False)

        # Conv with built-in padding (official implementation)
        self.conv = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=L_cache,
            groups=conv_dim,
            padding=L_cache - 1,
            bias=config.get('conv_bias', False)
        )
        self.out_proj = nn.Linear(conv_dim_out, self.hidden_size, bias=False)
        self.L_cache = L_cache

    def forward(self, x):
        # x: [batch, seq_len, hidden_size] (9,1024,768)
        seq_len = x.shape[1]

        # Project to 3 * conv_dim
        BCx = self.in_proj(x)  # [batch, seq_len, 3*conv_dim]

        # Transpose and split: [batch, 3*conv_dim, seq_len] -> 3 x [batch, conv_dim, seq_len]
        BCx = BCx.transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)

        # Element-wise multiply B and x
        Bx = B * x  # [batch, conv_dim, seq_len]

        # Apply conv (with built-in padding) and trim to seq_len for causality
        conv_out = self.conv(Bx)[..., :seq_len]

        # Element-wise multiply with C
        y = C * conv_out  # [batch, conv_dim, seq_len]

        # Transpose back and project
        y = y.transpose(-1, -2).contiguous()  # [batch, seq_len, conv_dim]
        y = self.out_proj(y)  # [batch, seq_len, hidden_size]

        return y


class LFM2MLP(nn.Module):
    """SwiGLU MLP"""
    def __init__(self, config):
        super().__init__()
        hidden_size = config['hidden_size']
        intermediate_size = config['intermediate_size']

        # Adjust intermediate size if needed
        if config.get('block_auto_adjust_ff_dim', False):
            intermediate_size = int(2 * intermediate_size / 3)
            if config.get('block_ffn_dim_multiplier') is not None:
                intermediate_size = int(config['block_ffn_dim_multiplier'] * intermediate_size)
                multiple_of = config.get('block_multiple_of', 256)
                intermediate_size = multiple_of * ((intermediate_size + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x):
        # SwiGLU: swish(W1(x)) * W3(x) -> W2
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class LFM2DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        layer_type = config['layer_types'][layer_idx]
        self.layer_type = layer_type

        #decide whether to use a convolution layer or attention layer
        if layer_type == 'conv':
            self.conv = LFM2Conv(config)
        else:
            self.self_attn = LFM2Attention(config, layer_idx)

        self.operator_norm = RMSNorm(config['hidden_size'], eps=config.get('block_norm_eps', 1e-5))

        # Feed-forward
        self.feed_forward = LFM2MLP(config)
        self.ffn_norm = RMSNorm(config['hidden_size'], eps=config.get('block_norm_eps', 1e-5))

    def forward(self, hidden_states, position_ids=None, attention_mask=None, position_embeddings=None):
        residual = hidden_states
        hidden_states = self.operator_norm(hidden_states)

        if self.layer_type == 'conv':
            hidden_states = self.conv(hidden_states)
        else:  # attention
            hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask)

        hidden_states = residual + hidden_states

        # Feed-forward - ADD to current hidden_states (not separate residual)
        hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))

        return hidden_states


class Lfm2Model(PreTrainedModel):
    config_class = Lfm2VlConfig

    def __init__(self, config):
        super().__init__(config)

        # Convert config to dict format for internal use
        text_config = config.text_config if isinstance(config.text_config, dict) else config.text_config.__dict__

        self.config = config
        self.text_config = text_config
        self.vocab_size = text_config['vocab_size']#65536
        self.hidden_size = text_config['hidden_size']#1024

        # Embeddings
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.embedding_norm = RMSNorm(self.hidden_size, eps=text_config.get('norm_eps', 1e-5))

        # Decoder layers
        self.layers = nn.ModuleList([
            LFM2DecoderLayer(text_config, i) for i in range(text_config['num_hidden_layers'])
        ])

        # RoPE at model level (shared across all attention layers)
        self.rotary_emb = RotaryEmbedding(
            dim=self.hidden_size // text_config['num_attention_heads'],
            max_position_embeddings=text_config.get('max_position_embeddings', 128000),
            base=text_config.get('rope_theta', 1000000.0)
        )

        # Initialize weights
        self.post_init()

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, position_embeddings=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Do NOT apply embedding_norm here
        hidden_states = inputs_embeds

        if position_ids is None:
            batch_size, seq_len = hidden_states.shape[:2]
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(batch_size, -1)

        if attention_mask is None:
            batch_size, seq_len = hidden_states.shape[:2]
            attention_mask = torch.triu(
                torch.full((seq_len, seq_len), float('-inf'), device=hidden_states.device),
                diagonal=1
            ).unsqueeze(0).unsqueeze(0)

        # Compute RoPE once at model level
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Pass through decoder layers
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids, attention_mask, position_embeddings)

        # Apply embedding_norm AFTER all layers
        hidden_states = self.embedding_norm(hidden_states)
        return hidden_states


class Lfm2VlMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Handle both dict and object config
        if isinstance(config, dict):
            self.downsample_factor = config['downsample_factor']
            vision_hidden_size = config['vision_config']['hidden_size']
            projector_hidden_size = config['projector_hidden_size']
            text_hidden_size = config['text_config']['hidden_size']
            projector_bias = config.get('projector_bias', True)
        else:
            self.downsample_factor = config.downsample_factor
            vision_hidden_size = config.vision_config['hidden_size'] if isinstance(config.vision_config, dict) else config.vision_config.hidden_size
            projector_hidden_size = config.projector_hidden_size
            text_hidden_size = config.text_config['hidden_size'] if isinstance(config.text_config, dict) else config.text_config.hidden_size
            projector_bias = getattr(config, 'projector_bias', True)

        in_channels = vision_hidden_size * (self.downsample_factor ** 2)

        self.layer_norm = nn.LayerNorm(in_channels)
        self.linear_1 = nn.Linear(in_channels, projector_hidden_size, bias=projector_bias)
        self.linear_2 = nn.Linear(projector_hidden_size, text_hidden_size, bias=projector_bias)

    def pixel_unshuffle(self, hidden_states):
        batch_size, width, height, channels = hidden_states.size()
        hidden_states = hidden_states.reshape(batch_size, width, height // self.downsample_factor, channels * self.downsample_factor)
        hidden_states = hidden_states.permute(0, 2, 1, 3)
        hidden_states = hidden_states.reshape(
            batch_size, height // self.downsample_factor, width // self.downsample_factor, channels * self.downsample_factor**2
        )
        hidden_states = hidden_states.permute(0, 2, 1, 3)
        return hidden_states

    def forward(self, image_features):
        """
        Args:
            image_features: [batch, width, height, channels] (note: confusing naming but correct)
        Returns:
            [batch, width//factor, height//factor, text_hidden_size]
        """
        # Pixel unshuffle to reduce spatial dimensions
        x = self.pixel_unshuffle(image_features)

        # Layer norm
        x = self.layer_norm(x)

        # Two-layer MLP with GELU
        x = self.linear_1(x)
        x = F.gelu(x)
        x = self.linear_2(x)

        return x


class Lfm2VlModel(PreTrainedModel):
    config_class = Lfm2VlConfig

    def __init__(self, config: Lfm2VlConfig):
        super().__init__(config)
        self.config = config

        # Vision encoder
        from .modeling_siglip2 import Siglip2VisionModel
        
        # Create vision config
        vision_config = config.vision_config
        
        print("="*40)
        print("SigLip2 Vision Model")
        print("="*40)
        # Use local Siglip2VisionModel
        self.vision_tower = Siglip2VisionModel(vision_config)

        
        print("="*40)
        print("Multimodal Projector")
        print("="*40)
        # Multimodal projector
        self.multi_modal_projector = Lfm2VlMultiModalProjector(config)

        print("="*40)
        print("LFM2 Language Model")
        print("="*40)
        # Language model
        self.language_model = Lfm2Model(config)

        # Initialize weights
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        spatial_shapes: Optional[torch.LongTensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        image_token_id: Optional[int] = None,
        **kwargs
    ):
        """
        Forward pass that handles both image and text inputs.

        Args:
            input_ids: [batch_size, seq_len]
            pixel_values: [batch_size, num_patches, patch_features]
            spatial_shapes: [batch_size, 2] - (height, width) in patches
            pixel_attention_mask: [batch_size, num_patches]
            attention_mask: [batch_size, seq_len]
            position_ids: [batch_size, seq_len]
            inputs_embeds: [batch_size, seq_len, hidden_size] (optional)
            image_token_id: ID of the image placeholder token
        """
        # Get text embeddings
        if inputs_embeds is None:
            inputs_embeds = self.language_model.embed_tokens(input_ids)

        # Process images if provided AND if we haven't already processed them
        # Check: If sequence is already expanded (much longer than input), skip processing
        has_image_tokens = (input_ids == image_token_id).any() if input_ids is not None else False

        # During generation without KV cache, the full sequence is passed each time
        # If sequence is much longer than expected (accounting for image expansion), skip processing
        expected_num_image_tokens = 2048  # Approximate - actual varies by image patches
        sequence_already_expanded = inputs_embeds.shape[1] > 3000  # Much longer than typical prompt

        if pixel_values is not None and image_token_id is not None and has_image_tokens and not sequence_already_expanded:
            # Get vision features using vision_model directly
            vision_outputs = self.vision_tower.vision_model(
                pixel_values=pixel_values,
                attention_mask=pixel_attention_mask,
                spatial_shapes=spatial_shapes,
            )
            vision_features = vision_outputs.last_hidden_state

            # Process each image
            image_features_list = []
            for img_idx in range(vision_features.shape[0]):
                feature = vision_features[img_idx]

                # Unpad based on pixel_attention_mask
                if pixel_attention_mask is not None:
                    valid_len = int(pixel_attention_mask[img_idx].sum().item())
                    feature = feature[:valid_len]

                # Reshape to spatial dimensions
                h, w = spatial_shapes[img_idx]
                feature = feature.reshape(1, h, w, -1)

                # Project to language space
                projected = self.multi_modal_projector(feature)

                # Flatten
                projected = projected.reshape(-1, projected.shape[-1])
                image_features_list.append(projected)

            # Concatenate all image features
            image_features = torch.cat(image_features_list, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)

            # Create mask for image placeholder positions
            special_image_mask = input_ids == image_token_id

            # Expand mask to match embeddings dimensions
            special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds)

            # Verify token count matches feature count
            n_image_tokens = (input_ids == image_token_id).sum()
            n_image_features = image_features.shape[0]
            if inputs_embeds[special_image_mask].numel() != image_features.numel():
                raise ValueError(
                    f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                )

            # Replace placeholder tokens with image features using masked_scatter
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        # Pass through language model
        hidden_states = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=None  # Let model compute it
        )

        return hidden_states


class Lfm2VlForConditionalGeneration(PreTrainedModel):
    config_class = Lfm2VlConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: Lfm2VlConfig):
        super().__init__(config)
        self.config = config

        self.model = Lfm2VlModel(config)

        text_hidden_size = config.text_config['hidden_size'] if isinstance(config.text_config, dict) else config.text_config.hidden_size
        vocab_size = config.text_config['vocab_size'] if isinstance(config.text_config, dict) else config.text_config.vocab_size
        self.lm_head = nn.Linear(text_hidden_size, vocab_size, bias=False)

        self.image_token_id = config.image_token_id

        # Initialize weights and tie lm_head to embeddings
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def tie_weights(self):
        """Tie the weights between the input embeddings and the output embeddings."""
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        spatial_shapes: Optional[torch.LongTensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs
    ):
        print('='*40)
        print("LIQUID LFM2-Vision Language Model FROM SCRATCH By Shanmuka Sadhu")
        print('='*40)
        print('\n'*2)
        
        
        hidden_states = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            spatial_shapes=spatial_shapes,
            pixel_attention_mask=pixel_attention_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_token_id=self.image_token_id,
            **kwargs
        )

        
        print("Simple Language Model Head")
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift labels for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.text_config['vocab_size'] if isinstance(self.config.text_config, dict) else self.config.text_config.vocab_size)
            shift_labels = shift_labels.view(-1)

            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        return ModelOutput(
            loss=loss,
            logits=logits,
            hidden_states=hidden_states,
        )

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # Only pass pixel_values if the current input actually contains image tokens        # Check if image token is in current input
        has_image_token = (input_ids == self.image_token_id).any() if input_ids is not None else False

        if has_image_token:
            # First step (prefill) with images - pass them
            pixel_values = kwargs.get("pixel_values")
            spatial_shapes = kwargs.get("spatial_shapes")
            pixel_attention_mask = kwargs.get("pixel_attention_mask")
        else:
            # Autoregressive generation - don't pass images
            pixel_values = None
            spatial_shapes = None
            pixel_attention_mask = None

        return {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "spatial_shapes": spatial_shapes,
            "pixel_attention_mask": pixel_attention_mask,
        }


__all__ = [
    "Lfm2VlConfig",
    "Lfm2VlModel",
    "Lfm2VlMultiModalProjector",
    "Lfm2VlForConditionalGeneration",
]
