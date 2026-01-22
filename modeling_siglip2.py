

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.nn.init as init
from transformers.activations import ACT2FN
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, ImageClassifierOutput
from transformers.modeling_utils import PreTrainedModel


from .configuration_siglip2 import Siglip2Config, Siglip2VisionConfig



class Siglip2VisionEmbeddings(nn.Module):
    # Vision Embeddings Functions for SigLip2
    # Uses patch+positional embeddings(same as ViT)
    def __init__(self, config: Siglip2VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size #768
        self.patch_size = config.patch_size #16

        # Some VLMs use Convolutional Layers, but we use LMF2-VL uses a linear layer
        # (768) -> (768)
        # (batch_size * # of tiles, # of patches, hidden_dim)
        self.patch_embedding = nn.Linear(
            in_features=config.num_channels * self.patch_size * self.patch_size,
            out_features=self.embed_dim,
        )

        self.num_patches = config.num_patches
        # square root of # of patches: ex: 256 patches is 16x16 patch size
        self.position_embedding_size = int(self.num_patches**0.5)
        # (256,768)
        self.position_embedding = nn.Embedding(self.num_patches, self.embed_dim)

    @staticmethod
    def resize_positional_embeddings(
        positional_embeddings: torch.Tensor,
        spatial_shapes: torch.LongTensor,
        max_length: int,
    ) -> torch.Tensor:
        # Resize the positional embeddings to image-specific size and use padding.
        # NaFlex invariance
        batch_size = spatial_shapes.shape[0]
        embed_dim = positional_embeddings.shape[-1]
        source_dtype = positional_embeddings.dtype

        resulted_positional_embeddings = torch.empty(
            (batch_size, max_length, embed_dim),
            device=positional_embeddings.device,
            dtype=source_dtype,
        )

        # (height, width, embed_dim) -> (1, embed_dim, height, width) for interpolation
        positional_embeddings = positional_embeddings.permute(2, 0, 1).unsqueeze(0)

        # Upcast to float32 on CPU because antialias is not supported for bfloat16/float16 on CPU
        if positional_embeddings.device.type == "cpu":
            positional_embeddings = positional_embeddings.to(torch.float32)

        for i in range(batch_size):
            # (1, dim, height, width) -> (1, dim, target_height, target_width)
            height, width = spatial_shapes[i]
            resized_embeddings = F.interpolate(
                positional_embeddings,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

            # (1, dim, target_height, target_width) -> (target_height * target_width, dim)
            resized_embeddings = resized_embeddings.reshape(embed_dim, height * width).transpose(0, 1)

            # Cast to original dtype
            resized_embeddings = resized_embeddings.to(source_dtype)

            resulted_positional_embeddings[i, : height * width] = resized_embeddings
            resulted_positional_embeddings[i, height * width :] = resized_embeddings[0]

        return resulted_positional_embeddings

    def forward(self, pixel_values: torch.FloatTensor, spatial_shapes: torch.LongTensor) -> torch.Tensor:
        # Apply patch embeddings to already patchified pixel values
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))

        # Get positional resized and padded positional embeddings, reshape to a 2d grid
        positional_embeddings = self.position_embedding.weight.reshape(
            self.position_embedding_size, self.position_embedding_size, -1
        )
        #resize the positional embedding using function
        resized_positional_embeddings = self.resize_positional_embeddings(
            positional_embeddings, spatial_shapes, max_length=pixel_values.shape[1]
        )

        # Add positional embeddings to patch embeddings
        embeddings = patch_embeds + resized_positional_embeddings
        print(" ")
        print(f"Patch Embedding Shape: {patch_embeds.shape}")
        print(f"Non-Resized Positional Embedding Shape: {positional_embeddings.shape}")
        print(f"Resized Positional Embedding Shape: {resized_positional_embeddings.shape}")
        print(f"Final Vision Embedding Shape: {embeddings.shape}")
        
        return embeddings






class Siglip2Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""
    # simple multihead attention function
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        
        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.is_causal = False

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Input shape: Batch x Time x Channel"""
        print(" ")
        print("ATTENTION CALCULATIONS")
        print(" ")
        batch_size, seq_length, embed_dim = hidden_states.shape
        # Project the query, key, and value matrcies
        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)
        
        print(f"Shapes of Query, Key, and Value Projections: {queries.shape}")

        #reshape all for multi-head attention, (batch_size, seq_len(# of patches), embed_dim) 
        # -> (batch_size, # of heads, seq_len(# of patches), head_dim(embed_dim/# of heads))
        queries = queries.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        print(f"Re-shape for multi-head attention: {queries.shape}")

        # perform scaled dot product attention, (softmax(Q*K^T)/d_k) * V) * W
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=attention_mask,
            dropout_p=0.0 if not self.training else self.dropout,
            scale=self.scale,
            is_causal=self.is_causal
        )
        print(f"Scaled Dot Product Attention Output: {attn_output.shape}")
        
        #concatanate all heads back together again
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_length, embed_dim).contiguous()
        #perform output projection
        attn_output = self.out_proj(attn_output)

        print(f"Input embedding shape: {hidden_states.shape}")
        print(f"Attention Output Shape: {attn_output.shape}")
        print(" ")
        return attn_output, None


class Siglip2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation = nn.GELU(approximate="tanh")
        #(768->3072)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        #(3072->768)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        print("SigLip Multi-layer Perceptron")
        
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        print(f"Output shape after MLP: {hidden_states.shape}")
        print(" ")
        return hidden_states


class Siglip2EncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Siglip2VisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.self_attn = Siglip2Attention(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = Siglip2MLP(config)

    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> torch.FloatTensor:
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        print(f"First LayerNorm Shape: {hidden_states.shape}")
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        print(f"First Residual Shape: {hidden_states.shape}")

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        print(f"Second LayerNorm Shape: {hidden_states.shape}")
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        print(f"Second Residual and Final Shape: {hidden_states.shape}")

        return hidden_states


class Siglip2PreTrainedModel(PreTrainedModel):
    config: Siglip2Config
    supports_gradient_checkpointing = True

    _no_split_modules = [
        "Siglip2VisionEmbeddings",
        "Siglip2EncoderLayer",
    ]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    _can_record_outputs = {
        "hidden_states": Siglip2EncoderLayer,
        "attentions": Siglip2Attention,
    }


class Siglip2Encoder(nn.Module):
    def __init__(self, config: Siglip2Config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([Siglip2EncoderLayer(config) for x in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False    
    def forward(
        self,
        inputs_embeds,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> BaseModelOutput:
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask,
                **kwargs,
            )

        return BaseModelOutput(last_hidden_state=hidden_states)


class Siglip2VisionTransformer(Siglip2PreTrainedModel):
    _input_embed_layer = "patch_embedding"
    _can_record_outputs = {
        "hidden_states": Siglip2EncoderLayer,
        "attentions": Siglip2Attention,
    }

    def __init__(self, config: Siglip2VisionConfig):
        super().__init__(config)
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = Siglip2VisionEmbeddings(config)
        self.encoder = Siglip2Encoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        #attention pooling is false, so its not implemented.
        self.use_head = config.vision_use_head

        self.post_init()
    
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        attention_mask: torch.Tensor,
        spatial_shapes: torch.LongTensor,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        print("================================================================")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        hidden_states = self.embeddings(pixel_values, spatial_shapes)

        # [batch_size, seq_len] -> [batch_size, 1, tgt_seq_len, src_seq_len]
        encoder_attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_states.dtype)

        # we use BaseModelOutput so we can get the last hidden state
        encoder_outputs: BaseModelOutput = self.encoder(
            inputs_embeds=hidden_states,
            attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        last_hidden_state = encoder_outputs.last_hidden_state
        
        
        last_hidden_state = self.post_layernorm(last_hidden_state)
        print(f"Post-Encoder Layer norm shape: {last_hidden_state.shape}")
        
        
        print("================================================================")
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )





class Siglip2VisionModel(Siglip2PreTrainedModel):
    config: Siglip2VisionConfig
    main_input_name = "pixel_values"

    def __init__(self, config: Siglip2VisionConfig):
        super().__init__(config)

        self.vision_model = Siglip2VisionTransformer(config)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.vision_model.embeddings.patch_embedding

    
    def forward(self,pixel_values: torch.FloatTensor,pixel_attention_mask: torch.Tensor,spatial_shapes: torch.LongTensor,output_attentions: bool | None = None,output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        return self.vision_model(
            pixel_values=pixel_values,
            attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )



__all__ = [
    "Siglip2Model",
    "Siglip2PreTrainedModel",
    "Siglip2VisionModel",
]
