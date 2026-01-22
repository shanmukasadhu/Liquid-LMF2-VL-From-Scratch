# Liquid LFM2-VL From Scratch

A from-scratch implementation of Liquid AI's LFM2-VL vision-language model, combining the LFM2 language model with SigLIP2 vision encoder for multimodal understanding.

## Overview

This repository contains a complete implementation of the LFM2-VL architecture, featuring:

- **LFM2 Language Model** (350M parameters): Liquid AI's efficient language model with a hybrid architecture combining convolutional and attention layers
- **SigLIP2 Vision Encoder**: State-of-the-art vision encoder for processing images
- **Multimodal Projector**: Bridges visual and textual representations for seamless vision-language understanding

## Architecture

The model architecture consists of three main components:

1. **Vision Encoder (SigLIP2)**: Processes input images into patch embeddings
   - 12 transformer layers
   - 768 hidden dimensions
   - 16x16 patch size
   - GELU activation with tanh approximation

2. **Multimodal Projector**: Maps vision embeddings to language model space
   - Hidden size: 2560
   - GELU activation
   - Configurable bias

3. **Language Model (LFM2)**: Generates text conditioned on visual and textual inputs
   - 16 layers with hybrid conv + full attention architecture
   - 1024 hidden dimensions
   - 65,536 vocabulary size
   - RoPE positional embeddings
   - RMSNorm for stability

## Installation

```bash
pip install torch transformers Pillow
```

## Usage

### Basic Inference

```python
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image

# Load model and processor
model_path = "./custom_liquid_vlm_fixed"
processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True
)

model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Load and process image
image = Image.open("your_image.jpg").convert('RGB')

# Create chat messages
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "What do you see in this image?"}
        ]
    }
]

# Apply chat template and process inputs
text = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=False
)

inputs = processor(
    text=text,
    images=image,
    return_tensors="pt"
).to(model.device)

# Generate response
with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )

# Decode output
generated_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]

print(generated_text)
```

### Quick Test

Run the included test script:

```bash
python test_short_generation.py
```

## Model Configuration

Key configuration parameters:

- **Image Processing**:
  - Tile size: 512x512
  - Max tiles: 10
  - Patch size: 16
  - Image splitting enabled
  - Downsample factor: 2

- **Language Model**:
  - Block dimension: 1024
  - Feed-forward dimension: 6656
  - Attention heads: 16
  - Key-value heads: 8
  - Max context: 128,000 tokens
  - RoPE theta: 1,000,000

## Files

- `modeling_lfm2_vl.py`: Main vision-language model implementation
- `modeling_siglip2.py`: SigLIP2 vision encoder
- `configuration_lfm2_vl.py`: Model configuration classes
- `configuration_siglip2.py`: Vision encoder configuration
- `processing_lfm2_vl.py`: Processor for combining tokenizer and image processor
- `image_processing_siglip2.py`: Image preprocessing and transformation
- `config.json`: Model hyperparameters and architecture settings
- `chat_template.jinja`: Chat template for conversation formatting

## Features

- **Hybrid Architecture**: Efficient combination of convolutional and attention layers
- **Long Context Support**: Up to 128K tokens with RoPE embeddings
- **Image Tiling**: Handles high-resolution images through intelligent tiling
- **Chat Template**: Built-in conversation formatting
- **HuggingFace Compatible**: Seamlessly integrates with transformers library

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.57+
- Pillow

## Model Weights

The model weights (`model.safetensors`) are not included in this repository due to size constraints. You'll need to:

1. Download the weights from Liquid AI's official release
2. Place them in the model directory
3. Ensure the filename is `model.safetensors`

## Implementation Details

This implementation follows the original LFM2-VL architecture with:

- Custom RMSNorm implementation for layer normalization
- Rotary Position Embeddings (RoPE) for efficient positional encoding
- SwiGLU activation in feed-forward networks
- Xavier initialization for stable training
- KV-cache support for efficient inference

## Citation

If you use this implementation, please cite Liquid AI's original work:

```bibtex
@misc{liquidai2024lfm2vl,
  title={LFM2-VL: Liquid Foundation Models for Vision-Language Understanding},
  author={Liquid AI},
  year={2024}
}
```

## License

This implementation is provided for research and educational purposes. Please refer to Liquid AI's official licensing terms for the model weights and architecture.

## Acknowledgments

- Liquid AI for the original LFM2-VL architecture
- SigLIP team for the vision encoder design
- HuggingFace for the transformers library

## Support

For issues or questions:
- Open an issue on GitHub
- Check the test scripts for usage examples
- Review the configuration files for parameter details
