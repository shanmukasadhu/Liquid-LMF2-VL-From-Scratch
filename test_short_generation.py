#!/usr/bin/env python3
"""
Test generation with just a few tokens
"""

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image

print("="*80)
print("TESTING SHORT GENERATION (5 tokens)")
print("="*80)

model_path = "/Users/shanmukasadhu/Downloads/LMF_VL-FromScratchv2/custom_liquid_vlm_fixed"

print("\nLoading model...")
processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True
)

model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
    local_files_only=True
)
print("✓ Model loaded")

# Load image
image_path = "/Users/shanmukasadhu/Downloads/LMF_VL-FromScratchv2/custom_liquid_vlm_fixed/topbrady.jpeg"
image = Image.open(image_path).convert('RGB')

# Prepare inputs
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "This guy is a football player. Where do you think he played?"}
        ]
    }
]

text = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=False
)

inputs = processor(
    text=text,
    images=image,
    return_tensors="pt"
)

print(f"Input IDs shape: {inputs['input_ids'].shape}")

# Generate with very few tokens
print("\nGenerating 5 tokens...")
with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens = 10,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )

print(f"Generated IDs shape: {generated_ids.shape}")

# Decode
generated_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]

print("\n" + "="*80)
print("GENERATED TEXT (first 5 tokens):")
print("="*80)
print(generated_text[-100:])  # Show last 100 chars
print("="*80)

print("\n✅ Generation successful!")
