
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image


model_path = "INSERT MODEL PATH"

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


image_path = "INSERT IMAGE PATH"
image = Image.open(image_path).convert('RGB')

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "INSERT PROMPT HERE"}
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
with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens = 10, # Edit for number of tokens
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )

print(f"Generated IDs: {generated_ids.shape}")

# Decode
generated_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]
print(generated_text)
