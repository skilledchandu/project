import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image

# --------------------------
# LOAD IMAGE CAPTION MODEL
# --------------------------
model_name = "nlpconnect/vit-gpt2-image-captioning"

model = VisionEncoderDecoderModel.from_pretrained(model_name)
processor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


def generate_caption(image_path):
    """Generate a caption from an image."""
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

    output_ids = model.generate(pixel_values, max_length=20, num_beams=5)
    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return caption


# --------------------------
# OPTIONAL: GPT-2 EXPANSION
# --------------------------
from transformers import GPT2Tokenizer, GPT2LMHeadModel

gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)


def expand_caption(text):
    """Expand the caption using GPT-2."""
    inputs = gpt2_tokenizer.encode(text, return_tensors="pt").to(device)
    outputs = gpt2_model.generate(
        inputs,
        max_length=40,
        num_return_sequences=1,
        no_repeat_ngram_size=2
    )
    expanded = gpt2_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return expanded


# --------------------------
# MAIN PROGRAM
# --------------------------
if __name__ == "__main__":
    img_path = "your_image.jpg"  # <<-- change this

    base_caption = generate_caption(img_path)
    print("Generated Caption:", base_caption)

    expanded = expand_caption(base_caption)
    print("\nExpanded Caption:", expanded)
