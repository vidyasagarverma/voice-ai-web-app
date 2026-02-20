from diffusers import DiffusionPipeline
import torch
import base64
from io import BytesIO

IMAGE_MODEL_ID = "stabilityai/sd-turbo"  # change to sdxl-turbo if you want

_pipe = DiffusionPipeline.from_pretrained(
    IMAGE_MODEL_ID,
    torch_dtype=torch.float16
).to("cuda")

_pipe.enable_attention_slicing()
# optionally:
# _pipe.enable_xformers_memory_efficient_attention()  # if you install xformers

def generate_image_png_base64(question: str, answer: str) -> str:
    prompt = f"photorealistic portrait of the subject of: {question}. Based on: {answer}. no text, no watermark."
    img = _pipe(prompt=prompt, num_inference_steps=3, guidance_scale=0.0, width=512, height=512).images[0]
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")