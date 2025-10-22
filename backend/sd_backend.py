import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
import json
from pydantic import ValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, StableDiffusionInpaintPipeline
import torch
import re
import csv
from datetime import datetime
from transformers import CLIPTokenizer
import cv2
import numpy as np
from scipy.ndimage import binary_dilation
from PIL import Image
import io

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs folder
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Load CLIP tokenizer
clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")

# Pydantic model for requests
class Prompt(BaseModel):
    prompt_text: str = ""
    background_prompt: str = ""
    blend_prompt: str = ""
    negative_text: str = ""
    negative_prompt: str = ""
    model_choice: str = "sdxl"
    log_image: bool = False
    resolution: str = "1024x1024"
    steps: int = 30
    guidance_scale: float = 7.5

# Helper functions

def load_model(model_choice="sdxl"):
    """
    Loads SDXL, SD2.1, or SD2.1-inpaint.
    Checks for local folder first, otherwise falls back to Hugging Face Hub.
    """
    base_dir = "/home/saket/self-learning/sd21_project"  # Absolute path for WSL
    try:
        if model_choice == "sdxl":
            local_model_path = os.path.join(base_dir, "stable-diffusion-xl-base-1.0")
            model_id = local_model_path if os.path.exists(os.path.join(local_model_path, "model_index.json")) else "stabilityai/stable-diffusion-xl-base-1.0"
            print(f"Loading SDXL model from {model_id}")
            pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        elif model_choice == "sd21":
            local_model_path = os.path.join(base_dir, "stable-diffusion-2-1")
            model_id = local_model_path if os.path.exists(os.path.join(local_model_path, "model_index.json")) else "stabilityai/stable-diffusion-2-1"
            print(f"Loading SD2.1 model from {model_id}")
            pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        elif model_choice == "sd21-inpaint":
            local_model_path = os.path.join(base_dir, "stable-diffusion-2-inpainting")
            model_id = local_model_path if os.path.exists(os.path.join(local_model_path, "model_index.json")) else "stabilityai/stable-diffusion-2-inpainting"
            print(f"Loading SD2.1-inpaint model from {model_id}")
            pipe = StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        else:
            raise ValueError(f"Unknown model: {model_choice}")
        return pipe.to("cuda")
    except Exception as e:
        raise RuntimeError(f"Failed to load model {model_choice}: {str(e)}")

def get_next_image_filename(model_name="sdxl", output_dir="outputs", prefix="image", ext=".png"):
    os.makedirs(output_dir, exist_ok=True)
    existing_files = os.listdir(output_dir)
    numbers = [
        int(re.search(rf'{model_name}_{prefix}(\d+){ext}', f).group(1))
        for f in existing_files
        if re.match(rf'{model_name}_{prefix}\d+{ext}', f)
    ]
    next_number = max(numbers) + 1 if numbers else 1
    return os.path.join(output_dir, f"{model_name}_{prefix}{next_number}{ext}")

def log_image_to_csv(image_name, prompt_text, negative_text, model_name, csv_file="logs/image_log.csv"):
    os.makedirs(os.path.dirname(csv_file), exist_ok=True)
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "image_name", "prompt_text", "negative_text", "model_name"])
        writer.writerow([datetime.now().isoformat(), image_name, prompt_text, negative_text, model_name])

def create_mask(person_image: Image.Image, background_size: tuple) -> tuple[Image.Image, str]:
    """
    Creates a binary mask from an image, with white for foreground (person) and black for background.
    """
    print(f"Creating mask with threshold: 180")
    img_array = np.array(person_image.convert("RGB"))
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)  # Person = white (255), background = black (0)
    mask = binary_dilation(mask, iterations=2).astype(np.uint8) * 255
    mask = cv2.resize(mask, background_size, interpolation=cv2.INTER_NEAREST)
    mask_img = Image.fromarray(mask, mode="L")  # Ensure grayscale
    mask_filename = get_next_image_filename(model_name="mask", prefix="mask")
    mask_img.save(mask_filename)
    mask_array = np.array(mask_img)
    print(f"Mask saved: {mask_filename}, White pixels: {np.sum(mask_array == 255)}, Black pixels: {np.sum(mask_array == 0)}, Shape: {mask_array.shape}, Mode: {mask_img.mode}")
    return mask_img, mask_filename

# Global model state
current_model_name = "sdxl"
print("Loading model...")
pipe = load_model(current_model_name)
print("Model loaded successfully")

# Endpoints
@app.get("/")
async def read_root():
    return {"message": "Welcome to the Stable Diffusion API"}

@app.post("/morphgenerate")
async def morphgenerate(request: Request, person_image: UploadFile = File(...)):
    """
    Generates a composite image by blending a person into a background using inpainting.
    """
    form = await request.form()
    prompt_json = form.get("prompt")
    if not prompt_json:
        raise HTTPException(status_code=400, detail="prompt field is required")
    
    try:
        prompt_dict = json.loads(prompt_json)
        prompt = Prompt(**prompt_dict)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="prompt must be valid JSON")
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=f"Invalid prompt data: {str(e)}")

    print(f"Received morphgenerate request: prompt={prompt.dict()}, person_image={person_image.filename}, content_type={person_image.content_type}")
    if not prompt.background_prompt or not prompt.blend_prompt:
        raise HTTPException(status_code=400, detail="background_prompt and blend_prompt are required")
    if not person_image.filename:
        raise HTTPException(status_code=400, detail="person_image file is required")
    if not person_image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="person_image must be an image file")

    global pipe, current_model_name
    try:
        if current_model_name != "sdxl":
            pipe = load_model("sdxl")
            current_model_name = "sdxl"
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Generate background with SDXL
    width, height = map(int, prompt.resolution.split("x"))
    try:
        background = pipe(
            prompt.background_prompt,
            negative_prompt=prompt.negative_prompt,
            num_inference_steps=prompt.steps,
            guidance_scale=prompt.guidance_scale,
            height=height,
            width=width
        ).images[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate background: {str(e)}")
    background_filename = get_next_image_filename(model_name="sdxl", prefix="background")
    background.save(background_filename)
    print(f"Background saved: {background_filename}, Shape: {np.array(background).shape}, Mode: {background.mode}")

    # Process person image
    try:
        person_img = Image.open(io.BytesIO(await person_image.read())).convert("RGB")
        person_img = person_img.resize((width, height), Image.LANCZOS)
        person_filename = get_next_image_filename(model_name="sdxl", prefix="person")
        person_img.save(person_filename)
        print(f"Person image saved: {person_filename}, Shape: {np.array(person_img).shape}, Mode: {person_img.mode}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process person_image: {str(e)}")

    # Create mask
    mask, mask_filename = create_mask(person_img, (width, height))

    # Inpaint with SD2.1
    try:
        inpaint_pipe = load_model("sd21-inpaint")
        print(f"Inpainting with: strength=0.75, steps=75, guidance_scale={prompt.guidance_scale}, blend_prompt={prompt.blend_prompt}")
        inpaint_image = inpaint_pipe(
            prompt=prompt.blend_prompt,
            init_image=person_img,
            image=background,
            mask_image=mask,
            negative_prompt=prompt.negative_prompt,
            num_inference_steps=75,  # Increase for quality
            guidance_scale=prompt.guidance_scale,
            strength=0.75,  # Increase to ensure inpainting
            height=height,
            width=width
        ).images[0]
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=f"Inpainting failed: {str(e)}")
    final_filename = get_next_image_filename(model_name="sdxl", prefix="final")
    inpaint_image.save(final_filename)
    print(f"Final image saved: {final_filename}, Shape: {np.array(inpaint_image).shape}, Mode: {inpaint_image.mode}")

    if prompt.log_image:
        log_image_to_csv(
            image_name=os.path.basename(final_filename),
            prompt_text=f"{prompt.background_prompt}; {prompt.blend_prompt}",
            negative_text=prompt.negative_prompt,
            model_name="sdxl"
        )

    return {
        "message": "Image generated",
        "background_file": f"http://localhost:8000/outputs/{os.path.basename(background_filename)}",
        "mask_file": f"http://localhost:8000/outputs/{os.path.basename(mask_filename)}",
        "person_file": f"http://localhost:8000/outputs/{os.path.basename(person_filename)}",
        "final_file": f"http://localhost:8000/outputs/{os.path.basename(final_filename)}"
    }


@app.post("/check_tokens")
async def check_tokens(prompt: Prompt):
    if prompt.prompt_text:
        text = prompt.prompt_text + " " + prompt.negative_text
    else:
        text = (prompt.background_prompt + " " + prompt.blend_prompt + " " + prompt.negative_prompt).strip()
    if not text:
        raise HTTPException(status_code=400, detail="At least one prompt must be provided")
    tokens = clip_tokenizer(text, return_tensors="pt")
    total_tokens = tokens.input_ids.shape[1]
    max_tokens = 77
    print(f"Token check: {total_tokens}/{max_tokens}")
    return {"total_tokens": total_tokens, "max_tokens": max_tokens, "warning": total_tokens > max_tokens}