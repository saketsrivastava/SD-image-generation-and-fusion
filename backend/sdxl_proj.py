# backend/sd_backend.py

import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
import torch
import re
import csv
from datetime import datetime
from transformers import CLIPTokenizer

app = FastAPI()

# Allow your frontend to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # for dev: allow all origins
    allow_credentials=True,
    allow_methods=["*"],            # allow POST, OPTIONS, GET, etc.
    allow_headers=["*"],
)

# Serve output images
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")


########################################
################ Data Models ###########
########################################

class Prompt(BaseModel):
    text: str
    negative_text: str = ""
    model_choice: str = "sdxl"
    log_image: bool = False
    resolution: str = "1024x1024"
    steps: int = 30
    guidance_scale: float = 7.5


########################################
###### Helper Functions ################
########################################

def load_model(model_choice="sdxl"):
    """
    Loads either SD 2.1 or SDXL.
    Checks for local folder first, otherwise falls back to Hugging Face Hub.
    """

    base_dir = os.path.dirname(os.path.dirname(__file__))  # project root

    if model_choice == "sd21":
        local_model_path = os.path.join(base_dir, "stable-diffusion-2-1")
        model_id = local_model_path if os.path.exists(local_model_path) else "stabilityai/stable-diffusion-2-1"
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)

    elif model_choice == "sdxl":
        local_model_path = os.path.join(base_dir, "stable-diffusion-xl-base-1.0")
        model_id = local_model_path if os.path.exists(local_model_path) else "stabilityai/stable-diffusion-xl-base-1.0"
        pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float16)

    else:
        raise ValueError(f"Unknown model: {model_choice}")

    return pipe.to("cuda")


def get_next_image_filename(model_name="sdxl", output_dir="outputs", prefix="image", ext=".png"):
    """
    Returns the next available image filename in the given directory.
    Example: outputs/sdxl_image1.png, sd21_image2.png, etc.
    """
    os.makedirs(output_dir, exist_ok=True)
    existing_files = os.listdir(output_dir)

    # Match files starting with model_name + prefix
    numbers = [
        int(re.search(rf'{model_name}_{prefix}(\d+){ext}', f).group(1))
        for f in existing_files
        if re.match(rf'{model_name}_{prefix}\d+{ext}', f)
    ]

    next_number = max(numbers) + 1 if numbers else 1
    return os.path.join(output_dir, f"{model_name}_{prefix}{next_number}{ext}")

def log_image_to_csv(image_name, prompt_text, negative_text, model_name, csv_file="logs/image_log.csv"):
    # Ensure logs folder exists
    os.makedirs(os.path.dirname(csv_file), exist_ok=True)

    file_exists = os.path.isfile(csv_file)

    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Write header only once if file is new
        if not file_exists:
            writer.writerow(["timestamp", "image_name", "prompt_text", "negative_text", "model_name"])
        writer.writerow([datetime.now().isoformat(), image_name, prompt_text, negative_text, model_name])


########################################
################ Endpoints #############
########################################

@app.get("/")
def read_root():
    return {"message": "Welcome to the Stable Diffusion API"}


@app.post("/generate")
def generate(prompt: Prompt):
    global pipe, current_model_name
    # Switch model if needed
    if prompt.model_choice != current_model_name:
        pipe = load_model(prompt.model_choice)
        current_model_name = prompt.model_choice

    # Generate image
    width, height = map(int, prompt.resolution.split("x"))
    image = pipe(
        prompt.text,
        negative_prompt=prompt.negative_text,
        num_inference_steps=prompt.steps,
        guidance_scale=prompt.guidance_scale,
        height=height,
        width=width
    ).images[0]

    # Generate filename including model
    filename = get_next_image_filename(model_name=prompt.model_choice)
    image.save(filename)
    print(f"Image saved: {filename}")

    # Optional logging
    if prompt.log_image:
        log_image_to_csv(
            image_name=os.path.basename(filename),
            prompt_text=prompt.text,
            negative_text=prompt.negative_text,
            model_name=prompt.model_choice
        )

    return {
    "message": "Image generated",
    "file": f"http://localhost:8000/outputs/{os.path.basename(filename)}"
    }


 
@app.post("/check_tokens")
def check_tokens(prompt: Prompt):
    """
    Returns the total token count for main + negative prompts.
    """
    text = prompt.text + " " + prompt.negative_text
    tokens = clip_tokenizer(text, return_tensors="pt")
    total_tokens = tokens.input_ids.shape[1]
    max_tokens = 77  # CLIP token limit for SD2.1 / SDXL base
    warning = total_tokens > max_tokens
    return {
        "total_tokens": total_tokens,
        "max_tokens": max_tokens,
        "warning": warning
    }

########################################
########## Load Model at Startup ########
########################################
# Load the default model (SDXL)
current_model_name = "sdxl"
print("Loading model...")
pipe = load_model(current_model_name)
print("Model loaded successfully")