
# Stable Diffusion Minimal Project — Detailed README

**Author:** Saket  
**Purpose:** Minimal, local, GPU-accelerated text→image generator using Stable Diffusion (SD2.1 + SDXL) with a small FastAPI backend and a single-page HTML frontend.

---

## Contents (quick links)
- Overview
- Features
- File / Folder layout
- Models used & offline options
- Dependencies and installation order (with reasoning)
- Setup (WSL + VSCode notes)
- How the backend works (endpoints, helper functions)
- How the frontend works (UI behavior, features)
- Token counting (CLIP tokenizer)
- CSV logging and logs folder
- Filename convention
- Example usage (requests + responses)
- Performance and GPU considerations
- Troubleshooting & common fixes
- Future enhancements
- Sample CSV log entry

---

## Overview

This project provides a small, local, reproducible environment to run Stable Diffusion models (Stable Diffusion 2.1 and Stable Diffusion XL) on a single GPU-equipped laptop using a FastAPI backend and a minimal HTML + JavaScript frontend. The design is deliberately simple so you can learn, iterate, and extend.

Key goals:
- Run models locally (offline after first download).
- Provide a tiny web UI for entering prompts and negative prompts.
- Allow selecting model (sd21 / sdxl) from the frontend.
- Persist last-used prompt values across page refresh (localStorage).
- Optional logging of each generation to a CSV.
- Token-count checking to avoid CLIP truncation (77 tokens).

---

## Features

- Select model: **Stable Diffusion 2.1** or **Stable Diffusion XL**.
- Negative prompt support.
- Frontend token-count check (calls `/check_tokens`).
- Generate images via POST `/generate`.
- Images saved in `outputs/` with sequential filenames that include the model name (e.g., `sdxl_image1.png`).
- Optional logging to `logs/image_log.csv` (timestamp, filename, prompt, negative prompt, model).
- Frontend preview with click-to-zoom and persisted prompt fields after refresh.
- Offline model usage if models are placed under the project folder (preferred for air-gapped environments).

---

## File / Folder Layout

```
sd21_project/ (project root)
├── backend/
│   └── sd_backend.py          # main FastAPI application (endpoints + helpers)
├── frontend/
│   └── index.html             # single-page HTML + JS UI
├── outputs/                   # generated images (web-accessible via /outputs)
├── logs/
│   └── image_log.csv          # CSV log (created when logging enabled)
├── stable-diffusion-2-1/      # optional local SD2.1 model folder (offline)
├── stable-diffusion-xl-base-1.0/ # optional local SDXL model folder (offline)
├── sd21_venv/                 # Python virtual environment
└── README.md
```

---

## Models used & offline options

Supported models:
- `stabilityai/stable-diffusion-2-1` (SD 2.1)
- `stabilityai/stable-diffusion-xl-base-1.0` (SDXL base)

**Where models live**
- Hugging Face default cache: `~/.cache/huggingface/hub/`
- Offline option: put model folders in the project root:
  - `~/self-learning/sd21_project/stable-diffusion-2-1/`
  - `~/self-learning/sd21_project/stable-diffusion-xl-base-1.0/`

**Making the project portable (no hidden cache)**
- Either **move** or **symlink** the cached model into the project root.
  - Move (saves space if you don't want cache copy):
    ```bash
    mv ~/.cache/huggingface/hub/models--stabilityai--stable-diffusion-2-1 ~/self-learning/sd21_project/stable-diffusion-2-1
    ```
  - Symlink (keeps one physical copy):
    ```bash
    ln -s ~/.cache/huggingface/hub/models--stabilityai--stable-diffusion-2-1 ~/self-learning/sd21_project/stable-diffusion-2-1
    ```
- The backend will prefer local folders if they exist; otherwise it will fall back to the Hugging Face repo name and use the cache.

---

## Dependencies & Installation order (with reasoning)

Create a **venv** to isolate packages:

```bash
python3 -m venv sd21_venv
source sd21_venv/bin/activate
```

Install the dependencies in this order:

1. **PyTorch (CUDA-enabled)** — install first because many packages need to detect the CUDA-enabled torch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

2. **Diffusers** — main inference pipeline:
```bash
pip install "diffusers>=0.27.2"
```

3. **Transformers** — tokenizer and text encoder helpers:
```bash
pip install transformers
```

4. **safetensors** — faster, safe storage for model weights:
```bash
pip install safetensors
```

5. **Accelerate** — device-placement utilities (optional but recommended):
```bash
pip install accelerate
```

6. **FastAPI & Uvicorn** — web server backend:
```bash
pip install fastapi uvicorn[standard]
```

7. **Pillow** — image saving and processing:
```bash
pip install pillow
```

8. **Optional**: If you need the CLIP tokenizer locally (we use it in `/check_tokens`):
```bash
pip install transformers
```
(`transformers` already covers this.)

---

## Setup notes for WSL + VSCode

- Open VSCode → **Remote - WSL** → open the project folder in WSL.
- Activate venv in the WSL terminal (`source sd21_venv/bin/activate`).
- Ensure `nvidia-smi` is available in WSL and PyTorch reports CUDA:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
- Start `uvicorn` from the WSL terminal (not Windows PowerShell) so the process sees the GPU.

---

## Backend — overview and important functions

**File:** `backend/sd_backend.py` (primary responsibilities)
- Load tokenizer and pipelines (SD2.1 / SDXL)
- Provide endpoints:
  - `GET /` — health check
  - `POST /generate` — generate image (supports `model_choice` and `log_image`)
  - `POST /check_tokens` — return token count and warning
- Helper functions:
  - `load_model(model_choice)` — load either SD2.1 or SDXL, prefer local model folder if present
  - `get_next_image_filename(model_name, ...)` — returns sequential filename with model prefix (e.g., `sdxl_image3.png`)
  - `log_image_to_csv(...)` — append generation info to `logs/image_log.csv`

### Key code snippets (conceptual)

**Load model (prefers local folder):**
```python
def load_model(model_choice="sdxl"):
    base_dir = os.path.dirname(os.path.dirname(__file__))  # project root
    if model_choice == "sd21":
        local_model_path = os.path.join(base_dir, "stable-diffusion-2-1")
        model_id = local_model_path if os.path.exists(local_model_path) else "stabilityai/stable-diffusion-2-1"
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
    elif model_choice == "sdxl":
        local_model_path = os.path.join(base_dir, "stable-diffusion-xl-base-1.0")
        model_id = local_model_path if os.path.exists(local_model_path) else "stabilityai/stable-diffusion-xl-base-1.0"
        pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
    return pipe.to("cuda")
```

**Generate endpoint (high level):**
```python
@app.post("/generate")
def generate(prompt: Prompt):
    global pipe, current_model_name
    if prompt.model_choice != current_model_name:
        pipe = load_model(prompt.model_choice)
        current_model_name = prompt.model_choice

    image = pipe(prompt.text, negative_prompt=prompt.negative_text).images[0]
    filename = get_next_image_filename(model_name=prompt.model_choice)
    image.save(filename)

    if prompt.log_image:
        log_image_to_csv(...)

    return {"message": "Image generated", "file": f"/outputs/{os.path.basename(filename)}"}
```

**Filename helper (returns model-prefixed sequential name):**
```python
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
```

**CSV logging helper (writes to `logs/image_log.csv`):**
```python
def log_image_to_csv(image_name, prompt_text, negative_text, model_name, csv_file="logs/image_log.csv"):
    os.makedirs(os.path.dirname(csv_file), exist_ok=True)
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp","image_name","prompt","negative_prompt","model"])
        writer.writerow([datetime.now().isoformat(), image_name, prompt_text, negative_text, model_name])
```

**Token checking endpoint (uses CLIP tokenizer):**
```python
clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")

@app.post("/check_tokens")
def check_tokens(prompt: Prompt):
    text = (prompt.text or "") + " " + (prompt.negative_text or "")
    tokens = clip_tokenizer(text, return_tensors="pt")
    total_tokens = tokens.input_ids.shape[1]
    return {"total_tokens": total_tokens, "max_tokens": 77, "warning": total_tokens > 77}
```

---

## Frontend — index.html behavior & details

**Location:** `frontend/index.html`

Primary UI elements:
- Text input: `#prompt` (main prompt)
- Text input: `#negative_prompt` (negative prompt)
- Dropdown: `#model_choice` (sd21 or sdxl)
- Checkbox: `#log_image_checkbox`
- Buttons:
  - **Generate** → calls `/generate`
  - **Check Token Count** → calls `/check_tokens`

**Important frontend behaviors**
- After a successful `Generate`, the frontend:
  - Displays prompt & negative prompt
  - Displays the generated image `<img src="/outputs/xxx.png">`
  - Image has click-to-zoom (2×) via simple CSS transform toggle
  - Saves `last_prompt` and `last_negative_prompt` to `localStorage` to persist across refreshes
- The frontend sends `model_choice` and `log_image` fields in the JSON body, so the backend can decide which model to use and whether to log.

**Sample frontend JSON**
```json
{
  "text": "a mountain leopard moving across snowy mountains",
  "negative_text": "blur, watermark",
  "model_choice": "sdxl",
  "log_image": true
}
```

---

## How to run (step-by-step)

1. Activate venv:
```bash
source sd21_venv/bin/activate
```

2. Start backend:
```bash
cd sd21_project
uvicorn backend.sd_backend:app --host 0.0.0.0 --port 8000
```
- The process will load the selected model at startup (SDXL by default). First-time load may download models and will take longer.

3. Open frontend:
- Open `frontend/index.html` file in your browser (or serve it with a static server).

4. Generate an image:
- Enter prompt, negative prompt, choose model and enable logging if required, then click **Generate**.

5. Check outputs and logs:
- Generated file(s) saved under `sd21_project/outputs/`.
- Logs (if enabled) saved under `sd21_project/logs/image_log.csv`.

---

## Example API interactions

**Generate (curl)**
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"A majestic castle","negative_text":"blurry","model_choice":"sdxl","log_image":true}'
```

**Token check (curl)**
```bash
curl -X POST http://localhost:8000/check_tokens \
  -H "Content-Type: application/json" \
  -d '{"text":"A majestic castle","negative_text":"blurry"}'
```

---

## Performance & GPU considerations

- SDXL needs more VRAM than SD2.1. On RTX 5000 Ada (16 GB VRAM) you can run SDXL but be mindful of resolution and batch size.
- Use `torch_dtype=torch.float16` (as in the code) to reduce VRAM usage.
- If you encounter OOM, consider:
  - Lowering image size (512×512).
  - Enable CPU offload or model sharding (diffusers/accelerate features):
    ```python
    pipe.enable_model_cpu_offload()
    ```
  - Use a smaller model.

---

## Troubleshooting (common issues)

- **OPTIONS / CORS 405 errors** → ensure CORSMiddleware configured:
```python
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
```

- **Model downloads repeating** → check `~/.cache/huggingface/hub/` for cached files. Move/symlink if necessary.

- **Tokenization mismatch** → use the same CLIP tokenizer used by the model (`openai/clip-vit-large-patch14`).

- **Logs not appearing** → logging only happens if `log_image` was true in request body; logs saved to `logs/image_log.csv`.

---

## Future enhancements (suggestions)

- Add parameters UI (steps, guidance scale, seed).
- Add gallery UI for browsing `outputs/`.
- Add background worker queue for long-running generation tasks.
- Use websockets for progress updates.
- Allow multi-image batch generation.

---

## Sample CSV log entry (header + one row)
```
timestamp,image_name,prompt,negative_prompt,model
2025-10-01T16:42:17.345678,sdxl_image3.png,"A mountain leopard moving across snowy mountains","blurry, watermark","sdxl"
```


