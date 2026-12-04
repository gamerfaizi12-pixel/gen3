# ✨ Lumen Studio

A minimal, phone-first image studio (Gemini-style UI) in front of **ComfyUI + Qwen Image Edit**, made to run on Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/lumen-studio/blob/main/notebooks/Lumen_Colab.ipynb)

**Features**

- Chat-style Create and Edit modes, with 1/2/4 images per prompt
- Workflows:
  - **Face reference** (headshot + reference image → your face in the reference shot)
  - Background swap
  - Style copy
  - More templates marked "Soon"
- Full controls on mobile: steps, CFG, canvas size, seed, denoise, sampler, scheduler, and Quality / Lightning presets
- Batch queue, Recreate (variations of any prompt or image), Gallery, Uploads and a saved-prompt library
- Live progress from ComfyUI, with jobs queued so slow first runs don't time out through the tunnel

## Run on Colab

Open `notebooks/Lumen_Colab.ipynb` in Colab, choose a GPU runtime, and run the 4 cells:

1. **Connect Google Drive**: your outputs (and optionally the models) are stored there.
2. **Install Lumen Studio**: clones this repo and ComfyUI, and installs packages and `cloudflared`.
3. **Download models**: gets Qwen Image Edit 2509 or 2511 (fp8), the text encoder, the VAE, and optionally the Lightning LoRAs. Files you already have are skipped.
4. **Run Lumen Studio**: starts ComfyUI and the Lumen server, and prints a public link to open on your phone.

## How it works

```
phone ──https──▶ cloudflared ──▶ Lumen server (FastAPI :7860) ──▶ ComfyUI (:8188) ──▶ GPU
                                 ├─ serves the UI (static/index.html)
                                 └─ /api/generate → builds a Qwen Image Edit graph → job queue
```

| Path | What |
|---|---|
| `static/index.html` | The whole mobile UI (single file) |
| `lumen/server.py` | API: `/api/health`, `/api/generate`, `/api/jobs/{id}`, `/api/jobs/{id}/cancel` |
| `lumen/workflow.py` | Builds the ComfyUI graph (TextEncodeQwenImageEditPlus, up to 3 images, Lightning LoRA when steps ≤ 8) |
| `lumen/comfy.py` | ComfyUI client: upload, queue, websocket progress, fetch result |
| `models.json` | Which model files to download (edit here to switch models) |
| `scripts/` | `install.sh`, `download_models.py`, `run.py` |

### API

`POST /api/generate` (header `Authorization: Bearer <password>` if a password is set) takes:

```json
{ "prompt": "...", "negative_prompt": "", "images": ["data:image/jpeg;base64,..."],
  "width": 1024, "height": 1024, "steps": 40, "cfg": 4, "seed": 123,
  "denoise": 1, "sampler": "euler", "scheduler": "simple", "workflow": "qwen-face" }
```

It returns `{"job_id": "..."}`. Poll `GET /api/jobs/{job_id}` until `status` is `done`; the response then includes `image`. Image 1 is the headshot and image 2 is the reference. The prompt calls them "image 1" and "image 2".

### Model notes

- **Lightning presets:** with Lightning LoRAs downloaded, choosing 4 or 8 steps applies the matching LoRA automatically. Use CFG 1 with them.
- **Create tab:** without the text-to-image model, Create uses the edit model with no input image.
- **Overriding model files:** set `LUMEN_EDIT_UNET`, `LUMEN_CLIP`, `LUMEN_VAE` or `LUMEN_LIGHTNING8` to force a specific file name.
