"""Builds ComfyUI API graphs for Qwen Image Edit (2509 / 2511) and optional Qwen-Image text-to-image."""
import fnmatch
import json
import os
import time

SAMPLERS = {"euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep", "uni_pc", "heun", "dpmpp_sde"}
SCHEDULERS = {"simple", "normal", "karras", "beta", "sgm_uniform", "exponential", "ddim_uniform"}

# Fallback patterns, used when the choice file is missing or names a file ComfyUI can't see.
PATTERNS = {
    "edit_unet": ["*qwen*image*edit*2511*", "*qwen*image*edit*2509*", "*qwen*image*edit*"],
    "t2i_unet": ["*qwen_image_fp8*", "*qwen_image_bf16*", "*qwen-image.*"],
    "clip": ["*qwen_2.5_vl_7b*", "*qwen*vl*"],
    "vae": ["*qwen_image_vae*", "*qwen*vae*"],
    "lightning4": ["*edit*4step*", "*Edit*4step*"],
    "lightning8": ["*edit*8step*", "*Edit*8step*"],
    "t2i_lightning8": ["Qwen-Image-Lightning-8step*"],
}
LOADERS = {
    "edit_unet": ("UNETLoader", "unet_name"), "t2i_unet": ("UNETLoader", "unet_name"),
    "clip": ("CLIPLoader", "clip_name"), "vae": ("VAELoader", "vae_name"),
    "lightning4": ("LoraLoaderModelOnly", "lora_name"), "lightning8": ("LoraLoaderModelOnly", "lora_name"),
    "t2i_lightning8": ("LoraLoaderModelOnly", "lora_name"),
}


class Models:
    """Finds which model files to use, preferring the ones chosen by scripts/download_models.py."""

    def __init__(self, comfy, choice_file=None):
        self.comfy = comfy
        self.choice_file = choice_file or os.environ.get("LUMEN_MODELS_FILE", "/content/lumen_selected.json")
        self._cache, self._at = None, 0

    def resolve(self, force=False):
        if self._cache and not force and time.time() - self._at < 60:
            return self._cache
        chosen = {}
        try:
            with open(self.choice_file) as f:
                chosen = json.load(f)
        except (OSError, ValueError):
            pass
        avail, out = {}, {}
        for key, (node, field) in LOADERS.items():
            if (node, field) not in avail:
                try:
                    avail[(node, field)] = self.comfy.choices(node, field)
                except Exception:
                    avail[(node, field)] = []
            names = avail[(node, field)]
            env = os.environ.get("LUMEN_" + key.upper())
            pick = None
            for want in (env, chosen.get(key)):
                if want:
                    pick = next((n for n in names if n == want or os.path.basename(n) == want), None)
                    if pick:
                        break
            if not pick:
                for pat in PATTERNS[key]:
                    hits = sorted((n for n in names if fnmatch.fnmatch(os.path.basename(n).lower(), pat.lower())),
                                  key=lambda n: ("fp8" not in n.lower(), n))
                    if hits:
                        pick = hits[0]
                        break
            out[key] = pick
        self._cache, self._at = out, time.time()
        return out


def _snap(v, lo=256, hi=2048):
    return int(max(lo, min(hi, round(int(v) / 16) * 16)))


def build(req, image_names, models):
    """req: dict from the UI. image_names: names returned by ComfyUI upload (max 3). models: Models.resolve()."""
    steps = max(1, min(150, int(req.get("steps", 40))))
    cfg = float(req.get("cfg", req.get("guidance", 4.0)))
    seed = int(req.get("seed", 0)) % (2 ** 63)
    denoise = max(0.0, min(1.0, float(req.get("denoise", req.get("strength", 1.0)) or 1.0)))
    width, height = _snap(req.get("width", 1024)), _snap(req.get("height", 1024))
    sampler = req.get("sampler") if req.get("sampler") in SAMPLERS else "euler"
    scheduler = req.get("scheduler") if req.get("scheduler") in SCHEDULERS else "simple"
    prompt = (req.get("prompt") or "").strip()
    negative = (req.get("negative_prompt") or "").strip()
    tag = "".join(c for c in (req.get("workflow") or req.get("mode") or "image") if c.isalnum() or c in "-_")[:24]

    text_only = not image_names
    use_t2i = text_only and models.get("t2i_unet")
    unet = models["t2i_unet"] if use_t2i else models.get("edit_unet")
    missing = [k for k, v in (("diffusion model", unet), ("text encoder", models.get("clip")), ("vae", models.get("vae"))) if not v]
    if missing:
        raise ValueError("Model not found in ComfyUI: " + ", ".join(missing) + ". Run the download cell.")

    lora = None
    if steps <= 8:
        if use_t2i:
            lora = models.get("t2i_lightning8")
        else:
            lora = models.get("lightning4") if steps <= 4 and models.get("lightning4") else models.get("lightning8") or models.get("lightning4")

    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["clip"], "type": "qwen_image"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
    }
    model = ["1", 0]
    if lora:
        g["4"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora, "strength_model": 1.0}}
        model = ["4", 0]
    g["5"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": 3.0}}
    g["6"] = {"class_type": "CFGNorm", "inputs": {"model": ["5", 0], "strength": 1.0}}

    if use_t2i:
        g["20"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}}
        g["21"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative or " "}}
    else:
        enc = {"clip": ["2", 0], "vae": ["3", 0]}
        for i, name in enumerate(image_names[:3]):
            nid = str(10 + i)
            g[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
            enc[f"image{i + 1}"] = [nid, 0]
        g["20"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {**enc, "prompt": prompt}}
        g["21"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {**enc, "prompt": negative}}

    if image_names and denoise < 1.0:
        # Partial denoise starts from the last image (the reference / base photo).
        last = str(10 + min(len(image_names), 3) - 1)
        g["30"] = {"class_type": "ImageScale", "inputs": {"image": [last, 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}}
        g["31"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["30", 0], "vae": ["3", 0]}}
    else:
        denoise = 1.0
        g["31"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}

    g["40"] = {"class_type": "KSampler", "inputs": {
        "model": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler,
        "positive": ["20", 0], "negative": ["21", 0], "latent_image": ["31", 0], "denoise": denoise}}
    g["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    g["42"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": f"lumen/{tag}"}}
    info = {"unet": unet, "lora": lora, "width": width, "height": height, "steps": steps, "cfg": cfg, "seed": seed}
    return g, info
