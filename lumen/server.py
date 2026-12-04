"""Lumen API + UI server. Talks to a local ComfyUI and serves the mobile UI.

Endpoints
  GET  /                    the UI
  GET  /api/health          status (no password needed)
  POST /api/generate        queue an image  -> {"job_id": ...}
  GET  /api/jobs/{id}       poll a job      -> {"status", "message", "image"?, "seed"?}
  POST /api/jobs/{id}/cancel
"""
import base64
import collections
import io
import os
import queue
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from .comfy import Comfy, ComfyError
from .workflow import Models, build

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
PASSWORD = os.environ.get("LUMEN_PASSWORD", "")
comfy = Comfy(os.environ.get("COMFY_URL", "http://127.0.0.1:8188"))
models = Models(comfy)

app = FastAPI(title="Lumen Studio", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

JOBS = collections.OrderedDict()   # job_id -> dict
WORK = queue.Queue()
LOCK = threading.Lock()


def _auth(request: Request):
    if PASSWORD and request.headers.get("authorization", "") != f"Bearer {PASSWORD}":
        raise HTTPException(401, "Wrong or missing password (set it in Lumen > Settings > API key)")


def _decode(data_url: str):
    head, _, b64 = data_url.partition(",")
    raw = base64.b64decode(b64 or head)
    img = Image.open(io.BytesIO(raw))
    img.load()
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _status_text(job):
    pid = job.get("prompt_id")
    p = comfy.progress.get(pid, {}) if pid else {}
    if p.get("max"):
        return f"Step {p['value']}/{p['max']}", p["value"] / p["max"]
    if p.get("node") in ("1", "2", "3", "4"):
        return "Loading models (first run takes a few minutes)…", None
    return job.get("message", "Working…"), None


def _worker():
    while True:
        job_id = WORK.get()
        job = JOBS.get(job_id)
        if not job or job["status"] == "cancelled":
            continue
        req = job.pop("req")
        try:
            job.update(status="running", message="Uploading images…")
            names = [comfy.upload(_decode(d), f"lumen_{job_id}_{i}.png") for i, d in enumerate((req.get("images") or [])[:3])]
            job["message"] = "Starting…"
            graph, info = build(req, names, models.resolve())
            job["info"] = info
            job["prompt_id"] = comfy.queue(graph)
            out = comfy.wait(job["prompt_id"], cancelled=lambda: job["status"] == "cancelled")
            png = comfy.fetch(out)
            im = Image.open(io.BytesIO(png)).convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=94)
            job.update(status="done", message="Done", image="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                       file=out.get("filename"))
        except (ComfyError, ValueError) as e:
            job.update(status="cancelled" if str(e) == "cancelled" else "error", message=str(e))
        except Exception as e:  # keep the worker alive
            job.update(status="error", message=f"{type(e).__name__}: {e}")
        finally:
            comfy.progress.pop(job.get("prompt_id"), None)
            job["finished"] = time.time()


threading.Thread(target=_worker, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest")
def manifest():
    return JSONResponse({"name": "Lumen Studio", "short_name": "Lumen", "start_url": "/", "display": "standalone",
                         "background_color": "#131314", "theme_color": "#131314",
                         "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}]},
                        media_type="application/manifest+json")


@app.get("/icon.svg")
def icon():
    return FileResponse(STATIC / "icon.svg", media_type="image/svg+xml")


@app.get("/api/health")
def health():
    ok = comfy.alive()
    m = models.resolve() if ok else {}
    return {"lumen": True, "comfy": ok, "auth_required": bool(PASSWORD),
            "models": m, "queue": comfy.queue_remaining() if ok else None,
            "jobs_waiting": WORK.qsize()}


@app.post("/api/generate")
async def generate(request: Request):
    _auth(request)
    req = await request.json()
    if not (req.get("prompt") or "").strip():
        raise HTTPException(400, "Prompt is empty")
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {"id": job_id, "status": "queued", "message": "Waiting in queue…", "req": req,
                        "seed": req.get("seed"), "created": time.time()}
        while len(JOBS) > 60:
            JOBS.popitem(last=False)
    WORK.put(job_id)
    return {"job_id": job_id, "position": WORK.qsize()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    _auth(request)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job (the server may have restarted)")
    out = {k: job.get(k) for k in ("id", "status", "message", "seed", "info")}
    if job["status"] == "running":
        out["message"], out["progress"] = _status_text(job)
    if job["status"] == "done":
        out["image"] = job["image"]
    return out


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str, request: Request):
    _auth(request)
    job = JOBS.get(job_id)
    if job and job["status"] in ("queued", "running"):
        job["status"] = "cancelled"
        job["message"] = "cancelled"
    return {"ok": True}
