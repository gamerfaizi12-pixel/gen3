"""Small client for the ComfyUI HTTP + websocket API."""
import json
import threading
import time
import uuid

import requests

try:
    import websocket  # websocket-client
except ImportError:  # progress is optional
    websocket = None


class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, url="http://127.0.0.1:8188"):
        self.url = url.rstrip("/")
        self.client_id = uuid.uuid4().hex
        self.progress = {}  # prompt_id -> {"value", "max", "node"}
        self._ws_thread = None

    # ---------- basic ----------
    def alive(self):
        try:
            return requests.get(self.url + "/system_stats", timeout=3).ok
        except requests.RequestException:
            return False

    def choices(self, node, field):
        """Filenames ComfyUI can see for a loader input, e.g. ('UNETLoader', 'unet_name')."""
        r = requests.get(f"{self.url}/object_info/{node}", timeout=15)
        r.raise_for_status()
        spec = r.json()[node]["input"]["required"][field]
        opts = spec[0] if isinstance(spec[0], list) else spec[1].get("options", [])
        return list(opts)

    def upload(self, data: bytes, name: str):
        files = {"image": (name, data, "application/octet-stream")}
        r = requests.post(self.url + "/upload/image", files=files, data={"overwrite": "true"}, timeout=60)
        if not r.ok:
            raise ComfyError(f"upload failed: {r.status_code} {r.text[:200]}")
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def queue(self, graph: dict):
        self._ensure_ws()
        r = requests.post(self.url + "/prompt", json={"prompt": graph, "client_id": self.client_id}, timeout=30)
        if not r.ok:
            try:
                j = r.json()
                errs = j.get("node_errors") or {}
                msg = j.get("error", {}).get("message", "")
                details = "; ".join(
                    f"{v.get('class_type')}: {e.get('message')} {e.get('details', '')}".strip()
                    for v in errs.values() for e in v.get("errors", [])
                )
                raise ComfyError(f"{msg} {details}".strip() or r.text[:300])
            except ValueError:
                raise ComfyError(r.text[:300])
        return r.json()["prompt_id"]

    def wait(self, prompt_id, timeout=1800, cancelled=lambda: False):
        start = time.time()
        while time.time() - start < timeout:
            if cancelled():
                self.interrupt()
                raise ComfyError("cancelled")
            r = requests.get(f"{self.url}/history/{prompt_id}", timeout=15)
            if r.ok and prompt_id in r.json():
                h = r.json()[prompt_id]
                st = h.get("status", {})
                if st.get("status_str") == "error":
                    msg = "generation failed"
                    for kind, data in st.get("messages", []):
                        if kind == "execution_error":
                            msg = f"{data.get('node_type')}: {data.get('exception_message', '').strip()}"
                    raise ComfyError(msg)
                for out in h.get("outputs", {}).values():
                    for img in out.get("images", []):
                        return img
                if st.get("completed"):
                    raise ComfyError("finished without an image")
            time.sleep(0.7)
        raise ComfyError("timed out")

    def fetch(self, img):
        r = requests.get(self.url + "/view", params={"filename": img["filename"], "subfolder": img.get("subfolder", ""), "type": img.get("type", "output")}, timeout=60)
        r.raise_for_status()
        return r.content

    def interrupt(self):
        try:
            requests.post(self.url + "/interrupt", timeout=5)
        except requests.RequestException:
            pass

    def queue_remaining(self):
        try:
            return requests.get(self.url + "/prompt", timeout=5).json()["exec_info"]["queue_remaining"]
        except Exception:
            return None

    # ---------- live progress over websocket ----------
    def _ensure_ws(self):
        if websocket is None or (self._ws_thread and self._ws_thread.is_alive()):
            return
        self._ws_thread = threading.Thread(target=self._ws_loop, daemon=True)
        self._ws_thread.start()

    def _ws_loop(self):
        ws_url = self.url.replace("http", "ws", 1) + f"/ws?clientId={self.client_id}"
        while True:
            try:
                ws = websocket.create_connection(ws_url, timeout=30)
                while True:
                    msg = ws.recv()
                    if not isinstance(msg, str):
                        continue  # binary preview frames
                    m = json.loads(msg)
                    d = m.get("data") or {}
                    pid = d.get("prompt_id")
                    if not pid:
                        continue
                    p = self.progress.setdefault(pid, {})
                    if m["type"] == "progress":
                        p.update(value=d.get("value"), max=d.get("max"))
                    elif m["type"] == "executing":
                        p.update(node=d.get("node"), value=None, max=None)
            except Exception:
                time.sleep(2)
