"""Starts ComfyUI (in the background), the Lumen server, and a public tunnel for your phone.

  python scripts/run.py [--password secret] [--tunnel cloudflare|ngrok|none]
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def tail(path, n=25):
    try:
        return "".join(Path(path).read_text(errors="replace").splitlines(True)[-n:])
    except OSError:
        return ""


def start_comfy(a):
    cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(a.comfy_port), "--disable-auto-launch",
           "--output-directory", a.output_dir]
    if os.path.exists(a.extra_paths):
        cmd += ["--extra-model-paths-config", a.extra_paths]
    cmd += a.comfy_args.split()
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    log = open(a.log, "w")
    print("▶ Starting ComfyUI…", flush=True)
    p = subprocess.Popen(cmd, cwd=a.comfy_dir, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{a.comfy_port}/system_stats"
    for _ in range(300):
        if p.poll() is not None:
            sys.exit("ComfyUI stopped while starting:\n" + tail(a.log))
        try:
            if requests.get(url, timeout=2).ok:
                print("✓ ComfyUI is up", flush=True)
                return p
        except requests.RequestException:
            pass
        time.sleep(1)
    sys.exit("ComfyUI did not start in 5 minutes:\n" + tail(a.log))


def start_lumen(a):
    import uvicorn
    os.environ["COMFY_URL"] = f"http://127.0.0.1:{a.comfy_port}"
    os.environ["LUMEN_PASSWORD"] = a.password
    os.environ["LUMEN_MODELS_FILE"] = a.selected
    from lumen.server import app
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=a.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(60):
        try:
            if requests.get(f"http://127.0.0.1:{a.port}/api/health", timeout=2).ok:
                print("✓ Lumen server is up", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    sys.exit("Lumen server did not start")


def start_tunnel(a):
    if a.tunnel == "cloudflare":
        p = subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{a.port}"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 60
        for line in p.stdout:
            m = re.search(r"https://(?!api\.)[-a-z0-9]+\.trycloudflare\.com", line)
            if m:
                threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()  # keep draining
                return m.group(0)
            if time.time() > deadline:
                break
        print("! cloudflared did not give a link")
    elif a.tunnel == "ngrok":
        from pyngrok import ngrok
        if a.ngrok_token:
            ngrok.set_auth_token(a.ngrok_token)
        return ngrok.connect(a.port).public_url
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", default="/content/ComfyUI")
    ap.add_argument("--comfy-port", type=int, default=8188)
    ap.add_argument("--comfy-args", default="", help="extra ComfyUI flags, e.g. '--lowvram'")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--password", default=os.environ.get("LUMEN_PASSWORD", ""))
    ap.add_argument("--tunnel", default="cloudflare", choices=["cloudflare", "ngrok", "none"])
    ap.add_argument("--ngrok-token", default=os.environ.get("NGROK_TOKEN", ""))
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/Lumen/outputs" if os.path.isdir("/content/drive/MyDrive") else "/content/outputs")
    ap.add_argument("--extra-paths", default="/content/lumen_extra_paths.yaml")
    ap.add_argument("--selected", default="/content/lumen_selected.json")
    ap.add_argument("--log", default="/content/comfyui.log")
    a = ap.parse_args()

    comfy = start_comfy(a)
    start_lumen(a)
    url = start_tunnel(a)

    print("\n" + "━" * 52)
    if url:
        print(f"  📱 Open on your phone:  {url}")
    print(f"  🖥  Local:               http://127.0.0.1:{a.port}")
    if a.password:
        print("  🔑 Password: enter it in Lumen → ☰ → Settings → API key")
    print(f"  💾 Images also saved to: {a.output_dir}/lumen")
    print("━" * 52)
    print("Keep this cell running. Stop it (■) to shut Lumen down.\n", flush=True)

    try:
        while True:
            if comfy.poll() is not None:
                print("ComfyUI stopped:\n" + tail(a.log))
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        comfy.terminate()
        print("Lumen stopped.")


if __name__ == "__main__":
    main()
