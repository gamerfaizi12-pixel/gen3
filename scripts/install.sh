#!/usr/bin/env bash
# Installs ComfyUI + Lumen Studio on Google Colab (or any Linux box with an NVIDIA GPU).
# Usage: bash scripts/install.sh [COMFY_DIR]
set -euo pipefail
LUMEN_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COMFY_DIR="${1:-/content/ComfyUI}"

echo "==> ComfyUI → $COMFY_DIR"
if [ -d "$COMFY_DIR/.git" ]; then
  git -C "$COMFY_DIR" pull --ff-only -q || echo "   (could not update ComfyUI, keeping current version)"
else
  git clone -q --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY_DIR"
fi

echo "==> Python packages (keeps Colab's own torch)"
# Drop torch lines so pip does not replace Colab's CUDA build of PyTorch.
grep -viE '^(torch|torchvision|torchaudio)([<>=~ ].*)?$' "$COMFY_DIR/requirements.txt" > /tmp/comfy_reqs.txt
pip install -q -r /tmp/comfy_reqs.txt
pip install -q -r "$LUMEN_DIR/requirements.txt"

echo "==> cloudflared (public link for your phone)"
if ! command -v cloudflared >/dev/null 2>&1; then
  wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /usr/local/bin/cloudflared
fi

python - <<'PY'
import torch
print("==> GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE — switch runtime to GPU")
PY
echo "==> Lumen installed."
