"""Downloads the Qwen Image Edit models for ComfyUI and records which files Lumen should use.

  python scripts/download_models.py --version 2509 --models-dir /content/models \
      [--lightning] [--text-to-image] [--search-dir /content/drive/MyDrive/ComfyUI/models]

Files already present in --models-dir or any --search-dir are not downloaded again.
Writes:
  /content/lumen_extra_paths.yaml   (tells ComfyUI where the models are)
  /content/lumen_selected.json      (tells Lumen which file is which)
"""
import argparse
import fnmatch
import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parent.parent
SUBDIRS = {"diffusion_models": ["diffusion_models", "unet"], "text_encoders": ["text_encoders", "clip"], "vae": ["vae"], "loras": ["loras"]}


def find_existing(name, dirs, folder):
    for d in dirs:
        for sub in SUBDIRS[folder]:
            base = Path(d) / sub
            if not base.is_dir():
                continue
            for p in base.rglob(name):
                if p.is_file() and p.stat().st_size > 1_000_000:
                    return p
    return None


def resolve_remote(spec, token):
    """Returns the repo path to download: the exact path if it exists, else the best glob match."""
    try:
        files = list_repo_files(spec["repo"], token=token)
    except Exception as e:
        print(f"   ! could not list {spec['repo']}: {e}")
        return spec["path"]
    if spec["path"] in files:
        return spec["path"]
    hits = sorted(fnmatch.filter(files, spec.get("glob", "")), key=lambda f: ("fp8" not in f.lower(), len(f)))
    if hits:
        print(f"   · {os.path.basename(spec['path'])} renamed upstream → using {hits[0]}")
        return hits[0]
    raise FileNotFoundError(f"{spec['path']} not found in {spec['repo']}")


def fetch(key, spec, folder, models_dir, search, token):
    remote_name = os.path.basename(spec["path"])
    hit = find_existing(remote_name, search, folder)
    if hit:
        print(f"✓ {key:15s} {hit.name} (already there)")
        return hit.name
    path = resolve_remote(spec, token)
    name = os.path.basename(path)
    hit = find_existing(name, search, folder)
    if hit:
        print(f"✓ {key:15s} {hit.name} (already there)")
        return hit.name
    dest_dir = Path(models_dir) / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"↓ {key:15s} {name} from {spec['repo']} …", flush=True)
    tmp = dest_dir / ".dl"
    got = hf_hub_download(spec["repo"], path, local_dir=tmp, token=token)
    shutil.move(got, dest_dir / name)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"✓ {key:15s} {name} ({(dest_dir / name).stat().st_size / 1e9:.1f} GB)")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="2509", help="Qwen Image Edit version: 2509 or 2511")
    ap.add_argument("--models-dir", default="/content/models")
    ap.add_argument("--search-dir", action="append", default=[], help="extra folders that may already hold models (e.g. your Drive ComfyUI/models)")
    ap.add_argument("--lightning", action="store_true", help="also get the 4/8-step Lightning LoRAs")
    ap.add_argument("--text-to-image", action="store_true", help="also get Qwen-Image for the Create tab (~20 GB)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or None)
    ap.add_argument("--extra-paths", default="/content/lumen_extra_paths.yaml")
    ap.add_argument("--selected", default="/content/lumen_selected.json")
    a = ap.parse_args()

    cat = json.loads((ROOT / "models.json").read_text())
    if a.version not in cat["versions"]:
        sys.exit(f"Unknown version {a.version}; choose from {', '.join(cat['versions'])}")
    want = dict(cat["shared"])
    v = cat["versions"][a.version]
    want["edit_unet"] = v["edit_unet"]
    if a.lightning:
        want["lightning4"], want["lightning8"] = v["lightning4"], v["lightning8"]
    if a.text_to_image:
        want.update(cat["t2i"])

    search = [a.models_dir] + [d for d in a.search_dir if d]
    chosen, failed = {}, []
    for key, spec in want.items():
        try:
            chosen[key] = fetch(key, spec, cat["folders"][key], a.models_dir, search, a.hf_token)
        except Exception as e:
            failed.append(key)
            print(f"✗ {key:15s} {e}")

    with open(a.extra_paths, "w") as f:
        for i, d in enumerate(search):
            f.write(f"lumen_{i}:\n    base_path: {d}\n")
            for folder, subs in SUBDIRS.items():
                f.write(f"    {folder}: |\n" + "".join(f"        {s}\n" for s in subs))
    Path(a.selected).write_text(json.dumps(chosen, indent=2))
    print(f"\nModel folders written to {a.extra_paths}")
    if failed:
        required = {"edit_unet", "clip", "vae"} & set(failed)
        print(("✗ Missing required models: " + ", ".join(sorted(required))) if required else "Optional models missing: " + ", ".join(failed))
        if required:
            sys.exit(1)
    print("✓ All set. Run the next cell to start Lumen.")


if __name__ == "__main__":
    main()
