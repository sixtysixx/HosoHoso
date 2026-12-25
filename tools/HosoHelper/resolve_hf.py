"""Resolve and download GGUF models from Hugging Face URLs or repo IDs."""

import os
import re
import sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download


def resolve_and_download(target: str, dest_dir: str = "models") -> str:
    target = target.strip()
    if os.path.exists(target):
        return target

    # Strip URL prefix if present
    s = re.sub(r"^https?://huggingface\.co/", "", target).strip().rstrip("/")

    parts = s.split("/")
    if len(parts) < 2:
        return target

    repo_id = f"{parts[0]}/{parts[1]}"
    filename = None
    if len(parts) >= 4 and parts[2] in ("blob", "resolve"):
        filename = "/".join(parts[4:])

    api = HfApi()
    if not filename:
        print(f"Checking repo '{repo_id}' for GGUF files...", flush=True)
        try:
            files = api.list_repo_files(repo_id)
            ggufs = [f for f in files if f.endswith(".gguf")]
            if ggufs:
                # Prefer BF16, F16, FP16, Q8, or first
                prio = [
                    g
                    for g in ggufs
                    if any(k in g.lower() for k in ("bf16", "f16", "fp16", "q8"))
                ]
                filename = prio[0] if prio else ggufs[0]
                print(f"Selected '{filename}' from repo '{repo_id}'", flush=True)
        except Exception as e:
            print(f"Repo check error: {e}", flush=True)

        if not filename:
            # Check if there is a GGUF repo variant
            model_name = parts[1]
            print(
                f"No GGUF in '{repo_id}'. Searching for '{model_name} GGUF'...",
                flush=True,
            )
            try:
                results = list(api.list_models(search=f"{model_name} GGUF", limit=5))
                for res in results:
                    files = api.list_repo_files(res.id)
                    ggufs = [f for f in files if f.endswith(".gguf")]
                    if ggufs:
                        repo_id = res.id
                        prio = [
                            g
                            for g in ggufs
                            if any(
                                k in g.lower() for k in ("bf16", "f16", "fp16", "q8")
                            )
                        ]
                        filename = prio[0] if prio else ggufs[0]
                        print(f"Found GGUF in '{repo_id}': '{filename}'", flush=True)
                        break
            except Exception as e:
                print(f"Search error: {e}", flush=True)

    if not filename:
        raise ValueError(f"Could not find any GGUF file in or matching '{target}'")

    os.makedirs(dest_dir, exist_ok=True)
    local_target = Path(dest_dir) / filename
    if local_target.exists():
        print(f"Using already downloaded file: {local_target}", flush=True)
        return str(local_target.resolve())

    print(f"Downloading '{filename}' from '{repo_id}' to '{dest_dir}'...", flush=True)
    downloaded_path = hf_hub_download(
        repo_id=repo_id, filename=filename, local_dir=dest_dir
    )
    print(f"Download complete: {downloaded_path}", flush=True)
    return str(Path(downloaded_path).resolve())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: resolve_hf.py <url_or_repo> [dest_dir]")
        sys.exit(1)
    target_arg = sys.argv[1]
    dest = sys.argv[2] if len(sys.argv) > 2 else "models"
    path = resolve_and_download(target_arg, dest)
    print(f"RESOLVED_MODEL_PATH={path}")
