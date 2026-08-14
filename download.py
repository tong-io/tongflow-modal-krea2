"""Modal download entry for krea2.

Run:
  modal run download.py::download

Requires Modal secret env `HF_TOKEN` for the gated repo: accept the Krea 2
Community License on https://huggingface.co/krea/Krea-2-Turbo first, then use
that same account's token.
Self-contained: Modal remote execution may mount only this file, so do not
import other local modules.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal


_cfg: dict[str, Any] = {}
_hf = _cfg.get("hf") if isinstance(_cfg.get("hf"), dict) else {}
REPO_ID = str(_hf.get("repoId") or "krea/Krea-2-Turbo")
REVISION = str(_hf.get("revision") or "")
MODEL_DIR = f"/models/{REPO_ID}"

# Must exist at module import time for Modal.
volume_name = str(_cfg.get("volumeName") or "models")
volume = modal.Volume.from_name(volume_name, create_if_missing=True)

model_downloader = modal.App("model_downloader")


@model_downloader.function(
    image=modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub==1.6.0",
    ),
    volumes={"/models": volume},
    timeout=3600,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def _download() -> None:
    from huggingface_hub import snapshot_download

    if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
        print(f"Model already exists at {MODEL_DIR}, skipping")
        return

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        print("Warning: HF_TOKEN is empty; the gated Krea-2-Turbo repo will return 403.")

    try:
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=MODEL_DIR,
            local_dir_use_symlinks=False,
            resume_download=True,
            revision=REVISION or None,
            token=token,
        )
    except Exception as e:
        raise RuntimeError(
            "Hugging Face download failed. krea/Krea-2-Turbo is gated: accept the "
            "Krea 2 Community License on Hugging Face and use an HF_TOKEN from the "
            f"same account. Original: {type(e).__name__}: {e}"
        ) from None
    volume.commit()
    print(f"Model downloaded to {MODEL_DIR}")


@model_downloader.local_entrypoint()
def download() -> None:
    _download.remote()
