# Copyright 2027 Simuletic. Noncommercial research and testing only.
# For commercial use, contact contact@simuletic.com. See LICENSE and NOTICE.md.
"""Locate and verify the Community bundle. Downloads are limited to data files."""

import hashlib
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO_ID = "Simuletic/drone-detection-model"
REVISION = "v1.0.0"


def verify(root):
    root = Path(root)
    if root.name == "weights" and not (root / "weights").is_dir():
        root = root.parent
    for name, expected in json.loads((PACKAGE / "checksums.json").read_text()).items():
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing {file}. Supply the complete Community weights folder."
            )
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"{name} failed its SHA-256 integrity check. Re-download the official bundle."
                )
    return root


def locate(path=None, *, offline=False):
    """Use a supplied path, a sibling weights directory or a versioned Hub snapshot."""
    path = path or os.getenv("SIMULETIC_DRONE_WEIGHTS")
    if path:
        return verify(Path(path).expanduser().resolve())
    for directory in (PACKAGE.parent, Path.cwd()):
        if (directory / "weights" / "verification" / "temporal.safetensors").is_file():
            return verify(directory)
    from huggingface_hub import snapshot_download

    files = list(json.loads((PACKAGE / "checksums.json").read_text()))
    root = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        allow_patterns=files,
        local_files_only=offline,
        token=False,
    )
    return verify(root)
