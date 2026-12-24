# SPDX-License-Identifier: Apache-2.0
"""Resolve explicit GGUF references through the normal Hugging Face cache."""

import os
from pathlib import Path, PurePosixPath
import re


REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def validate_filename(filename, suffixes=(".gguf",)):
    path = PurePosixPath(filename)
    if (not filename or path.is_absolute() or ".." in path.parts
            or "\\" in filename or not any(filename.lower().endswith(s) for s in suffixes)):
        allowed = " or ".join(suffixes)
        raise ValueError(f"Use a repository-relative {allowed} filename without parent traversal")
    return filename


def resolve_ple(reference, *, revision="main", dry_run=False):
    """Resolve an external Qwen4 PLE/Engram file (local path or HF owner/repo:path/to/file.gguf_file)."""
    local = Path(reference).expanduser()
    if local.is_file():
        return os.path.abspath(local)
    if reference.startswith("hf://"):
        parts = reference[5:].split("/", 2)
        if len(parts) != 3:
            raise ValueError("Use hf://owner/repository/path/to/engram.gguf_file")
        repository, filename = "/".join(parts[:2]), parts[2]
    elif ":" in reference:
        repository, filename = reference.split(":", 1)
    else:
        raise ValueError(f"PLE/Engram file not found: {reference}")
    if not REPOSITORY.fullmatch(repository):
        raise ValueError("Use an existing local PLE file or owner/repository:path/to/engram.gguf_file")
    filename = validate_filename(filename, suffixes=(".gguf", ".gguf_file"))
    if dry_run:
        return repository + ":" + filename
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repository, filename=filename, revision=revision)


def resolve_model(reference, *, filename=None, revision="main", dry_run=False):
    """Return a local checkpoint path; dry runs never download model files."""
    local = Path(reference).expanduser()
    if local.is_dir() and ((local / "config.json").is_file() or (local / "params.json").is_file()):
        if filename is not None:
            raise ValueError("--filename applies only to a Hugging Face repository")
        return os.path.abspath(local)
    if local.is_file():
        if filename is not None:
            raise ValueError("--filename applies only to a Hugging Face repository")
        if local.suffix.lower() != ".gguf":
            raise ValueError("The model must be a GGUF file")
        # Keep the path as given (absolute, symlinks not followed). A Hugging Face cache entry
        # snapshots/<rev>/<name>.gguf is a symlink to blobs/<sha256>; resolving it loses the
        # .gguf name that the loaders and shard discovery rely on (issue #3).
        return os.path.abspath(local)
    if reference.startswith("hf://"):
        parts = reference[5:].split("/", 2)
        if len(parts) != 3 or filename is not None:
            raise ValueError("Use hf://owner/repository/filename.gguf")
        repository, filename = "/".join(parts[:2]), parts[2]
    elif ":" in reference:
        repository, embedded = reference.split(":", 1)
        if filename is not None:
            raise ValueError("Specify the GGUF filename once")
        filename = embedded
    else:
        repository = reference
    if not REPOSITORY.fullmatch(repository):
        raise ValueError("Use an existing GGUF path or owner/repository:filename.gguf")
    if filename is not None:
        filename = validate_filename(filename)
    if dry_run:
        return repository + (":" + filename if filename else "")
    from huggingface_hub import hf_hub_download, list_repo_files

    if filename is None:
        all_files = list_repo_files(repository, revision=revision)
        files = [name for name in all_files if name.lower().endswith(".gguf")]
        if not files:
            has_cfg = "config.json" in all_files or "params.json" in all_files
            has_sf = any(
                name.lower().endswith(".safetensors")
                and not Path(name).name.lower().startswith("cal_trace")
                for name in all_files
            )
            if has_cfg and has_sf:
                from huggingface_hub import snapshot_download

                return snapshot_download(
                    repo_id=repository,
                    revision=revision,
                    ignore_patterns=["cal_trace*"],
                )
        if len(files) != 1:
            raise ValueError("This repository needs an explicit GGUF filename: "
                             "kaillm serve owner/repository:filename.gguf")
        filename = validate_filename(files[0])
    first_path = hf_hub_download(repo_id=repository, filename=filename, revision=revision)
    match = _SPLIT_GGUF_RE.match(filename)
    if match is not None:
        count = int(match["count"])
        prefix = match["prefix"]
        for shard_idx in range(1, count + 1):
            shard_name = f"{prefix}-{shard_idx:05d}-of-{count:05d}.gguf"
            if shard_name != filename:
                hf_hub_download(repo_id=repository, filename=shard_name, revision=revision)
    return first_path
