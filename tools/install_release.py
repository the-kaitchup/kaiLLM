#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install the exact release pinned by this checkout, without system changes."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request


PROJECT = Path(__file__).resolve().parents[1]
MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_EXPANDED_BYTES = 4 * 1024**3


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def release_metadata(path):
    record = json.loads(Path(path).read_text())
    if not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256", "")):
        raise ValueError("This checkout has no pinned release checksum yet")
    if not record.get("url", "").startswith("https://github.com/the-kaitchup/kaiLLM/releases/download/"):
        raise ValueError("The release URL is outside the kaiLLM GitHub repository")
    if not re.fullmatch(r"kaiLLM-[A-Za-z0-9._-]+-linux-x86_64", record.get("directory", "")):
        raise ValueError("Invalid release directory")
    return record


def download(url, target):
    total = 0
    with urllib.request.urlopen(url, timeout=60) as response, Path(target).open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES:
                raise ValueError("Release exceeds the download size limit")
            output.write(chunk)


def extract_release(archive, target, expected_directory):
    """Extract only regular files/directories under one bounded release root."""
    target = Path(target)
    total = 0
    count = 0
    seen = set()
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or ".." in path.parts or not path.parts
                    or path.parts[0] != expected_directory or "\\" in member.name
                    or not (member.isdir() or member.isfile()) or path in seen):
                raise ValueError("Unsafe or duplicate release archive member")
            seen.add(path)
            count += 1
            total += member.size
            if count > 10000 or total > MAX_EXPANDED_BYTES:
                raise ValueError("Release exceeds the extraction limit")
            destination = target.joinpath(*path.parts)
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as stream, destination.open("xb") as output:
                    shutil.copyfileobj(stream, output)
                destination.chmod(member.mode & 0o755)
    root = target / expected_directory
    if not (root / "install.sh").is_file() or not (root / "SHA256SUMS").is_file():
        raise ValueError("Incomplete release archive")
    return root


def install(archive=None, prefix=None, bin_dir=None):
    record = release_metadata(PROJECT / "release.json")
    # Temporary files stay on the normal user disk; /tmp may be a small tmpfs.
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kaillm"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="install-", dir=cache) as temporary:
        work = Path(temporary)
        if archive is None:
            archive = work / "release.tar.gz"
            print("Downloading kaiLLM " + record["version"] + "...", flush=True)
            download(record["url"], archive)
        else:
            archive = Path(archive).expanduser().resolve()
        if not archive.is_file() or sha256(archive) != record["sha256"]:
            raise ValueError("Release SHA256 differs from the checksum pinned by this checkout")
        root = extract_release(archive, work / "unpacked", record["directory"])
        command = ["bash", str(root / "install.sh")]
        if prefix is not None:
            command += ["--prefix", str(Path(prefix).expanduser())]
        # The release installer runs `python -m kaillm.install_native_runtime`. PYTHONSAFEPATH keeps the current
        # directory off its module path: run from this checkout, the checkout's kaillm/ folder would shadow the
        # installed package.
        # Always prefer uv's standalone managed CPython so `Python.h` headers are bundled for
        # Triton's CUDA driver compilation even on bare Linux systems without `python3-dev`.
        environment = {
            **os.environ,
            "PYTHONSAFEPATH": "1",
            "UV_PYTHON_PREFERENCE": os.environ.get("UV_PYTHON_PREFERENCE", "only-managed"),
        }
        if bin_dir is not None:
            environment["KAILLM_BIN_DIR"] = str(bin_dir)
        # A checkout installer publishes its launcher after validation. Omit
        # the frozen installer's success message for the private bin directory.
        stdout = subprocess.DEVNULL if bin_dir is not None else None
        subprocess.run(command, check=True, env=environment, stdout=stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Install the pinned release from a local archive")
    parser.add_argument("--prefix", type=Path, help="Use a custom isolated installation directory")
    args = parser.parse_args()
    try:
        install(args.archive, args.prefix)
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        parser.exit(1, "kaiLLM installation failed: " + str(error) + "\n")


if __name__ == "__main__":
    main()
