#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install the checked-out x86-64 runtime over the pinned release dependencies."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kaillm._platform import IS_WINDOWS, exclusive_file_lock

from install_release import install as install_release, release_metadata


PROJECT = Path(__file__).resolve().parents[1]
OWNER = ".kaillm-checkout"
READY = ".kaillm-checkout-ready"
STAMP = "checkout-source.sha256"
REVISION_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def read_source(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid checkout file: {relative}")
    return path.read_bytes()


def checkout_files(project):
    release = release_metadata(project / "release.json")
    source = (project / "runtime-source").resolve()
    lock = read_source(source, "source-lock.json")
    locked_files = json.loads(lock).get("source_files")
    if not isinstance(locked_files, dict) or not locked_files:
        raise ValueError("The checkout must contain a nonempty runtime source lock")
    files = {}
    for name, expected in locked_files.items():
        relative = PurePosixPath(name)
        if (relative.is_absolute() or not relative.parts or ".." in relative.parts
                or relative.as_posix() != name or "\\" in name):
            raise ValueError(f"Invalid path in the runtime source lock: {name}")
        data = read_source(source, relative)
        if sha256(data) != expected:
            raise ValueError(f"Source hash does not match the checkout lock: {name}")
        target = Path("_runtime") / relative
        if relative.parts[0] == "vllm-overrides":
            if len(relative.parts) < 3 or relative.parts[1] != "vllm":
                raise ValueError(f"Invalid vLLM override: {name}")
            target = Path("_runtime/compatible-vllm/core", *relative.parts[1:])
        if target in files:
            raise ValueError(f"Duplicate runtime target: {target}")
        files[target] = data
    if Path("_runtime", STAMP) in files:
        raise ValueError(f"The checkout lock cannot supply {STAMP}")
    package = (project / "kaillm").resolve()
    python_files = {p.name: read_source(package, p.name) for p in package.glob("*.py")}
    if not {"__init__.py", "cli.py", "install_native_runtime.py"} <= python_files.keys():
        raise ValueError("The checkout is missing kaiLLM package files")
    files.update({Path(name): data for name, data in python_files.items()})
    identity = {
        "schema": 1,
        "release": release["sha256"],
        "source": sha256(lock),
        "package": {name: sha256(data) for name, data in python_files.items()},
    }
    return sha256(json.dumps(identity, sort_keys=True).encode()), files


@contextmanager
def install_lock(base):
    # Keep the file in place so concurrent installers always lock the same inode.
    lock_path = base / ".kaillm-checkout.lock"
    if IS_WINDOWS:
        with lock_path.open("a+") as lock:
            with exclusive_file_lock(lock):
                yield
        return
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(lock_path, flags, 0o600), "r+") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("Invalid checkout installation lock")
        with exclusive_file_lock(lock):
            yield


def owns_prefix(prefix, marker, revision):
    path = prefix / marker
    return not path.is_symlink() and path.is_file() and path.read_text().strip() == revision


def prepare_prefix(base, prefix, revision):
    if prefix.is_symlink() or (prefix.exists() and not prefix.is_dir()):
        raise ValueError(f"Refusing to modify an unmanaged path: {prefix}")
    if prefix.exists():
        if not owns_prefix(prefix, OWNER, revision):
            raise ValueError(f"Refusing to modify an unmanaged directory: {prefix}")
        return
    # Publish the marker and empty directory together. The venv is then built
    # at its permanent address because the private ELF loader uses that path.
    with tempfile.TemporaryDirectory(prefix=".kaillm-prefix-", dir=base) as temporary:
        staged = Path(temporary) / "prefix"
        staged.mkdir(mode=0o700)
        (staged / OWNER).write_text(revision + "\n")
        (staged / ".kaillm-installation").write_text("kaiLLM checkout dependencies\n")
        staged.rename(prefix)


def atomic_write(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def installed_package(prefix, python):
    purelib = subprocess.check_output(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    package = (Path(purelib) / "kaillm").resolve()
    if not package.is_relative_to(prefix / "venv") or not (package / "_runtime/compatible-vllm/core").is_dir():
        raise ValueError("The pinned release did not install a complete runtime")
    return package


def overlay(package, files, revision):
    for name, data in files.items():
        target = package / name
        if not target.parent.resolve().is_relative_to(package):
            raise ValueError(f"Runtime path escapes the installed package: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(target, data)
        if target.suffix == ".py":
            cache = target.parent / "__pycache__"
            if cache.is_symlink():
                raise ValueError(f"Runtime cache is a symbolic link: {cache}")
            for compiled in cache.glob(f"{target.stem}.*.pyc"):
                compiled.unlink()
    atomic_write(package / "_runtime" / STAMP, (revision + "\n").encode())


def _python_has_headers(python):
    if not Path(python).is_file():
        return False
    probe = "from pathlib import Path; import sysconfig; raise SystemExit(0 if (Path(sysconfig.get_path('include') or '') / 'Python.h').is_file() else 1)"
    try:
        return subprocess.run([str(python), "-I", "-c", probe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def validate(python, package, revision):
    probe = (
        "from pathlib import Path\n"
        "import sys, sysconfig\n"
        "from kaillm.cli import payload_root\n"
        "root = payload_root()\n"
        f"if root != Path(sys.argv[1]) / '_runtime' or (root / {STAMP!r}).read_text().strip() != sys.argv[2]:\n"
        "    raise RuntimeError('The interpreter did not load the checkout runtime')\n"
        "inc = Path(sysconfig.get_path('include') or '') / 'Python.h'\n"
        "if not inc.is_file():\n"
        "    raise RuntimeError(f'Installed venv Python is missing C development headers ({inc}); Triton requires Python.h')\n"
    )
    subprocess.run([str(python), "-IB", "-c", probe, str(package), revision], check=True)
    subprocess.run([str(python), "-IB", str(package / "_runtime/deployment/serve.py"), "--help"],
                   stdout=subprocess.DEVNULL, check=True)


def hydrate_kernel_bundle(python, log, bundle=None):
    """Hydrate a prebuilt arch-tagged kernel + _C_gguf release bundle before local nvcc builds.
    Best effort: if no bundle is configured/cached or hydration warns, local compilation proceeds."""
    warned = 3
    cmd = [str(python), "-IBu", "-m", "kaillm.kernel_bundle", "hydrate"]
    if bundle:
        cmd.append(str(bundle))
    try:
        completed = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        if completed.stdout.strip():
            print(completed.stdout.strip(), flush=True)
        if log and (completed.stdout or completed.stderr):
            Path(log).write_text((completed.stdout or "") + "\n" + (completed.stderr or ""), encoding="utf-8")
        status = completed.returncode
    except (OSError, subprocess.SubprocessError) as error:
        status = error
    if status not in (0, warned):
        print(f"Warning: kernel bundle hydration failed ({status}); falling back to local compilation. "
              f"Details: {log}", flush=True)
    return status == 0


def build_gguf_extension(python, log):
    """The GGUF CUDA extension for RTX 30-series GPUs (kaillm/gguf_extension.py), built with the installed
    interpreter; its output streams into the installation output. Best effort: any failure keeps the Triton paths and
    never fails the installation."""
    warned = 3      # kaillm.gguf_extension.WARNED: the module printed its own warning
    try:
        completed = subprocess.run([str(python), "-IBu", "-m", "kaillm.gguf_extension", "build", "--log", str(log)],
                                   stdin=subprocess.DEVNULL, timeout=2 * 3600)
        status = completed.returncode
    except (OSError, subprocess.SubprocessError) as error:
        status = error
    if status not in (0, warned):
        print(f"Warning: the GGUF CUDA extension was not built ({status}); decode uses Triton fallbacks. "
              f"Details: {log}", flush=True)
    return status == 0


def install_flashinfer_cache(python, log):
    """Install the single architecture-matched FlashInfer precompiled JIT cache wheel (115-298 MB)
    so fresh GPU boots skip the ~13 min `flashinfer.jit` `topk.so` compile. Best effort: never fails installation."""
    warned = 3
    try:
        completed = subprocess.run(
            [str(python), "-IBu", "-m", "kaillm.flashinfer_cache", "install", "--log", str(log)],
            stdin=subprocess.DEVNULL,
            timeout=900,
        )
        status = completed.returncode
    except (OSError, subprocess.SubprocessError) as error:
        status = error
    if status not in (0, warned):
        print(f"Warning: FlashInfer precompiled JIT cache was not installed ({status}); first startup may JIT-compile. "
              f"Details: {log}", flush=True)
    return status == 0


def prebuild_gguf_mma(python, log):
    """Precompile the shared sm_80+ GGUF Tensor Core MMA kernel library (`gguf_mma_moe.cu`)
    into the persistent user cache during installation so the first `kaillm serve` does not stall
    for 2-3 minutes on nvcc. Best effort: any failure falls back to on-demand compilation."""
    warned = 3
    try:
        completed = subprocess.run(
            [str(python), "-IBu", "-m", "kaillm.gguf_extension", "prebuild-mma", "--log", str(log)],
            stdin=subprocess.DEVNULL,
            timeout=1800,
        )
        status = completed.returncode
    except (OSError, subprocess.SubprocessError) as error:
        status = error
    if status not in (0, warned):
        print(f"Warning: GGUF MMA kernel prebuild was skipped ({status}); first startup will compile on demand. "
              f"Details: {log}", flush=True)
    return status == 0


def _dir_size_bytes(path):
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def _format_bytes(nbytes):
    gib = 1024 ** 3
    mib = 1024 ** 2
    if nbytes >= gib // 10:
        return f"{nbytes / gib:.1f} GiB"
    if nbytes >= mib // 10:
        return f"{nbytes / mib:.1f} MiB"
    return f"{max(1, nbytes // 1024)} KiB"


def prune_stale_prefixes(base, keep_revision, *, out=print):
    """Remove superseded kaiLLM checkout environments under `base` after the new launcher is published.

    Only directories whose name is a 64-hex checkout revision AND whose `.kaillm-checkout` ownership
    marker matches that exact revision are touched. Set `KAILLM_KEEP_OLD_CHECKOUTS=1` to disable.
    """
    if os.environ.get("KAILLM_KEEP_OLD_CHECKOUTS", "").strip().lower() in ("1", "true", "yes", "on"):
        return []
    removed = []
    freed_bytes = 0
    try:
        entries = sorted(Path(base).iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        name = entry.name
        if name == keep_revision or not REVISION_RE.fullmatch(name):
            continue
        if entry.is_symlink() or not entry.is_dir():
            continue
        try:
            if not owns_prefix(entry, OWNER, name):
                continue
        except OSError:
            continue
        size = _dir_size_bytes(entry)
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed.append(entry)
            freed_bytes += size
    if removed:
        noun = "environment" if len(removed) == 1 else "environments"
        out(f"Pruned {len(removed)} old checkout {noun} (~{_format_bytes(freed_bytes)} freed).")
    return removed


def publish(python, launcher, target):
    command = (
        "from pathlib import Path; import sys; "
        "from kaillm.install_native_runtime import write_launcher; "
        "write_launcher(Path(sys.argv[1]), Path(sys.argv[2]))"
    )
    subprocess.run([str(python), "-IB", "-c", command, str(launcher), str(target)], check=True)


def install(project=PROJECT, archive=None, prefix=None, kernel_bundle=None):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("The x86-64 checkout installer requires Linux x86-64")
    revision, files = checkout_files(project)
    default_base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "kaillm/main"
    base = Path(prefix or os.environ.get("KAILLM_INSTALL_DIR") or default_base).expanduser().resolve()
    destination = base / revision
    launcher = Path(os.environ.get("KAILLM_BIN_DIR") or Path.home() / ".local/bin").expanduser() / "kaillm"
    python = destination / "venv/bin/python"
    base.mkdir(parents=True, exist_ok=True)
    with install_lock(base):
        prepare_prefix(base, destination, revision)
        ready = owns_prefix(destination, READY, revision)
        if ready and not _python_has_headers(python):
            # Heal older venvs created from a headerless system Python (missing Python.h for Triton).
            print("Rebuilding kaiLLM venv with standalone managed Python (Python.h headers missing)...", flush=True)
            shutil.rmtree(destination / "venv", ignore_errors=True)
            (destination / READY).unlink(missing_ok=True)
            ready = False
        if not ready:
            with tempfile.TemporaryDirectory(prefix=".kaillm-bin-", dir=base) as scratch:
                install_release(archive=archive, prefix=destination, bin_dir=Path(scratch))
        package = installed_package(destination, python)
        if not ready:
            overlay(package, files, revision)
        validate(python, package, revision)
        if not ready:
            atomic_write(destination / READY, (revision + "\n").encode())
        # Hydrate prebuilt kernel bundle (if provided via --kernel-bundle, KAILLM_KERNEL_BUNDLE, or cache)
        # BEFORE running local extension/MMA builds so matching kernels skip nvcc completely!
        hydrate_kernel_bundle(python, destination / "kernel-bundle-hydrate.log", bundle=kernel_bundle)
        # Every run checks all three: a GPU added later, an interrupted build or new sources rebuild/fetch them.
        install_flashinfer_cache(python, destination / "flashinfer-cache-install.log")
        build_gguf_extension(python, destination / "gguf-extension-build.log")
        prebuild_gguf_mma(python, destination / "gguf-mma-prebuild.log")
        publish(python, launcher, destination / "venv/bin/kaillm")
        prune_stale_prefixes(base, revision)
    return launcher, revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use the pinned release from a local archive")
    parser.add_argument("--prefix", type=Path, help="Use a custom base directory for revision-specific installations")
    parser.add_argument("--kernel-bundle", help="Optional prebuilt arch-tagged CUDA kernel + _C_gguf bundle path or URL")
    args = parser.parse_args()
    try:
        launcher, revision = install(archive=args.archive, prefix=args.prefix, kernel_bundle=args.kernel_bundle)
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        parser.exit(1, "kaiLLM checkout installation failed: " + str(error) + "\n")
    print(f"Installed checkout {revision[:12]}: {launcher}")
    print("Run: kaillm doctor")
    if str(launcher.parent) not in os.get_exec_path():
        print(f"Add {launcher.parent} to PATH to use the kaillm command.")


if __name__ == "__main__":
    main()
