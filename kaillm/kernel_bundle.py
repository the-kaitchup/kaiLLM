# SPDX-License-Identifier: Apache-2.0
"""Prebuilt arch-tagged CUDA kernel & `_C_gguf` release bundles for kaiLLM.

Eliminates multi-minute cold-boot `nvcc` / `_C_gguf` compilation on fresh installs by
packaging hash-verified native CUDA libraries (`runtime-native-cache/native-assets.json`,
matching `kaillm.native_assets.resolve`) together with `_C_gguf` into a single archive:

    kaillm-kernels-<os>-<machine>-sm<XX>.tar.gz  (Linux)
    kaillm-kernels-<os>-<machine>-sm<XX>.zip     (Windows)

Usage:
    python -m kaillm.kernel_bundle build --output /tmp/kaillm-kernels-sm89.tar.gz
    python -m kaillm.kernel_bundle hydrate /tmp/kaillm-kernels-sm89.tar.gz
    python -m kaillm.kernel_bundle inspect /tmp/kaillm-kernels-sm89.tar.gz
    python -m kaillm.kernel_bundle status
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any
import urllib.request
import zipfile

from ._platform import IS_WINDOWS, cache_root, extension_name, find_nvcc, shared_lib_name
from . import gguf_extension as ge
from .native_assets import catalog as native_assets_catalog, contained, digest as file_sha256

BUNDLE_SCHEMA = "kaillm-kernel-bundle-v1"
NATIVE_ASSETS_SCHEMA = "kaillm-frozen-native-assets-v1"
WARNED = 3


@dataclass(frozen=True)
class KernelSpec:
    stem: str
    source_rel: str         # relative to vllm_gguf_plugin/
    module_rel: str         # Python module declaring the contract, relative to vllm_gguf_plugin/
    contract_var: str       # AST top-level string variable name
    min_cap: tuple[int, int] = (7, 5)
    profile: str = "core"   # "core" | "extra"
    fallback_contract: str | None = None


# Canonical registry of runtime CUDA kernels built via `yaqa_cuda.build_cuda_library`.
# Contracts are extracted dynamically via AST from the live runtime payload so bundles
# stay 100% synced whenever a kernel contract bumps.
_KERNEL_REGISTRY: tuple[KernelSpec, ...] = (
    # Core MoE & GGUF kernels (sm_80+ MMA + universal GGML/IQ/K-quant)
    KernelSpec("gguf_mma_moe", "native/kernels/gguf_mma_moe.cu", "inkling/iq_cuda.py", "BUILD_CONTRACT_MMA", (8, 0), "core"),
    KernelSpec("gguf_iq_core_moe", "native/kernels/gguf_iq_core_moe.cu", "inkling/iq_cuda.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("gguf_new_moe", "native/kernels/gguf_new_moe.cu", "inkling/iq_cuda.py", "BUILD_CONTRACT_NEW", (7, 5), "core"),
    KernelSpec("gguf_iq_ext_moe", "native/kernels/gguf_iq_ext_moe.cu", "inkling/iq_cuda.py", "BUILD_CONTRACT_IQ_EXT", (7, 5), "core"),
    KernelSpec("gguf_kquant_moe", "native/kernels/gguf_kquant_moe.cu", "inkling/iq_cuda.py", "BUILD_CONTRACT_KQUANT", (7, 5), "core"),
    # Native EXL3 / EXL3-KFC trellis kernels
    KernelSpec("kaillm_exl3_cuda", "native/kernels/exl3_cuda.cu", "exl3/cuda_ops.py", "_CONTRACT", (7, 5), "core"),
    # Chimachima / Inkling ITQ & fused decode/attention kernels
    KernelSpec("itq_kernels", "native/kernels/itq_kernels.cu", "quantization/itq.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_itq_moe_fast", "native/kernels/inkling_itq_moe_fast.cu", "inkling/itq_moe_fast.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_attn_cuda", "native/kernels/inkling_attn_cuda.cu", "inkling/attn_cuda.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_glue_cuda", "native/kernels/inkling_glue_cuda.cu", "inkling/glue_cuda.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_decode_fused", "native/kernels/inkling_decode_fused.cu", "inkling/decode_fused.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_comp", "native/kernels/inkling_comp.cu", "inkling/comp.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_conv_prefill", "native/kernels/inkling_conv_prefill.cu", "inkling/conv_prefill_cuda.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("inkling_iq_moe", "native/kernels/inkling_iq_moe.cu", "inkling/iq_moe_cuda.py", "BUILD_CONTRACT", (7, 5), "core"),
    KernelSpec("kai_moe_i4", "native/kernels/kai_moe_i4.cu", "inkling/moe_i4_cuda.py", "BUILD_CONTRACT", (7, 5), "core"),
    # Qwen4 / Hybrid GDN / Speculative verification kernels
    KernelSpec("kai_gdn_deferred", "native/kernels/kai_gdn_deferred.cu", "gdn_deferred.py", "CUDA_CONTRACT", (7, 5), "core"),
    KernelSpec("kai_verify_attn", "native/kernels/kai_verify_attn.cu", "verify_attn.py", "CONTRACT", (7, 5), "core"),
    KernelSpec("mtp_q4_0_moe", "native/kernels/mtp_q4_0_moe.cu", "qwen4/mtp_quant.py", "_MTP_Q4_MOE_BUILD_CONTRACT", (8, 0), "core"),
    # YAQA boot-path kernels (loaded eagerly on Chimachima/Inkling boot)
    KernelSpec("yaqa_k1_gemv", "native/kernels/yaqa_k1_gemv.cu", "quantization/yaqa_cuda_k1.py", "CONTRACT", (7, 5), "core"),
    KernelSpec("yaqa_latent_decode", "native/kernels/yaqa_latent_decode.cu", "quantization/yaqa_latent_cuda.py", "CONTRACT", (7, 5), "core"),
    KernelSpec("yaqa_ternary_gemv", "native/kernels/yaqa_ternary_gemv.cu", "quantization/yaqa_scalar.py", "CONTRACT", (7, 5), "core"),
    # Optional YAQA kernels (included in --profile all)
    KernelSpec("yaqa_k2_gemv", "native/kernels/yaqa_k2_gemv.cu", "quantization/yaqa_cuda.py", "BUILD_CONTRACT", (7, 5), "extra"),
    KernelSpec("yaqa_power_hadamard", "native/kernels/yaqa_power_hadamard.cu", "quantization/yaqa_power.py", "CONTRACT", (7, 5), "extra"),
)


_BUILD_KERNEL_WORKER = """\
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from vllm_gguf_plugin.quantization.yaqa_cuda import build_cuda_library

source = Path(sys.argv[2])
contract = sys.argv[3]
stem = sys.argv[4]
arch = sys.argv[5]
t0 = time.monotonic()
ident = build_cuda_library(source, contract, stem, architecture=arch)
elapsed = round(time.monotonic() - t0, 2)
lib_path = Path(ident["library"])
ident_path = lib_path.parent / "identity.json"
print(json.dumps({
    "library": str(lib_path),
    "identity_path": str(ident_path) if ident_path.is_file() else "",
    "identity": ident,
    "seconds": elapsed,
}))
"""


def _parse_cap(capability: str) -> tuple[int, int]:
    cleaned = str(capability).strip().lower().removeprefix("sm_").removeprefix("sm")
    if "." in cleaned:
        major_s, minor_s = cleaned.split(".", 1)
        return (int(major_s), int(minor_s))
    if len(cleaned) >= 2 and cleaned.isdigit():
        return (int(cleaned[:-1]), int(cleaned[-1]))
    raise ValueError(f"Unsupported CUDA compute capability: {capability!r}")


def cap_dot(capability: str | tuple[int, int]) -> str:
    major, minor = _parse_cap(capability) if isinstance(capability, str) else capability
    return f"{major}.{minor}"


def cap_slug(capability: str | tuple[int, int]) -> str:
    major, minor = _parse_cap(capability) if isinstance(capability, str) else capability
    return f"sm_{major}{minor}"


def architecture_identity_for_cap(capability: str | tuple[int, int]) -> dict[str, Any]:
    """Mirror `vllm_gguf_plugin.native.cuda_architecture.architecture_identity` with stdlib only."""
    major, minor = _parse_cap(capability) if isinstance(capability, str) else capability
    num = f"{major}{minor}"
    if (major, minor) == (7, 5):
        arch_contract = "sm75-native-YAQA-v1"
    elif (major, minor) == (12, 1):
        arch_contract = "sm121-native-YAQA-v1"
    else:
        arch_contract = "explicit-sm86-sm120-native-YAQA-v1"
    return {
        "compute_capability": [major, minor],
        "target": f"sm_{num}",
        "gencode": f"-gencode=arch=compute_{num},code=sm_{num}",
        "architecture_contract": arch_contract,
    }


def effective_contract_for_cap(contract: str, capability: str | tuple[int, int]) -> str:
    target = architecture_identity_for_cap(capability)
    return contract.replace("sm86-", target["target"].replace("_", "") + "-", 1)


def default_payload_root() -> Path:
    """Resolve active runtime payload (`kaillm/_runtime` when installed, or repo `runtime-source`)."""
    installed = ge.payload_root()
    if (installed / "vllm_gguf_plugin").is_dir():
        return installed
    repo_src = Path(__file__).resolve().parents[1] / "runtime-source"
    if (repo_src / "vllm_gguf_plugin").is_dir():
        return repo_src
    return installed


def _extract_contract_from_ast(module_path: Path, var_name: str) -> str | None:
    if not module_path.is_file():
        return None
    try:
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    return None


def discover_kernel_specs(
    payload: Path | None = None,
    *,
    profile: str = "core",
    capability: str | tuple[int, int] | None = None,
    stems: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover compilable CUDA kernel specs directly from the runtime payload."""
    root = Path(payload or default_payload_root())
    plugin = root / "vllm_gguf_plugin"
    cap_t = _parse_cap(capability) if isinstance(capability, str) else capability
    allowed_profiles = {"core"} if profile == "core" else {"core", "extra"}

    discovered: list[dict[str, Any]] = []
    for spec in _KERNEL_REGISTRY:
        if spec.profile not in allowed_profiles:
            continue
        if stems is not None and spec.stem not in stems:
            continue
        if cap_t is not None and cap_t < spec.min_cap:
            continue
        source = plugin / spec.source_rel
        if not source.is_file():
            continue
        contract = _extract_contract_from_ast(plugin / spec.module_rel, spec.contract_var) or spec.fallback_contract
        if not contract:
            continue
        discovered.append({
            "stem": spec.stem,
            "source": str(source),
            "source_rel": spec.source_rel,
            "source_sha256": file_sha256(source),
            "contract": contract,
            "min_cap": list(spec.min_cap),
            "profile": spec.profile,
        })
    return discovered


def default_bundle_filename(capabilities: list[str], *, system_name: str | None = None, machine: str | None = None) -> str:
    sys_tag = (system_name or platform.system()).lower()
    arch_tag = (machine or platform.machine()).lower()
    cap_tag = "-".join(cap_slug(c) for c in capabilities) if capabilities else "generic"
    ext = ".zip" if sys_tag == "windows" else ".tar.gz"
    return f"kaillm-kernels-{sys_tag}-{arch_tag}-{cap_tag}{ext}"


def _prepare_nvcc_env(payload: Path) -> tuple[dict[str, str], Path]:
    configured = os.environ.get("CUDA_HOME") or (os.environ.get("CUDA_PATH") if IS_WINDOWS else None)
    nvcc_exe = "nvcc.exe" if IS_WINDOWS else "nvcc"
    cuda_home: Path | None = None
    if configured and (Path(configured) / "bin" / nvcc_exe).is_file():
        cuda_home = Path(configured).absolute()
    if cuda_home is None:
        cuda_home = ge.venv_cuda_home()
    if cuda_home is None:
        found = find_nvcc()
        if found:
            cuda_home = Path(found).resolve().parents[1]
    if cuda_home is None:
        raise RuntimeError("nvcc not found; cannot compile CUDA kernels for bundle")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    # Never resolve back into an existing frozen bundle while building a fresh one
    env.pop("KAILLM_NATIVE_ASSETS", None)
    from .cuda_host_compiler import check_host_compiler

    compiler = check_host_compiler(env, cuda_home=str(cuda_home))
    if compiler is not None:
        if compiler["status"] in ("needs_compatible_gcc", "needs_msvc"):
            raise RuntimeError(compiler["message"])
        env.update(compiler["environment"])

    cuda_str = str(cuda_home.absolute())
    env["CUDA_HOME"] = cuda_str
    env["PATH"] = os.pathsep.join((
        str(cuda_home / "bin"),
        str(Path(sys.executable).parent),
        env.get("PATH", os.defpath),
    ))
    if IS_WINDOWS:
        env.setdefault("CUDA_PATH", cuda_str)
    else:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (env.get("LD_LIBRARY_PATH"), str(cuda_home / "lib")))
        )
    return env, cuda_home


def pack_bundle_from_entries(
    output_path: Path,
    *,
    capabilities: list[str],
    asset_files: list[dict[str, Any]],
    c_gguf_entries: list[dict[str, Any]] | None = None,
    system_name: str | None = None,
    machine: str | None = None,
) -> dict[str, Any]:
    """Assemble a verified `.tar.gz` or `.zip` kernel bundle from staged native library entries.

    Each item in `asset_files` must contain:
      - `stem`, `source_rel`, `source_sha256`, `contract` (effective), `architecture` (dict)
      - `library_path` (Path on disk), `identity` (dict matching `kaillm.native_assets.resolve`)
    Each item in `c_gguf_entries` (optional) must contain:
      - `capability` (e.g. `"8.6"`), `extension_path` (Path), `stamp` (dict)
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sys_name = system_name or platform.system()
    mach_name = machine or platform.machine()

    with tempfile.TemporaryDirectory(prefix="kaillm-bundle-pack-") as tmp:
        stage = Path(tmp)
        native_root = stage / "runtime-native-cache"
        native_root.mkdir(parents=True, exist_ok=True)

        manifest_assets: list[dict[str, Any]] = []
        for item in asset_files:
            stem = str(item["stem"])
            arch = dict(item["architecture"])
            arch_slug = str(arch["target"])
            lib_src = Path(item["library_path"])
            if not lib_src.is_file():
                raise FileNotFoundError(f"Missing built kernel library: {lib_src}")

            rel_dir = PurePosixPath("assets") / f"{stem}-{arch_slug}"
            abs_dir = native_root / rel_dir
            abs_dir.mkdir(parents=True, exist_ok=True)

            lib_name = lib_src.name
            dst_lib = abs_dir / lib_name
            shutil.copy2(lib_src, dst_lib)
            lib_sha = file_sha256(dst_lib)

            identity = dict(item["identity"])
            identity["source_sha256"] = str(item["source_sha256"])
            identity["contract"] = str(item["contract"])
            identity["architecture"] = arch
            identity["library_sha256"] = lib_sha
            identity.pop("library", None)

            dst_meta = abs_dir / "identity.json"
            dst_meta.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            meta_sha = file_sha256(dst_meta)

            manifest_assets.append({
                "stem": stem,
                "source_rel": str(item.get("source_rel", "")),
                "source_sha256": identity["source_sha256"],
                "contract": identity["contract"],
                "architecture": arch,
                "library": (rel_dir / lib_name).as_posix(),
                "library_sha256": lib_sha,
                "metadata": (rel_dir / "identity.json").as_posix(),
                "metadata_sha256": meta_sha,
            })

        native_manifest = {
            "schema": NATIVE_ASSETS_SCHEMA,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "assets": manifest_assets,
        }
        native_manifest_path = native_root / "native-assets.json"
        native_manifest_path.write_text(json.dumps(native_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        c_gguf_manifest: list[dict[str, Any]] = []
        for entry in (c_gguf_entries or []):
            cap = cap_dot(entry["capability"])
            slug = cap_slug(cap)
            ext_src = Path(entry["extension_path"])
            if not ext_src.is_file():
                raise FileNotFoundError(f"Missing _C_gguf extension: {ext_src}")
            dst_dir = stage / "c_gguf" / slug
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_ext = dst_dir / ext_src.name
            shutil.copy2(ext_src, dst_ext)
            ext_sha = file_sha256(dst_ext)

            stamp = dict(entry["stamp"])
            stamp["capability"] = cap
            stamp["extension_sha256"] = ext_sha
            dst_stamp = dst_dir / ge.STAMP
            dst_stamp.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            stamp_sha = file_sha256(dst_stamp)

            c_gguf_manifest.append({
                "capability": cap,
                "target": slug,
                "filename": ext_src.name,
                "extension": f"c_gguf/{slug}/{ext_src.name}",
                "extension_sha256": ext_sha,
                "stamp": f"c_gguf/{slug}/{ge.STAMP}",
                "stamp_sha256": stamp_sha,
                "csrc_sha256": stamp.get("csrc_sha256", ""),
                "torch": stamp.get("torch", ""),
            })

        bundle_manifest = {
            "schema": BUNDLE_SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": sys_name,
            "machine": mach_name,
            "capabilities": [cap_dot(c) for c in capabilities],
            "native_assets": "runtime-native-cache/native-assets.json",
            "native_assets_sha256": file_sha256(native_manifest_path),
            "asset_count": len(manifest_assets),
            "c_gguf": c_gguf_manifest,
        }
        (stage / "bundle-manifest.json").write_text(
            json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # Write archive atomically
        tmp_out = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        try:
            if out.suffix.lower() == ".zip":
                with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                    for file_path in sorted(p for p in stage.rglob("*") if p.is_file()):
                        zf.write(file_path, arcname=file_path.relative_to(stage).as_posix())
            else:
                with tarfile.open(tmp_out, "w:gz") as tf:
                    for file_path in sorted(p for p in stage.rglob("*") if p.is_file()):
                        tf.add(file_path, arcname=file_path.relative_to(stage).as_posix())
            tmp_out.replace(out)
        finally:
            tmp_out.unlink(missing_ok=True)

    bundle_manifest["archive_path"] = str(out.resolve())
    bundle_manifest["archive_bytes"] = out.stat().st_size
    bundle_manifest["archive_sha256"] = file_sha256(out)
    return bundle_manifest


def build_bundle(
    output_path: Path | None = None,
    *,
    capabilities: list[str] | None = None,
    payload: Path | None = None,
    profile: str = "core",
    stems: set[str] | None = None,
    include_c_gguf: bool = True,
    out=print,
) -> dict[str, Any]:
    """Compile all selected kernels + `_C_gguf` for `capabilities` and pack a release bundle."""
    t0 = time.monotonic()
    root = Path(payload or default_payload_root()).resolve()
    raw_caps = list(capabilities) if capabilities else ge.gpu_capabilities()
    if not raw_caps:
        raise RuntimeError("No NVIDIA GPU detected and no --compute-capability provided.")
    caps = sorted({cap_dot(c) for c in raw_caps})

    env, _cuda_home = _prepare_nvcc_env(root)
    asset_files: list[dict[str, Any]] = []
    c_gguf_entries: list[dict[str, Any]] = []

    for cap in caps:
        arch_label = cap_slug(cap)
        specs = discover_kernel_specs(root, profile=profile, capability=cap, stems=stems)
        out(f"kernel_bundle: building {len(specs)} CUDA kernels for {arch_label} (profile={profile})...")
        for idx, spec in enumerate(specs, 1):
            stem = spec["stem"]
            source = Path(spec["source"])
            contract = spec["contract"]
            completed = subprocess.run(
                [sys.executable, "-I", "-c", _BUILD_KERNEL_WORKER, str(root), str(source), contract, stem, cap],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=1800,
            )
            if completed.returncode != 0:
                tail = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-25:])
                raise RuntimeError(f"Failed compiling {stem} for {arch_label}:\n{tail}")
            lines = [ln.strip() for ln in completed.stdout.splitlines() if ln.strip()]
            rep = json.loads(lines[-1])
            ident = rep["identity"]
            out(f"  [{idx:02d}/{len(specs):02d}] {stem} ({arch_label}) -> {rep['seconds']:.1f}s")
            asset_files.append({
                "stem": stem,
                "source_rel": spec["source_rel"],
                "source_sha256": spec["source_sha256"],
                "contract": ident["contract"],
                "architecture": ident["architecture"],
                "library_path": Path(rep["library"]),
                "identity": ident,
            })

        if include_c_gguf and ge.wanted(cap, root):
            out(f"kernel_bundle: building/verifying _C_gguf for {arch_label}...")
            rc = ge.build(payload=root, capability=cap, out=out)
            ext_path = ge.plugin_directory(root) / ge.EXTENSION
            stamp = ge.read_stamp(root)
            if rc == 0 and ext_path.is_file() and stamp and stamp.get("capability") == cap:
                c_gguf_entries.append({
                    "capability": cap,
                    "extension_path": ext_path,
                    "stamp": stamp,
                })
            else:
                out(f"Warning: _C_gguf was not bundled for {arch_label} (rc={rc}).")

    final_out = Path(output_path) if output_path else (cache_root() / "kaillm/bundles" / default_bundle_filename(caps))
    manifest = pack_bundle_from_entries(
        final_out,
        capabilities=caps,
        asset_files=asset_files,
        c_gguf_entries=c_gguf_entries,
    )
    manifest["build_seconds"] = round(time.monotonic() - t0, 1)
    out(
        f"kernel_bundle: packed {manifest['asset_count']} CUDA kernels + {len(c_gguf_entries)} _C_gguf "
        f"into {final_out} ({manifest['archive_bytes'] / (1024 * 1024):.1f} MiB, sha256 {manifest['archive_sha256'][:12]}) "
        f"in {manifest['build_seconds']:.1f}s"
    )
    return manifest


def _safe_extract_archive(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = contained(dest_resolved, member.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        return
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                if member.isdir():
                    continue
                if member.issym() or member.islnk():
                    raise ValueError(f"Refusing symlink/hardlink in kernel bundle: {member.name}")
                continue
            target = contained(dest_resolved, member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _download_bundle_if_url(bundle_source: str, *, out=print) -> Path:
    if not bundle_source.startswith(("http://", "https://")):
        path = Path(bundle_source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Kernel bundle not found: {path}")
        return path
    dest_dir = cache_root() / "kaillm/bundles"
    dest_dir.mkdir(parents=True, exist_ok=True)
    url_hash = hashlib.sha256(bundle_source.encode()).hexdigest()[:16]
    suffix = ".zip" if bundle_source.lower().split("?", 1)[0].endswith(".zip") else ".tar.gz"
    cached = dest_dir / f"download-{url_hash}{suffix}"
    if cached.is_file() and cached.stat().st_size > 0:
        return cached
    out(f"kernel_bundle: downloading {bundle_source}...")
    tmp = cached.with_suffix(".part")
    try:
        req = urllib.request.Request(bundle_source, headers={"User-Agent": "kaillm-kernel-bundle/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(cached)
    finally:
        tmp.unlink(missing_ok=True)
    return cached


def inspect_bundle(bundle_source: str | Path) -> dict[str, Any]:
    """Read and validate `bundle-manifest.json` inside a kernel bundle without installing it."""
    archive = _download_bundle_if_url(str(bundle_source))
    with tempfile.TemporaryDirectory(prefix="kaillm-bundle-inspect-") as tmp:
        stage = Path(tmp)
        _safe_extract_archive(archive, stage)
        manifest_path = contained(stage.resolve(), "bundle-manifest.json")
        if not manifest_path.is_file():
            raise ValueError("Archive is missing bundle-manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported kernel bundle schema: {manifest.get('schema')!r}")
        native_path = contained(stage.resolve(), manifest["native_assets"])
        if file_sha256(native_path) != manifest["native_assets_sha256"]:
            raise ValueError("native-assets.json checksum mismatch inside kernel bundle")
        native_doc = json.loads(native_path.read_text(encoding="utf-8"))
        manifest["stems"] = sorted({a["stem"] for a in native_doc.get("assets", [])})
        manifest["archive_bytes"] = archive.stat().st_size
        return manifest


def hydrate_bundle(
    bundle_source: str | Path,
    *,
    payload: Path | None = None,
    capability: str | None = None,
    verify_torch: bool = True,
    out=print,
) -> dict[str, Any]:
    """Verify and install prebuilt CUDA kernels + `_C_gguf` from a bundle into `payload`.

    Only entries whose `source_sha256` matches the currently installed runtime source are
    admitted into `runtime-native-cache/native-assets.json`, so partial/older bundles never
    mask modified kernels and remain 100% hash-verified by `kaillm.native_assets.resolve`.
    """
    t0 = time.monotonic()
    root = Path(payload or default_payload_root()).resolve()
    plugin = root / "vllm_gguf_plugin"
    archive = _download_bundle_if_url(str(bundle_source), out=out)

    raw_caps = [capability] if capability else ge.gpu_capabilities()
    target_caps = {cap_dot(c) for c in raw_caps} if raw_caps else set()

    with tempfile.TemporaryDirectory(prefix="kaillm-bundle-hydrate-") as tmp:
        stage = Path(tmp).resolve()
        _safe_extract_archive(archive, stage)
        manifest_path = contained(stage, "bundle-manifest.json")
        if not manifest_path.is_file():
            raise ValueError("Kernel bundle missing bundle-manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported kernel bundle schema: {manifest.get('schema')!r}")

        bundle_os = str(manifest.get("platform", ""))
        bundle_mach = str(manifest.get("machine", ""))
        if bundle_os and bundle_os.lower() != platform.system().lower():
            raise ValueError(f"Kernel bundle platform mismatch: bundle={bundle_os}, host={platform.system()}")
        if bundle_mach and bundle_mach.lower() != platform.machine().lower():
            raise ValueError(f"Kernel bundle machine mismatch: bundle={bundle_mach}, host={platform.machine()}")

        native_src = contained(stage, manifest["native_assets"])
        if file_sha256(native_src) != manifest["native_assets_sha256"]:
            raise ValueError("Kernel bundle native-assets.json digest mismatch")
        native_doc = json.loads(native_src.read_text(encoding="utf-8"))
        if native_doc.get("schema") != NATIVE_ASSETS_SCHEMA:
            raise ValueError("Kernel bundle native-assets.json schema mismatch")

        # Index live source SHA-256 hashes under vllm_gguf_plugin/native/kernels + any source_rel
        live_source_hashes: set[str] = set()
        if plugin.is_dir():
            for cu in plugin.rglob("*.cu"):
                if cu.is_file():
                    live_source_hashes.add(file_sha256(cu))

        dst_cache = root / "runtime-native-cache"
        dst_cache.mkdir(parents=True, exist_ok=True)
        dst_manifest_path = dst_cache / "native-assets.json"
        existing_entries: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        if dst_manifest_path.is_file():
            try:
                old = json.loads(dst_manifest_path.read_text(encoding="utf-8"))
                if old.get("schema") == NATIVE_ASSETS_SCHEMA:
                    for e in old.get("assets", []):
                        k = (e["source_sha256"], e["contract"], e["stem"], e["architecture"]["target"])
                        existing_entries[k] = e
            except (OSError, ValueError, KeyError, TypeError):
                pass

        hydrated_assets = 0
        skipped_source_mismatch = 0
        skipped_arch = 0
        for entry in native_doc.get("assets", []):
            entry_cap = ".".join(str(x) for x in entry["architecture"]["compute_capability"])
            if target_caps and entry_cap not in target_caps:
                skipped_arch += 1
                continue
            if live_source_hashes and entry["source_sha256"] not in live_source_hashes:
                skipped_source_mismatch += 1
                continue

            src_lib = contained(native_src.parent, entry["library"])
            src_meta = contained(native_src.parent, entry["metadata"])
            if file_sha256(src_lib) != entry["library_sha256"]:
                raise ValueError(f"Corrupt kernel binary in bundle: {entry['library']}")
            if file_sha256(src_meta) != entry["metadata_sha256"]:
                raise ValueError(f"Corrupt kernel metadata in bundle: {entry['metadata']}")

            dst_lib = contained(dst_cache, entry["library"])
            dst_meta = contained(dst_cache, entry["metadata"])
            dst_lib.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_lib, dst_lib)
            if not IS_WINDOWS:
                dst_lib.chmod(0o755)
            shutil.copy2(src_meta, dst_meta)

            key = (entry["source_sha256"], entry["contract"], entry["stem"], entry["architecture"]["target"])
            existing_entries[key] = {
                "stem": entry["stem"],
                "source_sha256": entry["source_sha256"],
                "contract": entry["contract"],
                "architecture": entry["architecture"],
                "library": entry["library"],
                "library_sha256": entry["library_sha256"],
                "metadata": entry["metadata"],
                "metadata_sha256": entry["metadata_sha256"],
            }
            hydrated_assets += 1

        merged_doc = {
            "schema": NATIVE_ASSETS_SCHEMA,
            "hydrated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "assets": sorted(
                existing_entries.values(),
                key=lambda e: (e["architecture"]["target"], e["stem"], e["contract"]),
            ),
        }
        tmp_manifest = dst_manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(merged_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_manifest.replace(dst_manifest_path)
        native_assets_catalog.cache_clear()

        # Hydrate matching _C_gguf extension when capability, csrc_sha256, and torch match
        hydrated_c_gguf = False
        live_csrc = ge.csrc_sha256(root)
        live_torch: str | None = None
        if verify_torch:
            try:
                from importlib.metadata import version as pkg_version

                live_torch = pkg_version("torch")
            except Exception:
                live_torch = None

        for cg in manifest.get("c_gguf", []):
            cg_cap = cap_dot(cg["capability"])
            if target_caps and cg_cap not in target_caps:
                continue
            if live_csrc and cg.get("csrc_sha256") and cg["csrc_sha256"] != live_csrc:
                continue
            if verify_torch and live_torch and cg.get("torch") and cg["torch"] != live_torch:
                continue
            src_ext = contained(stage, cg["extension"])
            src_stamp = contained(stage, cg["stamp"])
            if file_sha256(src_ext) != cg["extension_sha256"]:
                raise ValueError(f"Corrupt _C_gguf binary in bundle: {cg['extension']}")
            if file_sha256(src_stamp) != cg["stamp_sha256"]:
                raise ValueError(f"Corrupt _C_gguf stamp in bundle: {cg['stamp']}")

            plugin.mkdir(parents=True, exist_ok=True)
            dst_ext = plugin / ge.EXTENSION
            tmp_ext = plugin / (ge.EXTENSION + ".tmp")
            shutil.copy2(src_ext, tmp_ext)
            if not IS_WINDOWS:
                tmp_ext.chmod(0o755)
            tmp_ext.replace(dst_ext)

            tmp_stamp = plugin / (ge.STAMP + ".tmp")
            shutil.copy2(src_stamp, tmp_stamp)
            tmp_stamp.replace(plugin / ge.STAMP)
            hydrated_c_gguf = True
            break

    elapsed = round(time.monotonic() - t0, 2)
    report = {
        "bundle": str(archive),
        "payload": str(root),
        "hydrated_assets": hydrated_assets,
        "skipped_source_mismatch": skipped_source_mismatch,
        "skipped_arch": skipped_arch,
        "hydrated_c_gguf": hydrated_c_gguf,
        "native_assets_manifest": str(dst_manifest_path),
        "seconds": elapsed,
    }
    out(
        f"kernel_bundle: hydrated {hydrated_assets} CUDA kernels"
        + (" + _C_gguf" if hydrated_c_gguf else "")
        + f" into {dst_cache} in {elapsed:.2f}s"
        + (f" (skipped {skipped_source_mismatch} source-changed)" if skipped_source_mismatch else "")
    )
    return report


def resolve_default_bundle(capability: str | None = None) -> Path | str | None:
    """Find an explicit or locally cached kernel bundle matching this host & GPU."""
    env_bundle = os.environ.get("KAILLM_KERNEL_BUNDLE", "").strip()
    if env_bundle:
        return env_bundle
    cap = capability or ge.gpu_capability()
    if not cap:
        return None
    bundle_dir = cache_root() / "kaillm/bundles"
    if not bundle_dir.is_dir():
        return None
    cand = bundle_dir / default_bundle_filename([cap])
    if cand.is_file():
        return cand
    return None


def auto_hydrate(*, payload: Path | None = None, capability: str | None = None, bundle: str | Path | None = None, out=print) -> int:
    """Best-effort bundle hydration for installers: returns 0 on hydrated/skip, WARNED on error."""
    source = bundle or resolve_default_bundle(capability)
    if not source:
        return 0
    try:
        hydrate_bundle(source, payload=payload, capability=capability, out=out)
        return 0
    except Exception as exc:  # noqa: BLE001
        out(f"Warning: kernel bundle hydration skipped ({exc}); falling back to local compilation.")
        return WARNED


def bundle_status(capability: str | None, payload: Path | None = None) -> dict[str, Any]:
    """Return kernel bundle hydration status for `kaillm doctor`."""
    root = Path(payload or default_payload_root())
    manifest_path = root / "runtime-native-cache/native-assets.json"
    if not manifest_path.is_file():
        return {
            "status": "none",
            "manifest": str(manifest_path),
            "hydrated_for_gpu": 0,
            "core_expected": len(discover_kernel_specs(root, profile="core", capability=capability)) if capability else 0,
        }
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        assets = doc.get("assets", []) if doc.get("schema") == NATIVE_ASSETS_SCHEMA else []
    except (OSError, ValueError):
        return {"status": "corrupt", "manifest": str(manifest_path), "hydrated_for_gpu": 0}

    cap_t = _parse_cap(capability) if capability else None
    target_slug = cap_slug(cap_t) if cap_t else None
    matched = [a for a in assets if target_slug is None or a.get("architecture", {}).get("target") == target_slug]
    expected = discover_kernel_specs(root, profile="core", capability=cap_t) if cap_t else []
    if not matched:
        st = "none"
    elif expected and len(matched) >= len(expected):
        st = "active"
    else:
        st = "partial"
    return {
        "status": st,
        "manifest": str(manifest_path),
        "hydrated_for_gpu": len(matched),
        "total_assets": len(assets),
        "core_expected": len(expected),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kaillm.kernel_bundle", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Compile kernels and pack an arch-tagged release bundle")
    p_build.add_argument("--output", "-o", type=Path, help="Output .tar.gz or .zip bundle path")
    p_build.add_argument("--compute-capability", help="Comma-separated capabilities (e.g. 8.9 or 8.6,8.9,12.0)")
    p_build.add_argument("--payload", type=Path, help="Runtime payload root (default: installed _runtime or runtime-source)")
    p_build.add_argument("--profile", choices=("core", "all"), default="core")
    p_build.add_argument("--stems", help="Optional comma-separated subset of kernel stems to compile")
    p_build.add_argument("--no-c-gguf", action="store_true", help="Skip bundling _C_gguf")

    p_hyd = sub.add_parser("hydrate", help="Verify and install a kernel bundle into the kaiLLM runtime")
    p_hyd.add_argument("bundle", nargs="?", help="Local archive path or URL (defaults to KAILLM_KERNEL_BUNDLE / local cache)")
    p_hyd.add_argument("--payload", type=Path, help="Runtime payload root")
    p_hyd.add_argument("--compute-capability", help="Target GPU compute capability override")
    p_hyd.add_argument("--no-verify-torch", action="store_true", help="Skip torch version match check for _C_gguf")

    p_ins = sub.add_parser("inspect", help="Inspect and verify a kernel bundle manifest")
    p_ins.add_argument("bundle", help="Local archive path or URL")

    p_list = sub.add_parser("list", help="List discoverable CUDA kernels for this payload")
    p_list.add_argument("--payload", type=Path)
    p_list.add_argument("--profile", choices=("core", "all"), default="core")
    p_list.add_argument("--compute-capability")

    p_st = sub.add_parser("status", help="Show hydrated kernel bundle status for this GPU")
    p_st.add_argument("--payload", type=Path)
    p_st.add_argument("--compute-capability")

    args = parser.parse_args(argv)
    if args.command == "build":
        caps = [c.strip() for c in args.compute_capability.split(",") if c.strip()] if args.compute_capability else None
        stems = {s.strip() for s in args.stems.split(",") if s.strip()} if args.stems else None
        rep = build_bundle(
            args.output,
            capabilities=caps,
            payload=args.payload,
            profile=args.profile,
            stems=stems,
            include_c_gguf=not args.no_c_gguf,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.command == "hydrate":
        if args.bundle:
            rep = hydrate_bundle(
                args.bundle,
                payload=args.payload,
                capability=args.compute_capability,
                verify_torch=not args.no_verify_torch,
            )
            print(json.dumps(rep, indent=2))
            return 0
        return auto_hydrate(payload=args.payload, capability=args.compute_capability)
    if args.command == "inspect":
        print(json.dumps(inspect_bundle(args.bundle), indent=2))
        return 0
    if args.command == "list":
        specs = discover_kernel_specs(args.payload, profile=args.profile, capability=args.compute_capability)
        print(json.dumps(specs, indent=2))
        return 0
    cap = args.compute_capability or ge.gpu_capability()
    print(json.dumps(bundle_status(cap, payload=args.payload), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
