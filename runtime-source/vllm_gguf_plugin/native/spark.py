"""Identify the native Linux/AArch64 Humming and vLLM host components for GB10.

Standalone Inkling / GGUF serving on DGX Spark uses kaiLLM's pinned ARM64 vLLM
(`CORE_COMMIT = "f3871c3cb"`). Mistral 5 Nano serving on DGX Spark (`sm_121`,
aarch64, 128 GB UMA) MUST instead run inside Mistral's `Mistral5-NemoChonk-Preview`
aarch64 fork (`MISTRAL5_FORK_COMMIT = "16916ca8d"`) with `nvcc >= 13.0` and
`_C_gguf` built for `12.1`; `f3871c3cb` does not ship `mistral_large5`.
"""
import hashlib
import json
import platform
import re
from pathlib import Path


HUMMING = tuple("third-party/humming/_native/aarch64/" + name for name in (
    "libhumming_launcher.so", "_device_info.abi3.so", "libcubinpatch.so", "nvrtc_compile"))
CORE = "compatible-vllm/core/vllm"
CORE_COMMIT = "f3871c3cb"
MISTRAL5_FORK_COMMIT = "16916ca8d"
MISTRAL5_MIN_NVCC = (13, 0)
MISTRAL5_ARCH = (12, 1)
RECEIPT = "deployment/spark-native.json"
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+)\.(\d+)")
_NVCC_V_RE = re.compile(r"\bV(\d+)\.(\d+)")


def digest(path):
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def parse_nvcc_version(value):
    """Parse an nvcc `--version` output line or `(major, minor)` tuple into `(major, minor)`."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return (int(value[0]), int(value[1]))
    text = str(value).strip()
    for pat in (_NVCC_RELEASE_RE, _NVCC_V_RE):
        match = pat.search(text)
        if match:
            return (int(match.group(1)), int(match.group(2)))
    simple = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", text)
    if simple:
        return (int(simple.group(1)), int(simple.group(2)))
    return None


def is_standalone_spark_vllm(commit=None, version=None):
    """True when `commit` or `version` identifies kaiLLM's standalone Spark vLLM (`f3871c3cb`)."""
    needle = CORE_COMMIT.lower()
    for raw in (commit, version):
        if raw and needle in str(raw).lower():
            return True
    return False


def verify_mistral5_spark_env(
    *,
    vllm_commit=None,
    vllm_version=None,
    nvcc_version=None,
    has_mistral_large5=None,
    system=None,
    machine=None,
):
    """Validate DGX Spark (`sm_121`, aarch64) prerequisites for Mistral 5 Nano serving.

    Unlike `verify_runtime()`, this does NOT require kaiLLM's standalone Spark
    vLLM (`f3871c3cb`); instead it explicitly rejects `f3871c3cb` because Mistral 5
    requires Mistral's `16916ca8d` (`Mistral5-NemoChonk-Preview`) aarch64 fork.
    """
    sys_name = platform.system() if system is None else system
    arch_name = (platform.machine() if machine is None else machine).lower()
    if sys_name != "Linux" or arch_name not in ("aarch64", "arm64"):
        raise ValueError(
            "Mistral 5 on DGX Spark (sm_121) requires Linux AArch64 "
            f"(got {sys_name} {arch_name})"
        )
    if is_standalone_spark_vllm(vllm_commit, vllm_version):
        raise ValueError(
            f"Mistral 5 on DGX Spark (sm_121) cannot use kaiLLM's standalone Spark vLLM "
            f"({CORE_COMMIT}); install Mistral's aarch64 fork ({MISTRAL5_FORK_COMMIT}, "
            "Mistral5-NemoChonk-Preview) which provides vllm.models.mistral.mistral_large5"
        )
    if has_mistral_large5 is False:
        raise ValueError(
            "vllm.models.mistral.mistral_large5 is missing; Mistral 5 on DGX Spark (sm_121) "
            f"requires Mistral's aarch64 fork ({MISTRAL5_FORK_COMMIT})"
        )
    parsed_nvcc = None
    if nvcc_version is not None:
        parsed_nvcc = parse_nvcc_version(nvcc_version)
        if parsed_nvcc is None:
            raise ValueError(f"Could not parse nvcc version for sm_121 check: {nvcc_version!r}")
        if parsed_nvcc < MISTRAL5_MIN_NVCC:
            raise ValueError(
                f"DGX Spark (sm_121) requires nvcc >= {MISTRAL5_MIN_NVCC[0]}.{MISTRAL5_MIN_NVCC[1]} "
                f"(got {parsed_nvcc[0]}.{parsed_nvcc[1]})"
            )
    return {
        "target": "sm_121",
        "compute_capability": list(MISTRAL5_ARCH),
        "host_arch": "aarch64",
        "vllm_commit": vllm_commit,
        "vllm_version": vllm_version,
        "expected_fork_commit": MISTRAL5_FORK_COMMIT,
        "nvcc_version": list(parsed_nvcc) if parsed_nvcc is not None else None,
        "uma_memory_note": "GB10 uses 128 GB unified memory; nvidia-smi reports [N/A] for VRAM.",
    }


def arm_elf(path):
    with path.open("rb") as stream:
        header = stream.read(20)
    # ELF64, little endian, EM_AARCH64.
    return header.startswith(b"\x7fELF\x02\x01") and header[18:20] == b"\xb7\x00"


def native_files(root):
    core = root / CORE
    files = {str(p.relative_to(root)) for p in core.rglob("*.so*") if p.is_file()}
    if (core / "vllm-rs").is_file():
        files.add(f"{CORE}/vllm-rs")
    for component in ("_C_stable_libtorch", "_moe_C_stable_libtorch", "cumem_allocator"):
        if not any(p.startswith(f"{CORE}/{component}.") for p in files):
            raise ValueError(f"The ARM64 vLLM build does not contain {component}")
    shared = core.parent / "vllm.libs"
    files.update(str(p.relative_to(root)) for p in shared.rglob("*.so*") if p.is_file())
    return sorted(files.union(HUMMING))


def verify_runtime(root):
    if platform.system() != "Linux" or platform.machine().lower() not in ("aarch64", "arm64"):
        raise ValueError("The DGX Spark native runtime requires Linux AArch64")
    root = Path(root)
    record = json.loads((root / RECEIPT).read_text())
    if record.get("vllm_commit") != CORE_COMMIT or record.get("compute_capability") != [12, 1]:
        raise ValueError("The native build does not match the GB10 vLLM ABI")
    expected = record.get("native_sha256", {})
    files = native_files(root)
    if set(files) != set(expected):
        raise ValueError("The installed ARM64 extension inventory changed")
    for name in files:
        path = root / name
        if not arm_elf(path) or digest(path) != expected[name]:
            raise ValueError("Invalid native ARM64 ELF or checksum: " + name)
    manifest = root / "third-party/humming/_native/aarch64/manifest.json"
    if digest(manifest) != record.get("humming_manifest_sha256"):
        raise ValueError("Humming native source/build manifest changed")
    return record
