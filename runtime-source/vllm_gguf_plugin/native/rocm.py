# SPDX-License-Identifier: Apache-2.0
"""AMD GPUs under ROCm: discovery from the amdgpu driver's KFD topology (no Torch, no context) and the installation
receipt of the assembled runtime (tools/install_rocm.py).

Each GPU node in /sys/class/kfd/kfd/topology/nodes reports its ISA as gfx_target_version (major * 10000 +
minor * 100 + stepping: 110000 is gfx1100), its wavefront size and its VRAM banks.  HIP numbers the GPUs in node
order, so the n-th GPU node is logical device n.
"""

import json
from pathlib import Path
import platform

from .spark import CORE, CORE_COMMIT, digest

TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
RECEIPT = "deployment/rocm-native.json"
TARGETS = ("gfx1100",)
# vLLM's ROCm build: the extensions the runtime imports.
COMPONENTS = ("_C", "_rocm_C", "_moe_C_stable_libtorch", "cumem_allocator")


def target_name(version):
    """gfx_target_version as the gfx name LLVM and HIP use (110000 -> gfx1100, 90010 -> gfx90a)."""
    major, minor, stepping = version // 10000, version // 100 % 100, version % 100
    return f"gfx{major}{minor:x}{stepping:x}"


def _properties(path):
    values = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(" ")
        if value.strip().lstrip("-").isdigit():
            values[key] = int(value)
    return values


def gpus(topology=TOPOLOGY):
    """The GPU nodes in HIP's order: target, wavefront size, VRAM bytes and PCI device id."""
    topology = Path(topology)
    nodes = sorted((p for p in topology.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)) \
        if topology.is_dir() else []
    found = []
    for node in nodes:
        properties = _properties(node / "properties")
        if not properties.get("gfx_target_version") or not properties.get("simd_count"):
            continue  # a CPU node
        banks = sorted(p for p in (node / "mem_banks").glob("*") if (p / "properties").is_file())
        found.append({
            "target": target_name(properties["gfx_target_version"]),
            "wave_size": properties.get("wave_front_size"),
            "vram_bytes": sum(_properties(bank / "properties").get("size_in_bytes", 0) for bank in banks),
            "device_id": properties.get("device_id"),
        })
    return found


def device_target(logical_device=0, topology=TOPOLOGY):
    """The gfx target of a logical GPU, or None without an AMD GPU."""
    found = gpus(topology)
    if not found:
        return None
    if logical_device >= len(found):
        raise ValueError(f"ROCm device {logical_device} does not exist ({len(found)} AMD GPUs)")
    return found[logical_device]["target"]


def x86_elf(path):
    with Path(path).open("rb") as stream:
        header = stream.read(20)
    # ELF64, little endian, EM_X86_64.
    return header.startswith(b"\x7fELF\x02\x01") and header[18:20] == b"\x3e\x00"


def native_files(root):
    """vLLM's ROCm extensions in the assembled runtime (compatible-vllm/core), relative to the runtime root."""
    core = Path(root) / CORE
    files = {str(p.relative_to(root)) for p in core.rglob("*.so*") if p.is_file()}
    for component in COMPONENTS:
        if not any(p.startswith(f"{CORE}/{component}.") for p in files):
            raise ValueError(f"The ROCm vLLM build does not contain {component}")
    shared = core.parent / "vllm.libs"
    files.update(str(p.relative_to(root)) for p in shared.rglob("*.so*") if p.is_file())
    return sorted(files)


def verify_runtime(root, target):
    """Check the ROCm installation receipt (tools/install_rocm.py) against the assembled runtime."""
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise ValueError("The ROCm runtime requires Linux x86-64")
    root = Path(root)
    try:
        record = json.loads((root / RECEIPT).read_text())
    except OSError:
        raise ValueError("The ROCm runtime is not installed: run bash install.sh in a ROCm PyTorch and vLLM "
                         "environment (docs/rocm.md)") from None
    if record.get("vllm_commit") != CORE_COMMIT or record.get("target") != target or not record.get("torch_hip"):
        raise ValueError(f"The installed ROCm build does not match the {target} vLLM ABI")
    expected = record.get("native_sha256", {})
    files = native_files(root)
    if set(files) != set(expected):
        raise ValueError("The installed ROCm vLLM extension inventory changed")
    for name in files:
        path = root / name
        if not x86_elf(path) or digest(path) != expected[name]:
            raise ValueError("Invalid native x86-64 ELF or checksum: " + name)
    return record
