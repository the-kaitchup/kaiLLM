# SPDX-License-Identifier: Apache-2.0
"""GPU-aware model catalog, promotion ranking, 262k VRAM sizing, and auto-consensus N.

Pure standard library (no torch/vllm dependency) so it runs before runtime installation
during one-click Windows (`START-HERE.bat`) and Linux (`setup.sh`) deployment.

Selection rules:
  1. Match the user's detected GPU against kaiLLM-optimized GPUs (exact match or nearest).
  2. Promote checkpoints strictly in order:
       chimachima (kaiPTQ) -> dondon (GGUF) -> public checkpoints
     falling back to the next tier only when no suitable checkpoint in a higher tier fits.
  3. Within the promoted tier, choose the checkpoint version that maximizes GPU memory
     consumption at 262,144 tokens (or the maximum achievable context below 262k).
  4. Automatically compute memory-aware Consensus stream count N (1..5) for the remaining
     KV cache headroom.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

from ._platform import IS_WINDOWS, available_host_ram_gib, models_root

_MIB = 2**20
_GIB = 2**30
_GB = 10**9

TARGET_CONTEXT_TOKENS = 262_144

# Promotion priority order (lower number = promoted first)
TIER_PRIORITY: dict[str, int] = {
    "chimachima": 0,
    "dondon": 1,
    "public": 2,
}

TIER_LABELS: dict[str, str] = {
    "chimachima": "Chimachima (kaiPTQ)",
    "dondon": "Dondon (GGUF)",
    "public": "Public",
}

# Known kaiLLM-benchmarked GPU reference profiles for exact / nearest matching.
OPTIMIZED_GPU_PROFILES: tuple[dict[str, Any], ...] = (
    {"name": "GTX 1660 SUPER", "capability": "7.5", "vram_gib": 6.0},
    {"name": "RTX 2060", "capability": "7.5", "vram_gib": 6.0},
    {"name": "RTX 3050", "capability": "8.6", "vram_gib": 6.0},
    {"name": "RTX 3060", "capability": "8.6", "vram_gib": 12.0},
    {"name": "RTX 3080", "capability": "8.6", "vram_gib": 10.0},
    {"name": "RTX 5070 Ti", "capability": "12.0", "vram_gib": 16.0},
    {"name": "RTX 5080", "capability": "12.0", "vram_gib": 16.0},
    {"name": "RTX 3090", "capability": "8.6", "vram_gib": 24.0},
    {"name": "RTX 4090", "capability": "8.9", "vram_gib": 24.0},
    {"name": "RTX 5090", "capability": "12.0", "vram_gib": 32.0},
    {"name": "RTX PRO 6000", "capability": "12.0", "vram_gib": 96.0},
    {"name": "DGX Spark GB10", "capability": "12.1", "vram_gib": 128.0},
)

SUPPORTED_CAPABILITIES = ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0", "12.1")

_QWEN4_CAPS = ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
_INKLING_CAPS = ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0", "12.1")
_QWEN35_ITQ_CAPS = ("8.6", "12.0")
_QWEN35_GGUF_CAPS = ("12.0",)
_NANBEIGE_CAPS = ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
_LFM3_CAPS = ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
_HY4_CAPS = ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
_MUSE_GLIMMER_CAPS = ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")
_MISTRAL5_CAPS = ("8.0", "8.6", "8.9", "9.0", "10.0", "12.0")

# Exact BF16 KV bytes/token (matching kaillm/cli.py:_estimate_kv_bytes)
# Qwen4 (10 QSA layers w/ DFlash2 or no-MTP): 10 * (2*2*256*2 + 1*128*2*1.25) * 1.35 = 31,968 B/tok
# Inkling 2 Mini (12 full layers, hkv=4, hd=128): 12 * 2*4*128*2 * 1.35 = 33,178 B/tok
# Qwen3.8 27B / DaisyRose 27B (16 full layers, hkv=4, hd=256): 16 * 2*4*256*2 * 1.35 = 88,474 B/tok
# Nanbeige4.3-3B (44 logical layers, hkv=8, hd=128): 44 * 2*8*128*2 * 1.05 = 189,235 B/tok
# LFM3 1.7B (6 full layers, hkv=8, hd=64): 6 * 2*8*64*2 * 1.35 = 16,589 B/tok
# Hy4 Flash (16 full layers, hkv=4, hd=128): ~44,237 B/tok
_ARCH_KV_BPT_BF16: dict[str, int] = {
    "qwen4exp": 31_968,
    # Inkling 2 Mini has 16 full-attention visits (hkv=4, hd=128) * 1.35 hybrid pool = 44,237 B/tok
    # (1.65x = 54,067 B/tok when --dspark is active; matches kaillm/cli.py:_estimate_kv_bytes).
    "inkling2_loop": 44_237,
    "qwen35": 88_474,
    "qwen35moe": 49_152,
    "nanbeige": 189_235,
    "lfm3": 16_589,
    "hy_v4_flash": 44_237,
    "gemma4": 32_768,
    # Muse Glimmer 1.5 30B (3:1 SWA-2048 / full-attn iRoPE: 13 full layers, hkv=2, hd=128) * 1.35 = 17,971 B/tok.
    "muse-glimmer": 17_971,
    # Mistral 5 Nano Preview 95B-A7B hybrid GDP + MLA/attention (~24.6 KiB/tok BF16 KV).
    "nemochonk": 24_576,
}

_CONTEXT_LADDER: tuple[int, ...] = (
    262_144,
    196_608,
    131_072,
    98_304,
    65_536,
    49_152,
    32_768,
    24_576,
    16_384,
    8_192,
    4_096,
)

# Qwen4 KV quantization factors (matching empirical RTX 3090/5090 vLLM KV allocations:
# 2.5 GiB tq4 -> ~310k KV tokens; 11.5 GiB k8v4 -> ~945k KV tokens).
_QWEN4_KV_FACTORS: dict[str, float] = {
    "bf16": 1.00,
    "k8v4": 0.40,
    "tq4": 0.26,
}


@dataclass(frozen=True)
class CompanionFile:
    """Additional Hugging Face file required alongside the primary checkpoint (e.g. PLE or drafter)."""

    repo_id: str
    path: str
    size_bytes: int
    role: str  # "ple" | "dspark" | "dflash_repo" | "dspine_dir"


@dataclass(frozen=True)
class CheckpointEntry:
    """One concrete verified Hugging Face checkpoint in the kaiLLM catalog."""

    id: str
    family_id: str
    family_name: str
    family_description: str
    variant_label: str
    tier: str  # "chimachima" | "dondon" | "public"
    architecture: str
    repo_id: str
    primary_file: str  # Primary GGUF filename or repo subdir for Humming/EXL3 safetensors
    extra_files: tuple[str, ...] = ()  # Additional shards in repo_id (e.g. shard 2)
    is_directory: bool = False  # True for Humming/EXL3 safetensors directories
    revision: str = "main"  # Hugging Face branch/tag/commit revision
    vram_weight_bytes: int = 0
    host_engram_bytes: int = 0
    disk_bytes: int = 0
    native_context_len: int = TARGET_CONTEXT_TOKENS
    supported_capabilities: tuple[str, ...] = _QWEN4_CAPS
    optimized_gpus: tuple[str, ...] = ()
    has_embedded_mtp: bool = False
    supports_cpu_expert_offload: bool = False
    cpu_offload_resident_bytes: int = 0
    companion_ple: CompanionFile | None = None
    companion_drafter: CompanionFile | None = None
    tokenizer_subdir: str | None = None
    kv_bytes_per_token_bf16: int | None = None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected local hardware inventory."""

    os_name: str
    arch: str
    gpu_name: str
    compute_capability: str
    gpu_count: int
    total_vram_mib: int | None
    free_vram_mib: int | None
    host_ram_gib: float | None
    disk_free_gib: float | None
    matched_gpu_profile: str
    exact_gpu_match: bool
    unified_memory: bool = False
    backend: str = "cuda"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FitEvaluation:
    """Computed fit, optimal context <= 262k, KV mode, VRAM consumption, and auto Consensus N."""

    entry: CheckpointEntry
    fits: bool
    reason: str | None
    target_context: int
    kv_mode: str  # "auto" (bf16), "fp8", "k8v4", "tq4"
    kv_bytes: int
    vram_budget_bytes: int
    vram_used_bytes: int
    vram_utilization: float
    est_kv_tokens: int
    auto_consensus_n: int
    use_dflash: bool
    use_dspark: bool
    uses_cpu_offload: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _qwen4_chimachima(
    quant: str,
    gpu_gb: float,
    engram_gb: float = 11.52,
    *,
    cpu_offload: bool = False,
) -> CheckpointEntry:
    f1 = f"{quant}/Qwen4-35B-A3B-chimachima-kaiPTQ-{quant}-00001-of-00002.gguf"
    f2 = f"{quant}/Qwen4-35B-A3B-chimachima-kaiPTQ-{quant}-00002-of-00002.gguf"
    return CheckpointEntry(
        id=f"qwen4-chimachima-{quant.lower()}",
        family_id="qwen4-35b-a3b",
        family_name="Qwen4-35B-A3B",
        family_description="35B MoE (3B active) · reasoning, coding & tool calling · 262k context",
        variant_label=f"Chimachima kaiPTQ {quant}",
        tier="chimachima",
        architecture="qwen4exp",
        repo_id="kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ",
        primary_file=f1,
        extra_files=(f2,),
        vram_weight_bytes=int(gpu_gb * _GB),
        host_engram_bytes=int(engram_gb * _GB),
        disk_bytes=int((gpu_gb + engram_gb) * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN4_CAPS,
        optimized_gpus=("GTX 1660 SUPER", "RTX 2060", "RTX 3090", "RTX 4090", "RTX 5090", "RTX PRO 6000"),
        has_embedded_mtp=False,
        supports_cpu_expert_offload=cpu_offload,
        cpu_offload_resident_bytes=int(3.5 * _GIB) if cpu_offload else 0,
        companion_drafter=CompanionFile(
            repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
            path="",
            size_bytes=int(0.45 * _GB),
            role="dflash_repo",
        ),
    )


def _qwen4_dondon(quant: str, gpu_gb: float, engram_gb: float = 11.52, *, cpu_offload: bool = False) -> CheckpointEntry:
    f1 = f"{quant}/Qwen4-35B-A3B-dondon-{quant}-00001-of-00002.gguf"
    f2 = f"{quant}/Qwen4-35B-A3B-dondon-{quant}-00002-of-00002.gguf"
    return CheckpointEntry(
        id=f"qwen4-dondon-{quant.lower()}",
        family_id="qwen4-35b-a3b",
        family_name="Qwen4-35B-A3B",
        family_description="35B MoE (3B active) · reasoning, coding & tool calling · 262k context",
        variant_label=f"Dondon GGUF {quant}",
        tier="dondon",
        architecture="qwen4exp",
        repo_id="kaitchup/Qwen4-35B-A3B-dondon-GGUF",
        primary_file=f1,
        extra_files=(f2,),
        vram_weight_bytes=int(gpu_gb * _GB),
        host_engram_bytes=int(engram_gb * _GB),
        disk_bytes=int((gpu_gb + engram_gb) * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN4_CAPS,
        optimized_gpus=("GTX 1660 SUPER", "RTX 2060", "RTX 3090", "RTX 4090", "RTX 5090", "RTX PRO 6000"),
        has_embedded_mtp=False,
        supports_cpu_expert_offload=cpu_offload,
        cpu_offload_resident_bytes=int(3.5 * _GIB) if cpu_offload else 0,
        companion_drafter=CompanionFile(
            repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
            path="",
            size_bytes=int(0.45 * _GB),
            role="dflash_repo",
        ),
    )


def _qwen4_gsqrco(quant: str, gpu_gb: float) -> CheckpointEntry:
    f1 = f"Qwen4-35B-A3B-GSQ-RCO-{quant}-00001-of-00002.gguf"
    engram_gb = 11.52
    return CheckpointEntry(
        id=f"qwen4-gsqrco-{quant.lower()}",
        family_id="qwen4-35b-a3b",
        family_name="Qwen4-35B-A3B",
        family_description="35B MoE (3B active) · reasoning, coding & tool calling · 262k context",
        variant_label=f"ISTA-DASLab GSQ-RCO {quant}",
        tier="public",
        architecture="qwen4exp",
        repo_id="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        primary_file=f1,
        vram_weight_bytes=int(gpu_gb * _GB),
        host_engram_bytes=int(engram_gb * _GB),
        disk_bytes=int((gpu_gb + engram_gb) * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN4_CAPS,
        optimized_gpus=("RTX 3090", "RTX 4090", "RTX 5090", "RTX PRO 6000"),
        has_embedded_mtp=True,
        companion_ple=CompanionFile(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            path="engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
            size_bytes=int(engram_gb * _GB),
            role="ple",
        ),
        companion_drafter=CompanionFile(
            repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
            path="",
            size_bytes=int(0.45 * _GB),
            role="dflash_repo",
        ),
    )


def _qwen4_unsloth(quant: str, gpu_gb: float, engram_gb: float = 11.52) -> CheckpointEntry:
    f1 = f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
    f2 = f"{quant}/Qwen4-35B-A3B-{quant}-00002-of-00002.gguf"
    return CheckpointEntry(
        id=f"qwen4-unsloth-{quant.lower()}",
        family_id="qwen4-35b-a3b",
        family_name="Qwen4-35B-A3B",
        family_description="35B MoE (3B active) · reasoning, coding & tool calling · 262k context",
        variant_label=f"Unsloth {quant}",
        tier="public",
        architecture="qwen4exp",
        repo_id="unsloth/Qwen4-35B-A3B-GGUF",
        primary_file=f1,
        extra_files=(f2,),
        vram_weight_bytes=int(gpu_gb * _GB),
        host_engram_bytes=int(engram_gb * _GB),
        disk_bytes=int((gpu_gb + engram_gb) * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN4_CAPS,
        optimized_gpus=("RTX 3090", "RTX 4090", "RTX 5090", "RTX PRO 6000"),
        has_embedded_mtp=True,
        companion_drafter=CompanionFile(
            repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
            path="",
            size_bytes=int(0.45 * _GB),
            role="dflash_repo",
        ),
    )


def _inkling_entry(
    tier: str,
    repo_id: str,
    filename: str,
    variant_label: str,
    gpu_gb: float,
    *,
    dspark_repo: str | None = None,
    dspark_file: str | None = None,
    cpu_offload: bool = False,
) -> CheckpointEntry:
    slug = f"inkling-{tier}-{variant_label.split()[-1].lower()}"
    return CheckpointEntry(
        id=slug,
        family_id="inkling-2-mini",
        family_name="Inkling 2 Mini",
        family_description="Fixed-loop MoE · fast coding & reasoning · 262k context · all GPUs incl. DGX Spark",
        variant_label=variant_label,
        tier=tier,
        architecture="inkling2_loop",
        repo_id=repo_id,
        primary_file=filename,
        vram_weight_bytes=int(gpu_gb * _GB),
        disk_bytes=int(gpu_gb * _GB),
        native_context_len=262_144,
        supported_capabilities=_INKLING_CAPS,
        optimized_gpus=(
            "GTX 1660 SUPER", "RTX 2060", "RTX 3050", "RTX 3060", "RTX 3080",
            "RTX 3090", "RTX 5070 Ti", "RTX 5080", "RTX 5090", "RTX PRO 6000", "DGX Spark GB10",
        ),
        supports_cpu_expert_offload=cpu_offload,
        cpu_offload_resident_bytes=int(3.6 * _GIB) if cpu_offload else 0,
        companion_drafter=(
            CompanionFile(repo_id=dspark_repo, path=dspark_file, size_bytes=int(0.40 * _GB), role="dspark")
            if dspark_repo and dspark_file
            else None
        ),
    )


def _hy4_dondon(quant: str, gpu_gb: float, engram_gb: float = 35.64) -> CheckpointEntry:
    f1 = f"Hy4-flash-dondon-{quant}-00001-of-00002.gguf"
    f2 = f"Hy4-flash-dondon-{quant}-00002-of-00002.gguf"
    return CheckpointEntry(
        id=f"hy4-dondon-{quant.lower()}",
        family_id="hy4-flash",
        family_name="Hy4 Flash",
        family_description="Large MoE with host Engram · 262k context · high-VRAM GPUs (48–96 GB)",
        variant_label=f"Dondon GGUF {quant}",
        tier="dondon",
        architecture="hy_v4_flash",
        repo_id="kaitchup/Hy4-flash-dondon-GGUF",
        primary_file=f1,
        extra_files=(f2,),
        vram_weight_bytes=int(gpu_gb * _GB),
        host_engram_bytes=int(engram_gb * _GB),
        disk_bytes=int((gpu_gb + engram_gb) * _GB),
        native_context_len=262_144,
        supported_capabilities=_HY4_CAPS,
        optimized_gpus=("RTX PRO 6000",),
    )


def _muse_glimmer_entry(
    tier: str,
    repo_id: str,
    filename: str,
    variant_label: str,
    disk_gb: float,
) -> CheckpointEntry:
    quant_slug = variant_label.split()[-1].lower()
    return CheckpointEntry(
        id=f"glimmer-{tier}-{quant_slug}",
        family_id="muse-glimmer-1.5-30b",
        family_name="Muse Glimmer 1.5",
        family_description="30B dense hybrid 3:1 SWA/iRoPE · reasoning, coding & tools · DFlash-2 · 262k context",
        variant_label=variant_label,
        tier=tier,
        architecture="muse-glimmer",
        repo_id=repo_id,
        primary_file=filename,
        vram_weight_bytes=int(disk_gb * _GB),
        disk_bytes=int(disk_gb * _GB),
        native_context_len=262_144,
        supported_capabilities=_MUSE_GLIMMER_CAPS,
        optimized_gpus=("RTX 3090", "RTX 4090", "RTX 5090", "RTX PRO 6000"),
        companion_drafter=CompanionFile(
            repo_id="meta-models/Muse-Glimmer-1.5-30B-assistant",
            path="",
            size_bytes=int(0.80 * _GB),
            role="dflash_repo",
        ),
    )


# Curated catalog of verified Hugging Face checkpoints natively supported by kaiLLM.
MODEL_CATALOG: tuple[CheckpointEntry, ...] = (
    # ---------------- Qwen4-35B-A3B ----------------
    # 1. Chimachima (promoted first; ITQ MoE requires all expert layers resident in VRAM,
    #    so IQ2_XXS fits >= 12 GB GPUs directly while 6-8 GB GPUs fall through to Dondon IQ2_XXS
    #    which supports host-RAM expert offload)
    _qwen4_chimachima("Q3_K_S", 17.85),
    _qwen4_chimachima("Q2_K_S", 13.85),
    _qwen4_chimachima("IQ2_XS", 11.85),
    _qwen4_chimachima("IQ2_XXS", 9.93, cpu_offload=False),
    # 2. Dondon (promoted second if no suitable Chimachima)
    _qwen4_dondon("Q5_K_S", 25.91),
    _qwen4_dondon("Q3_K_S", 17.92),
    _qwen4_dondon("Q2_K_S", 13.93),
    _qwen4_dondon("IQ2_XS", 11.92),
    _qwen4_dondon("IQ2_XXS", 9.92, cpu_offload=True),
    # 3. Other public checkpoints
    CheckpointEntry(
        id="qwen4-dokidoki-20gb",
        family_id="qwen4-35b-a3b",
        family_name="Qwen4-35B-A3B",
        family_description="35B MoE (3B active) · reasoning, coding & tool calling · 262k context",
        variant_label="Dokidoki Humming W4A16 (20GB)",
        tier="public",
        architecture="qwen4exp",
        repo_id="kaitchup/Qwen4-35B-A3B-dokidoki-humming",
        primary_file="Qwen4-35B-A3B-dokidoki-20GB",
        is_directory=True,
        vram_weight_bytes=int(21.90 * _GB),
        host_engram_bytes=int(41.00 * _GB),
        disk_bytes=int(62.90 * _GB),
        native_context_len=262_144,
        supported_capabilities=("8.0", "8.6", "8.9", "9.0", "10.0", "12.0"),
        optimized_gpus=("RTX 5090", "RTX PRO 6000"),
        tokenizer_subdir="tokenizer-compat",
        companion_drafter=CompanionFile(
            repo_id="quant-mind/Qwen4-35B-A3B-DFlash2-W4A16",
            path="",
            size_bytes=int(0.45 * _GB),
            role="dflash_repo",
        ),
    ),
    _qwen4_gsqrco("Q4_K_S", 20.92),
    _qwen4_gsqrco("Q3_K_XL", 18.77),
    _qwen4_gsqrco("IQ3_S", 16.61),
    _qwen4_gsqrco("IQ3_XXS", 15.54),
    _qwen4_gsqrco("IQ2_S", 13.39),
    _qwen4_unsloth("UD-Q8_K_XL", 40.53, 21.76),
    _qwen4_unsloth("UD-Q6_K_XL", 30.45, 21.76),
    _qwen4_unsloth("UD-Q5_K_XL", 27.84, 15.36),
    _qwen4_unsloth("UD-Q4_K_XL", 24.72),
    _qwen4_unsloth("UD-Q4_K_M", 23.66),
    _qwen4_unsloth("UD-IQ4_XS", 20.52),
    _qwen4_unsloth("UD-Q3_K_XL", 19.36),
    _qwen4_unsloth("UD-IQ3_XXS", 17.21),
    _qwen4_unsloth("UD-Q2_K_XL", 16.16),
    _qwen4_unsloth("UD-IQ2_XXS", 11.88),
    _qwen4_unsloth("UD-IQ1_S", 9.75),

    # ---------------- Inkling 2 Mini ----------------
    _inkling_entry("chimachima", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_M.gguf", "Chimachima kaiPTQ Q3_K_M", 12.00, dspark_repo="kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("chimachima", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "Inkling-2-Mini-chimachima-kaiPTQ-Q3_K_S.gguf", "Chimachima kaiPTQ Q3_K_S", 10.00, dspark_repo="kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("chimachima", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_S.gguf", "Chimachima kaiPTQ Q2_K_S", 8.00, dspark_repo="kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("chimachima", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "Inkling-2-Mini-chimachima-kaiPTQ-Q2_K_XXS.gguf", "Chimachima kaiPTQ Q2_K_XXS", 6.50, dspark_repo="kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("chimachima", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_S.gguf", "Chimachima kaiPTQ Q1_0_S", 5.93, dspark_repo="kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf", cpu_offload=True),
    _inkling_entry("chimachima", "kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", "Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_XS.gguf", "Chimachima kaiPTQ Q1_0_XS", 5.00, dspark_repo="kaitchup/Inkling-2-Mini-chimachima-kaiPTQ", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf", cpu_offload=True),
    _inkling_entry("dondon", "kaitchup/Inkling-2-Mini-dondon-GGUF", "Inkling-2-Mini-dondon-Q3_K_M.gguf", "Dondon GGUF Q3_K_M", 11.66, dspark_repo="kaitchup/Inkling-2-Mini-dondon-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("dondon", "kaitchup/Inkling-2-Mini-dondon-GGUF", "Inkling-2-Mini-dondon-Q3_K_S.gguf", "Dondon GGUF Q3_K_S", 10.00, dspark_repo="kaitchup/Inkling-2-Mini-dondon-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("dondon", "kaitchup/Inkling-2-Mini-dondon-GGUF", "Inkling-2-Mini-dondon-Q2_K_S.gguf", "Dondon GGUF Q2_K_S", 7.99, dspark_repo="kaitchup/Inkling-2-Mini-dondon-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("dondon", "kaitchup/Inkling-2-Mini-dondon-GGUF", "Inkling-2-Mini-dondon-Q2_K_XXS.gguf", "Dondon GGUF Q2_K_XXS", 6.48, dspark_repo="kaitchup/Inkling-2-Mini-dondon-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf", cpu_offload=True),
    _inkling_entry("public", "ggml-org/Inkling-2-Mini-GGUF", "Inkling-2-Mini-Q8_0.gguf", "ggml-org Q8_0", 27.82),
    _inkling_entry("public", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q8_K_XL.gguf", "Unsloth UD-Q8_K_XL", 22.87, dspark_repo="unsloth/Inkling-2-Mini-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("public", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "Unsloth UD-Q4_K_XL", 17.63, dspark_repo="unsloth/Inkling-2-Mini-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("public", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q3_K_XL.gguf", "Unsloth UD-Q3_K_XL", 13.63, dspark_repo="unsloth/Inkling-2-Mini-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),
    _inkling_entry("public", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q2_K_XL.gguf", "Unsloth UD-Q2_K_XL", 9.14, dspark_repo="unsloth/Inkling-2-Mini-GGUF", dspark_file="dspark-Inkling-2-Mini-Q8_0.gguf"),

    # ---------------- Muse Glimmer 1.5 30B ----------------
    _muse_glimmer_entry(
        "chimachima",
        "kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ",
        "Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf",
        "Chimachima kaiPTQ IQ2_M",
        14.18,
    ),
    _muse_glimmer_entry(
        "dondon",
        "kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF",
        "Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf",
        "Dondon GGUF Q3_K_S",
        16.04,
    ),

    # ---------------- Qwen3.8 27B ----------------
    CheckpointEntry(
        id="qwen38-chimachima-q2_k_xs",
        family_id="qwen3.8-27b",
        family_name="Qwen3.8 27B",
        family_description="27B dense model · strong general & coding quality · 262k context",
        variant_label="Chimachima kaiPTQ Q2_K_XS",
        tier="chimachima",
        architecture="qwen35",
        repo_id="kaitchup/Qwen3.8-27B-chimachima-kaiPTQ",
        primary_file="Qwen3.8-27B-chimachima-Q2_K_XS.gguf",
        vram_weight_bytes=int(8.63 * _GB),
        disk_bytes=int(8.63 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_ITQ_CAPS,
        optimized_gpus=("RTX 3060", "RTX 3090", "RTX 5080", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="qwen38-chimachima-q2_k_xxs",
        family_id="qwen3.8-27b",
        family_name="Qwen3.8 27B",
        family_description="27B dense model · strong general & coding quality · 262k context",
        variant_label="Chimachima kaiPTQ Q2_K_XXS",
        tier="chimachima",
        architecture="qwen35",
        repo_id="kaitchup/Qwen3.8-27B-chimachima-kaiPTQ",
        primary_file="Qwen3.8-27B-chimachima-Q2_K_XXS.gguf",
        vram_weight_bytes=int(6.73 * _GB),
        disk_bytes=int(6.73 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_ITQ_CAPS,
        optimized_gpus=("RTX 3060", "RTX 3090", "RTX 5080", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="qwen38-slq-q6_k",
        family_id="qwen3.8-27b",
        family_name="Qwen3.8 27B",
        family_description="27B dense model · strong general & coding quality · 262k context",
        variant_label="Kaitchup SLQ EAR99 Q6_K",
        tier="public",
        architecture="qwen35",
        repo_id="kaitchup/Qwen3.8-27B-SLQ-GGUF",
        primary_file="Qwen3.8-27B-SLQ-EAR99-Q6_K.gguf",
        vram_weight_bytes=int(23.70 * _GB),
        disk_bytes=int(23.70 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_GGUF_CAPS,
        optimized_gpus=("RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="qwen38-unsloth-ud-q4_k_xl",
        family_id="qwen3.8-27b",
        family_name="Qwen3.8 27B",
        family_description="27B dense model · strong general & coding quality · 262k context",
        variant_label="Unsloth UD-Q4_K_XL",
        tier="public",
        architecture="qwen35",
        repo_id="unsloth/Qwen3.8-27B-GGUF",
        primary_file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        vram_weight_bytes=int(17.66 * _GB),
        disk_bytes=int(17.66 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_GGUF_CAPS,
        optimized_gpus=("RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="qwen38-unsloth-ud-q2_k_xl",
        family_id="qwen3.8-27b",
        family_name="Qwen3.8 27B",
        family_description="27B dense model · strong general & coding quality · 262k context",
        variant_label="Unsloth UD-Q2_K_XL",
        tier="public",
        architecture="qwen35",
        repo_id="unsloth/Qwen3.8-27B-GGUF",
        primary_file="Qwen3.8-27B-UD-Q2_K_XL.gguf",
        vram_weight_bytes=int(9.95 * _GB),
        disk_bytes=int(9.95 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_GGUF_CAPS,
        optimized_gpus=("RTX 5080", "RTX 5090", "RTX PRO 6000"),
    ),

    # ---------------- DaisyRose 27B ----------------
    CheckpointEntry(
        id="daisyrose-chimachima-q2_k_xs",
        family_id="daisyrose-27b",
        family_name="DaisyRose 27B",
        family_description="27B dense creative & general model · 262k context",
        variant_label="Chimachima kaiPTQ Q2_K_XS",
        tier="chimachima",
        architecture="qwen35",
        repo_id="kaitchup/DaisyRose-27B-chimachima-kaiPTQ",
        primary_file="DaisyRose-27B-chimachima-kaiPTQ-Q2_K_XS.gguf",
        vram_weight_bytes=int(8.65 * _GB),
        disk_bytes=int(8.65 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_ITQ_CAPS,
        optimized_gpus=("RTX 3090", "RTX 4090", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="daisyrose-chimachima-q2_k_xxs",
        family_id="daisyrose-27b",
        family_name="DaisyRose 27B",
        family_description="27B dense creative & general model · 262k context",
        variant_label="Chimachima kaiPTQ Q2_K_XXS",
        tier="chimachima",
        architecture="qwen35",
        repo_id="kaitchup/DaisyRose-27B-chimachima-kaiPTQ",
        primary_file="DaisyRose-27B-chimachima-kaiPTQ-Q2_K_XXS.gguf",
        vram_weight_bytes=int(6.73 * _GB),
        disk_bytes=int(6.73 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_ITQ_CAPS,
        optimized_gpus=("RTX 3060", "RTX 3090", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="daisyrose-dondon-iq2_m",
        family_id="daisyrose-27b",
        family_name="DaisyRose 27B",
        family_description="27B dense creative & general model · 262k context",
        variant_label="Dondon GGUF IQ2_M",
        tier="dondon",
        architecture="qwen35",
        repo_id="kaitchup/DaisyRose-27B-dondon-GGUF",
        primary_file="DaisyRose-27B-dondon-IQ2_M.gguf",
        vram_weight_bytes=int(10.36 * _GB),
        disk_bytes=int(10.36 * _GB),
        native_context_len=262_144,
        supported_capabilities=_QWEN35_GGUF_CAPS,
        optimized_gpus=("RTX 5090", "RTX PRO 6000"),
    ),

    # ---------------- Nanbeige4.3-3B ----------------
    CheckpointEntry(
        id="nanbeige-chimachima-q4_k_s",
        family_id="nanbeige4.3-3b",
        family_name="Nanbeige4.3-3B",
        family_description="Looped 3B reasoning & tool model · ultra-fast · 262k context",
        variant_label="Chimachima kaiPTQ Q4_K_S",
        tier="chimachima",
        architecture="nanbeige",
        repo_id="kaitchup/Nanbeige4.3-3B-chimachima-kaiPTQ",
        primary_file="Nanbeige4.3-3B-chimachima-kaiPTQ-Q4_K_S.gguf",
        vram_weight_bytes=int(2.49 * _GB),
        disk_bytes=int(2.49 * _GB),
        native_context_len=262_144,
        supported_capabilities=_NANBEIGE_CAPS,
        optimized_gpus=("RTX 3060", "RTX 3090", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="nanbeige-chimachima-q3_k_s",
        family_id="nanbeige4.3-3b",
        family_name="Nanbeige4.3-3B",
        family_description="Looped 3B reasoning & tool model · ultra-fast · 262k context",
        variant_label="Chimachima kaiPTQ Q3_K_S",
        tier="chimachima",
        architecture="nanbeige",
        repo_id="kaitchup/Nanbeige4.3-3B-chimachima-kaiPTQ",
        primary_file="Nanbeige4.3-3B-chimachima-kaiPTQ-Q3_K_S.gguf",
        vram_weight_bytes=int(1.99 * _GB),
        disk_bytes=int(1.99 * _GB),
        native_context_len=262_144,
        supported_capabilities=_NANBEIGE_CAPS,
        optimized_gpus=("RTX 3050", "RTX 3060", "RTX 3090", "RTX 5090"),
    ),
    CheckpointEntry(
        id="nanbeige-dondon-q4_k_s",
        family_id="nanbeige4.3-3b",
        family_name="Nanbeige4.3-3B",
        family_description="Looped 3B reasoning & tool model · ultra-fast · 262k context",
        variant_label="Dondon GGUF Q4_K_S",
        tier="dondon",
        architecture="nanbeige",
        repo_id="kaitchup/Nanbeige4.3-3B-dondon-GGUF",
        primary_file="Nanbeige4.3-3B-dondon-Q4_K_S.gguf",
        vram_weight_bytes=int(2.50 * _GB),
        disk_bytes=int(2.50 * _GB),
        native_context_len=262_144,
        supported_capabilities=_NANBEIGE_CAPS,
        optimized_gpus=("RTX 3060", "RTX 3090", "RTX 5090"),
    ),
    CheckpointEntry(
        id="nanbeige-public-bf16",
        family_id="nanbeige4.3-3b",
        family_name="Nanbeige4.3-3B",
        family_description="Looped 3B reasoning & tool model · ultra-fast · 262k context",
        variant_label="Official BF16",
        tier="public",
        architecture="nanbeige",
        repo_id="Nanbeige/Nanbeige4.3-3B-GGUF",
        primary_file="Nanbeige4.3-3B-BF16.gguf",
        vram_weight_bytes=int(8.34 * _GB),
        disk_bytes=int(8.34 * _GB),
        native_context_len=262_144,
        supported_capabilities=_NANBEIGE_CAPS,
        optimized_gpus=("RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="nanbeige-public-q4_k_m",
        family_id="nanbeige4.3-3b",
        family_name="Nanbeige4.3-3B",
        family_description="Looped 3B reasoning & tool model · ultra-fast · 262k context",
        variant_label="Official Q4_K_M",
        tier="public",
        architecture="nanbeige",
        repo_id="Nanbeige/Nanbeige4.3-3B-GGUF",
        primary_file="Nanbeige4.3-3B-Q4_K_M.gguf",
        vram_weight_bytes=int(2.79 * _GB),
        disk_bytes=int(2.79 * _GB),
        native_context_len=262_144,
        supported_capabilities=_NANBEIGE_CAPS,
        optimized_gpus=("RTX 3090", "RTX 5090"),
    ),

    # ---------------- LFM3 1.7B ----------------
    CheckpointEntry(
        id="lfm3-chimachima-1500mb",
        family_id="lfm3-1.7b",
        family_name="LFM3 1.7B",
        family_description="Ultra-compact 1.7B hybrid model · instant startup · runs on any GPU",
        variant_label="Chimachima kaiPTQ 1500MB",
        tier="chimachima",
        architecture="lfm3",
        repo_id="kaitchup/LFM3-1.7B-chimachima-kaiPTQ",
        primary_file="LFM3-1.7B-chimachima-1500MB.gguf",
        vram_weight_bytes=int(1.49 * _GB),
        disk_bytes=int(1.49 * _GB),
        native_context_len=32_768,
        supported_capabilities=_LFM3_CAPS,
        optimized_gpus=("RTX 3060", "RTX 3090", "RTX 5070 Ti", "RTX 5080", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="lfm3-chimachima-750mb",
        family_id="lfm3-1.7b",
        family_name="LFM3 1.7B",
        family_description="Ultra-compact 1.7B hybrid model · instant startup · runs on any GPU",
        variant_label="Chimachima kaiPTQ 750MB",
        tier="chimachima",
        architecture="lfm3",
        repo_id="kaitchup/LFM3-1.7B-chimachima-kaiPTQ",
        primary_file="LFM3-1.7B-chimachima-750MB.gguf",
        vram_weight_bytes=int(0.74 * _GB),
        disk_bytes=int(0.74 * _GB),
        native_context_len=32_768,
        supported_capabilities=_LFM3_CAPS,
        optimized_gpus=("GTX 1660 SUPER", "RTX 2060", "RTX 3050", "RTX 3060", "RTX 3090", "RTX 5090"),
    ),
    CheckpointEntry(
        id="lfm3-suisui-q4_0_xs",
        family_id="lfm3-1.7b",
        family_name="LFM3 1.7B",
        family_description="Ultra-compact 1.7B hybrid model · instant startup · runs on any GPU",
        variant_label="Suisui GGUF Q4_0_XS",
        tier="public",
        architecture="lfm3",
        repo_id="kaitchup/LFM3-1.7B-suisui-GGUF",
        primary_file="LFM3-1.7B-suisui-Q4_0_XS.gguf",
        vram_weight_bytes=int(1.25 * _GB),
        disk_bytes=int(1.25 * _GB),
        native_context_len=32_768,
        supported_capabilities=_LFM3_CAPS,
        optimized_gpus=("RTX 3090", "RTX 5070 Ti", "RTX 5080", "RTX 5090", "RTX PRO 6000"),
    ),
    CheckpointEntry(
        id="lfm3-liquidai-qad-q4_0",
        family_id="lfm3-1.7b",
        family_name="LFM3 1.7B",
        family_description="Ultra-compact 1.7B hybrid model · instant startup · runs on any GPU",
        variant_label="LiquidAI QAD-Q4_0",
        tier="public",
        architecture="lfm3",
        repo_id="LiquidAI/LFM3-1.7B-GGUF",
        primary_file="LFM3-1.7B-QAD-Q4_0.gguf",
        vram_weight_bytes=int(1.05 * _GB),
        disk_bytes=int(1.05 * _GB),
        native_context_len=32_768,
        supported_capabilities=_LFM3_CAPS,
        optimized_gpus=("RTX 3090", "RTX 5080", "RTX 5090", "RTX PRO 6000"),
    ),

    # ---------------- Mistral 5 Nano Preview (95B-A7B MoE) ----------------
    CheckpointEntry(
        id="mistral5-nano-chimachima",
        family_id="mistral5-nano",
        family_name="Mistral 5 Nano",
        family_description="95B MoE (7B active) · reasoning, coding & tool calling · 262k context · 48–96 GB GPUs",
        variant_label="Chimachima kaiPTQ 29.5GB",
        tier="chimachima",
        architecture="nemochonk",
        repo_id="kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ",
        primary_file="NemoChonk-Nano-95B-A7B-Preview-chimachima-29.5GB.gguf",
        vram_weight_bytes=int(29.50 * _GB),
        disk_bytes=int(29.50 * _GB),
        native_context_len=262_144,
        supported_capabilities=_MISTRAL5_CAPS,
        optimized_gpus=("RTX PRO 6000",),
    ),

    # ---------------- Hy4 Flash (No Chimachima -> promotes Dondon!) ----------------
    _hy4_dondon("Q3_K_XXS", 64.89),
    _hy4_dondon("Q2_K_M", 56.26),
    _hy4_dondon("Q2_K_XS", 49.06),
    _hy4_dondon("Q2_K_XXS", 46.74),
    _hy4_dondon("Q1_K_M", 41.17),
    _hy4_dondon("Q1_K_S", 37.83),
    CheckpointEntry(
        id="hy4-xylolabs-iq2_m",
        family_id="hy4-flash",
        family_name="Hy4 Flash",
        family_description="Large MoE with host Engram · 262k context · high-VRAM GPUs (48–96 GB)",
        variant_label="Xylolabs IQ2_M-E4",
        tier="public",
        architecture="hy_v4_flash",
        repo_id="Xylolabs/Hy4-flash-GGUF",
        primary_file="Hy4-flash-IQ2_M-E4-00001-of-00002.gguf",
        extra_files=("Hy4-flash-IQ2_M-E4-00002-of-00002.gguf",),
        vram_weight_bytes=int(56.26 * _GB),
        host_engram_bytes=int(35.64 * _GB),
        disk_bytes=int(91.90 * _GB),
        native_context_len=262_144,
        supported_capabilities=_HY4_CAPS,
        optimized_gpus=("RTX PRO 6000",),
    ),
)

# Display order of model families in the interactive installer menu (flagship Qwen4 first).
FAMILY_DISPLAY_ORDER: tuple[str, ...] = (
    "qwen4-35b-a3b",
    "inkling-2-mini",
    "muse-glimmer-1.5-30b",
    "mistral5-nano",
    "qwen3.8-27b",
    "daisyrose-27b",
    "hy4-flash",
    "nanbeige4.3-3b",
    "lfm3-1.7b",
)


def _align_up(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _align_down(value: int, step: int) -> int:
    return (value // step) * step


def match_gpu_profile(gpu_name: str, capability: str, total_vram_mib: int | None) -> tuple[str, bool]:
    """Match detected GPU to an optimized kaiLLM profile (exact name match or nearest by cap/VRAM)."""
    upper = (gpu_name or "").upper()
    for prof in OPTIMIZED_GPU_PROFILES:
        if prof["name"].upper() in upper:
            return str(prof["name"]), True
    if capability == "12.1":
        return "DGX Spark GB10", True

    vram_gib = (total_vram_mib / 1024.0) if total_vram_mib is not None else 24.0
    best_name = "RTX 3090"
    best_dist = float("inf")
    for prof in OPTIMIZED_GPU_PROFILES:
        cap_pen = 0.0 if prof["capability"] == capability else 8.0
        dist = cap_pen + abs(float(prof["vram_gib"]) - vram_gib)
        if dist < best_dist:
            best_dist = dist
            best_name = str(prof["name"])
    return best_name, False


def detect_hardware(
    *,
    device: str = "0",
    models_dir: Path | None = None,
    gpu_override: dict[str, Any] | None = None,
) -> HardwareProfile:
    """Detect GPU(s), host RAM, disk free space, and nearest kaiLLM-optimized GPU profile."""
    os_name = "Windows" if IS_WINDOWS else platform.system()
    arch = platform.machine().lower()
    if arch == "amd64":
        arch = "x86_64"

    backend = "cuda"
    non_cuda_unified = False
    if gpu_override is not None:
        gpu_name = str(gpu_override.get("name") or "Simulated GPU")
        capability = str(gpu_override.get("compute_capability") or "8.6")
        total_mib = gpu_override.get("total_memory_MiB")
        free_mib = gpu_override.get("free_memory_MiB", total_mib)
        gpu_count = int(gpu_override.get("gpu_count", 1) or 1)
        backend = str(
            gpu_override.get("backend")
            or ("vulkan" if capability == "vulkan" else ("cpu" if capability == "cpu" else "cuda"))
        ).lower()
        non_cuda_unified = bool(gpu_override.get("unified_memory", backend in ("vulkan", "cpu")))
    else:
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=compute_cap,memory.total,memory.free,name",
                    "--format=csv,noheader,nounits",
                    "-i",
                    device,
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            lines = [line for line in completed.stdout.splitlines() if line.strip()]
            if not lines:
                raise RuntimeError("nvidia-smi returned no CUDA devices")
            rows = [tuple(part.strip() for part in line.split(",", 3)) for line in lines]
            capability = rows[0][0]
            total_mib = None if any("N/A" in r[1] for r in rows) else min(int(r[1]) for r in rows)
            free_mib = None if any("N/A" in r[2] for r in rows) else min(int(r[2]) for r in rows)
            gpu_name = rows[0][3] if len(rows) == 1 else f"{len(rows)}x {rows[0][3]}"
            gpu_count = len(rows)
        except (OSError, subprocess.SubprocessError, RuntimeError):
            from .vulkan_backend import detect_non_cuda_gpu

            nc = detect_non_cuda_gpu()
            gpu_name = str(nc.get("name") or "CPU")
            backend = str(nc.get("backend") or "cpu").lower()
            capability = str(nc.get("compute_capability") or backend)
            total_mib = nc.get("total_memory_MiB")
            free_mib = nc.get("free_memory_MiB", total_mib)
            gpu_count = 1
            non_cuda_unified = bool(nc.get("unified_memory", True))

    if backend in ("vulkan", "cpu"):
        unified = non_cuda_unified
        matched_name = f"{gpu_name} ({backend.upper()})"
        exact_match = False
    else:
        unified = capability == "12.1" or total_mib is None
        matched_name, exact_match = match_gpu_profile(gpu_name, capability, total_mib)
    host_ram = available_host_ram_gib()

    target_dir = Path(models_dir) if models_dir else models_root()
    probe_dir = target_dir
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    try:
        disk_free_gib = round(shutil.disk_usage(probe_dir).free / float(_GIB), 1)
    except OSError:
        disk_free_gib = None

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        gpu_name=gpu_name,
        compute_capability=capability,
        gpu_count=gpu_count,
        total_vram_mib=int(total_mib) if total_mib is not None else None,
        free_vram_mib=int(free_mib) if free_mib is not None else None,
        host_ram_gib=host_ram,
        disk_free_gib=disk_free_gib,
        matched_gpu_profile=matched_name,
        exact_gpu_match=exact_match,
        unified_memory=unified,
        backend=backend,
    )


def _auto_consensus_n(
    kv_bytes: int,
    eff_bpt: float,
    max_model_len: int,
    *,
    architecture: str,
    fixed_kv_bytes: int = 384 * _MIB,
) -> tuple[int, int]:
    """Compute auto Consensus stream count N in [1..5] matching kaillm.cli.compute_auto_consensus_n."""
    from .cli import compute_auto_consensus_n

    return compute_auto_consensus_n(
        kv_bytes,
        eff_bpt,
        max_model_len,
        architecture=architecture,
        fixed_kv_bytes=fixed_kv_bytes,
    )


def evaluate_checkpoint_fit(
    entry: CheckpointEntry,
    hw: HardwareProfile,
    *,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
) -> FitEvaluation:
    """Evaluate exact VRAM fit, highest context <= 262k, KV mode, and auto Consensus N."""
    desired_ctx = min(int(max_context_cap), int(entry.native_context_len))
    warnings: list[str] = []

    if hw.backend in ("vulkan", "cpu"):
        from .vulkan_backend import VULKAN_UNSUPPORTED_ARCHS

        if (
            entry.tier == "chimachima"
            or entry.is_directory
            or entry.companion_ple is not None
            or (entry.architecture or "").lower() in VULKAN_UNSUPPORTED_ARCHS
        ):
            return FitEvaluation(
                entry=entry,
                fits=False,
                reason="Requires NVIDIA CUDA GPU (use a standard Dondon/Unsloth GGUF on Vulkan/CPU)",
                target_context=0,
                kv_mode="auto",
                kv_bytes=0,
                vram_budget_bytes=0,
                vram_used_bytes=0,
                vram_utilization=0.0,
                est_kv_tokens=0,
                auto_consensus_n=1,
                use_dflash=False,
                use_dspark=False,
                uses_cpu_offload=False,
            )

        base_bpt = float(
            entry.kv_bytes_per_token_bf16
            if entry.kv_bytes_per_token_bf16 and entry.kv_bytes_per_token_bf16 > 0
            else _ARCH_KV_BPT_BF16.get(entry.architecture, 32_768)
        )
        # Vulkan/CPU uses q8_0 KV cache (represented as "fp8" in kaiLLM CLI -> `-ctk q8_0 -ctv q8_0`).
        eff_bpt = base_bpt * 0.55
        fixed_kv = 256 * _MIB
        gpu_total_b = int((hw.total_vram_mib or 0) * _MIB)
        gpu_budget_b = int(gpu_total_b * (0.85 if hw.unified_memory else 0.88)) if hw.backend == "vulkan" else 0
        ram_total_gib = hw.host_ram_gib if hw.host_ram_gib is not None else (gpu_total_b / _GIB if gpu_total_b else 16.0)
        ram_budget_b = int(ram_total_gib * _GIB * 0.82)
        weights_padded = int(entry.vram_weight_bytes * 1.06)
        overhead = 512 * _MIB

        full_gpu_avail_kv = max(0, _align_down(gpu_budget_b - weights_padded - overhead, 64 * _MIB))
        min_4k_kv = _align_up(int(4096 * eff_bpt) + fixed_kv, 64 * _MIB)
        uses_offload = False

        if hw.backend == "vulkan" and full_gpu_avail_kv >= min_4k_kv:
            avail_kv = full_gpu_avail_kv
            budget_used_ref = max(gpu_budget_b, 1)
        else:
            # Hybrid Vulkan + CPU RAM offload (or CPU-only).
            pool_budget_b = max(gpu_budget_b, ram_budget_b)
            # For Qwen4 with bundled Engram table, ensure total disk/active RAM fits comfortably.
            total_active_w = weights_padded + int(entry.host_engram_bytes * 0.35)
            hybrid_avail_kv = max(0, _align_down(pool_budget_b - total_active_w - overhead, 64 * _MIB))
            if hybrid_avail_kv < min_4k_kv:
                return FitEvaluation(
                    entry=entry,
                    fits=False,
                    reason=(
                        f"Weights ({entry.vram_weight_bytes / _GIB:.1f} GiB) exceed available "
                        f"{hw.backend.upper()}/RAM budget ({pool_budget_b / _GIB:.1f} GiB)"
                    ),
                    target_context=0,
                    kv_mode="q8_0",
                    kv_bytes=0,
                    vram_budget_bytes=pool_budget_b,
                    vram_used_bytes=total_active_w + overhead,
                    vram_utilization=1.0,
                    est_kv_tokens=0,
                    auto_consensus_n=1,
                    use_dflash=False,
                    use_dspark=False,
                    uses_cpu_offload=True,
                )
            uses_offload = True
            avail_kv = hybrid_avail_kv
            budget_used_ref = max(pool_budget_b, 1)
            if hw.backend == "vulkan":
                warnings.append(
                    f"Exceeds Vulkan iGPU pool ({gpu_total_b / _GIB:.1f} GiB); spills overflow layers/experts "
                    f"to CPU RAM ({ram_total_gib:.1f} GiB available) — slower than full-GPU."
                )
            else:
                warnings.append("Running on CPU (no Vulkan/CUDA GPU detected).")

        laptop_ctx_cap = min(desired_ctx, 131_072)
        chosen_ctx = max(
            (c for c in _CONTEXT_LADDER if c <= laptop_ctx_cap and _align_up(int(c * eff_bpt) + fixed_kv, 64 * _MIB) <= avail_kv),
            default=4096,
        )
        kv_alloc = min(avail_kv, _align_up(int(chosen_ctx * eff_bpt) + fixed_kv, 64 * _MIB))
        est_tok = max(chosen_ctx, int(max(0, kv_alloc - fixed_kv) / max(eff_bpt, 1.0)))
        if entry.host_engram_bytes > 0 and hw.unified_memory and ram_total_gib > 0:
            engram_gib = entry.host_engram_bytes / float(_GIB)
            if (entry.vram_weight_bytes / float(_GIB)) + engram_gib > ram_total_gib * 0.90:
                warnings.append(
                    f"Bundled Engram table ({engram_gib:.1f} GiB) streams lazily from OS page cache/SSD."
                )
        if hw.disk_free_gib is not None and entry.disk_bytes > 0:
            disk_need_gib = entry.disk_bytes / float(_GIB)
            if disk_need_gib > hw.disk_free_gib * 0.95:
                warnings.append(
                    f"Model requires ~{disk_need_gib:.1f} GiB disk space (only {hw.disk_free_gib:.1f} GiB free)."
                )
        vram_used = weights_padded + overhead + kv_alloc
        return FitEvaluation(
            entry=entry,
            fits=True,
            reason=None,
            target_context=chosen_ctx,
            kv_mode="q8_0",
            kv_bytes=kv_alloc,
            vram_budget_bytes=budget_used_ref,
            vram_used_bytes=vram_used,
            vram_utilization=round(min(1.0, vram_used / budget_used_ref), 4),
            est_kv_tokens=est_tok,
            auto_consensus_n=1,
            use_dflash=False,
            use_dspark=False,
            uses_cpu_offload=uses_offload,
            warnings=tuple(warnings),
        )

    if hw.compute_capability not in entry.supported_capabilities:
        return FitEvaluation(
            entry=entry,
            fits=False,
            reason=f"Requires compute capability in {entry.supported_capabilities} (detected sm_{hw.compute_capability.replace('.', '')})",
            target_context=0,
            kv_mode="auto",
            kv_bytes=0,
            vram_budget_bytes=0,
            vram_used_bytes=0,
            vram_utilization=0.0,
            est_kv_tokens=0,
            auto_consensus_n=1,
            use_dflash=False,
            use_dspark=False,
            uses_cpu_offload=False,
        )

    # Multi-GPU parallelism compatibility:
    # - Packed YAQA / ITQ (`chimachima`) requires tensor_parallel_size=1 and scales across
    #   multiple GPUs via --pipeline-parallel-size N (supported on Qwen4Exp, Qwen3.5/3.8, etc.).
    # - Inkling 2 Mini is a looped transformer (cross-pass bank state) with no SupportsPP, so
    #   on gpu_count > 1 Inkling Chimachima kaiPTQ stays single-GPU and promotes Dondon/public
    #   GGUFs running with --tensor-parallel-size N.
    if hw.gpu_count > 1 and entry.tier == "chimachima" and entry.architecture == "inkling2_loop":
        return FitEvaluation(
            entry=entry,
            fits=False,
            reason=(
                f"{entry.family_name} Chimachima kaiPTQ requires single-GPU (TP=1, looped layers have no PP); "
                "multi-GPU promotes Dondon/public GGUFs with --tensor-parallel-size."
            ),
            target_context=0,
            kv_mode="auto",
            kv_bytes=0,
            vram_budget_bytes=0,
            vram_used_bytes=0,
            vram_utilization=0.0,
            est_kv_tokens=0,
            auto_consensus_n=1,
            use_dflash=False,
            use_dspark=False,
            uses_cpu_offload=False,
        )

    base_bpt = float(
        entry.kv_bytes_per_token_bf16
        if entry.kv_bytes_per_token_bf16 and entry.kv_bytes_per_token_bf16 > 0
        else _ARCH_KV_BPT_BF16.get(entry.architecture, 32_768)
    )
    fixed_kv = 384 * _MIB if entry.architecture in ("qwen4exp", "inkling2_loop") else 256 * _MIB

    # Unified-memory targets (e.g., DGX Spark GB10 128 GB)
    if hw.unified_memory or hw.total_vram_mib is None:
        ram_bytes = int((hw.host_ram_gib or 96.0) * _GIB)
        budget = int(ram_bytes * 0.75)
        weights_padded = int(entry.vram_weight_bytes * 1.08)
        overhead = int(4.0 * _GIB)
        avail_kv = max(0, _align_down(budget - weights_padded - overhead, 64 * _MIB))
        min_kv = _align_up(int(desired_ctx * base_bpt) + fixed_kv, 64 * _MIB)
        if avail_kv < 1024 * _MIB:
            return FitEvaluation(
                entry=entry, fits=False, reason="Insufficient unified memory",
                target_context=0, kv_mode="auto", kv_bytes=0,
                vram_budget_bytes=budget, vram_used_bytes=weights_padded + overhead,
                vram_utilization=1.0, est_kv_tokens=0, auto_consensus_n=1,
                use_dflash=False, use_dspark=False, uses_cpu_offload=False,
            )
        chosen_ctx = desired_ctx if avail_kv >= min_kv else max(
            (c for c in _CONTEXT_LADDER if c <= desired_ctx and _align_up(int(c * base_bpt) + fixed_kv, 64 * _MIB) <= avail_kv),
            default=8192,
        )
        kv_alloc = min(avail_kv, _align_up(int(min_kv * 2.5), 64 * _MIB))
        n_streams, est_tok = _auto_consensus_n(kv_alloc, base_bpt, chosen_ctx, architecture=entry.architecture, fixed_kv_bytes=fixed_kv)
        return FitEvaluation(
            entry=entry, fits=True, reason=None, target_context=chosen_ctx,
            kv_mode="auto", kv_bytes=kv_alloc, vram_budget_bytes=budget,
            vram_used_bytes=weights_padded + overhead + kv_alloc,
            vram_utilization=min(1.0, (weights_padded + overhead + kv_alloc) / max(budget, 1)),
            est_kv_tokens=est_tok, auto_consensus_n=n_streams,
            use_dflash=False, use_dspark=bool(entry.companion_drafter and entry.companion_drafter.role == "dspark"),
            uses_cpu_offload=False,
        )

    total_per_gpu = hw.total_vram_mib * _MIB
    # Use total GPU VRAM for model sizing (while warning if live free VRAM is currently lower due to other apps).
    if hw.free_vram_mib is not None and hw.free_vram_mib < int(hw.total_vram_mib * 0.85):
        warnings.append(
            f"GPU currently has {hw.free_vram_mib / 1024:.1f}/{hw.total_vram_mib / 1024:.1f} GiB free; "
            "close other GPU apps before starting."
        )
    # Keep ~1.5% margin for CUDA context; match empirically verified RTX 3090 (24 GiB) & RTX 5090 (32 GiB) footprints.
    effective_per_gpu = int(total_per_gpu * 0.985)
    stages = max(1, hw.gpu_count)
    budget_bytes = effective_per_gpu * stages

    # Check whether automatic CPU-RAM offloading applies when model weights exceed GPU VRAM.
    # Total usable memory is treated as GPU VRAM + usable host RAM (with a light warning that
    # offloading is slower than full-VRAM execution).
    uses_offload = False
    raw_weights = entry.vram_weight_bytes
    host_avail_bytes = int((hw.host_ram_gib or 0.0) * _GIB) if hw.host_ram_gib else 0
    if host_avail_bytes > 8 * _GIB:
        usable_ram_bytes = max(0, host_avail_bytes - max(4 * _GIB, int(host_avail_bytes * 0.12)))
    else:
        usable_ram_bytes = max(0, host_avail_bytes - int(host_avail_bytes * 0.20))

    offload_env_enabled = os.environ.get("KAILLM_CPU_OFFLOAD", "auto").strip().lower() not in (
        "0", "false", "no", "off", "disable", "disabled",
    )
    if (
        entry.supports_cpu_expert_offload
        and entry.cpu_offload_resident_bytes > 0
        and budget_bytes < int(10.5 * _GIB)
        and raw_weights > int(budget_bytes * 0.72)
    ):
        uses_offload = True
        raw_weights = entry.cpu_offload_resident_bytes
        warnings.append("Uses automatic CPU-RAM expert offloading to fit on <=10 GiB GPU (slower than full-VRAM).")
    elif offload_env_enabled and usable_ram_bytes > 0 and raw_weights > int(budget_bytes * 0.72):
        arch_low = (entry.architecture or "").lower()
        is_itq_qwen4 = arch_low == "qwen4exp" and entry.tier == "chimachima" and not entry.supports_cpu_expert_offload
        is_moe_arch = (
            not is_itq_qwen4
            and (
                entry.supports_cpu_expert_offload
                or "moe" in arch_low
                or arch_low in ("qwen4exp", "inkling2_loop", "qwen35moe", "qwen3moe", "mixtral", "deepseek", "deepseek2", "deepseek41", "llama4")
            )
        )
        is_generic_offloadable = bool(entry.is_directory) and not is_itq_qwen4
        if is_moe_arch or is_generic_offloadable:
            if entry.cpu_offload_resident_bytes > 0:
                min_res = entry.cpu_offload_resident_bytes
            elif arch_low == "qwen4exp":
                min_res = min(raw_weights, int(3.5 * _GIB))
            elif arch_low == "inkling2_loop":
                min_res = min(raw_weights, int(3.6 * _GIB))
            elif is_moe_arch:
                min_res = min(raw_weights, max(int(2.2 * _GIB), int(raw_weights * 0.22)))
            else:
                min_res = min(raw_weights, max(int(1.5 * _GIB), int(raw_weights * 0.18)))
            # Keep as many weights in VRAM as fit comfortably alongside overhead + KV headroom.
            if effective_per_gpu <= 10 * _GIB:
                est_oh = int(1.1 * _GIB) * stages
                kv_floor = int(0.85 * _GIB)
            elif effective_per_gpu <= 16 * _GIB:
                est_oh = int(1.8 * _GIB) * stages
                kv_floor = int(1.5 * _GIB)
            else:
                est_oh = max(int(3.0 * _GIB), int(effective_per_gpu * 0.08)) * stages
                kv_floor = int(1.5 * _GIB)
            target_vram_weights = max(min_res, int((budget_bytes - est_oh - kv_floor) / 1.08))
            spill_bytes = max(0, raw_weights - target_vram_weights)
            if spill_bytes > 0 and spill_bytes <= usable_ram_bytes and min_res <= target_vram_weights:
                uses_offload = True
                raw_weights = target_vram_weights
                pool_gib = (budget_bytes + usable_ram_bytes) / float(_GIB)
                warnings.append(
                    f"Exceeds GPU VRAM ({entry.vram_weight_bytes / _GIB:.1f} GiB > {total_per_gpu * stages / _GIB:.1f} GiB); "
                    f"offloads ~{spill_bytes / _GIB:.1f} GiB to CPU RAM (VRAM+RAM pool: {pool_gib:.1f} GiB) — slower than full-VRAM."
                )

    # Decide drafter (DFlash2 for Qwen4 when VRAM fits; DSpark for Inkling when VRAM fits).
    use_dflash = False
    use_dspark = False
    drafter_bytes = 0
    if entry.companion_drafter is not None and not uses_offload:
        if entry.companion_drafter.role == "dflash_repo" and budget_bytes >= int(14 * _GIB):
            # Under PP>1 (Qwen4 Chimachima), DFlash2 runs on the last PP rank and taps layers
            # (20,24,28,32,36), which all live on rank 1 when PP==2 (layers 20..39) but split
            # across ranks when PP>=3. Under TP>1 (Dondon/public), DFlash2 runs on all ranks.
            is_pp_mode = entry.tier == "chimachima" and stages > 1
            if not (is_pp_mode and stages > 2):
                cand_df = int(0.65 * _GIB) if is_pp_mode else int(0.65 * _GIB) * stages
                cand_oh = int(1.8 * _GIB) * stages if effective_per_gpu <= 16 * _GIB else max(int(2.5 * _GIB), int(effective_per_gpu * 0.08)) * stages
                if budget_bytes - int(raw_weights * 1.05) - cand_oh - cand_df >= int(2.0 * _GIB):
                    use_dflash = True
                    drafter_bytes = cand_df
        elif entry.companion_drafter.role == "dspark" and budget_bytes >= int(10 * _GIB) and stages == 1:
            cand_ds = int(600 * _MIB) * stages
            cand_oh = int(1.8 * _GIB) * stages if effective_per_gpu <= 16 * _GIB else max(int(3.0 * _GIB), int(effective_per_gpu * 0.08)) * stages
            if budget_bytes - int(raw_weights * 1.08) - cand_oh - cand_ds >= int(2.0 * _GIB):
                use_dspark = True
                drafter_bytes = cand_ds

    # Match kaillm/cli.py:_auto_kv_cache_bytes overhead and weight padding so every recommended
    # context length is guaranteed to pass startup KV validation without OOM.
    if effective_per_gpu <= 10 * _GIB:
        overhead = int(1.1 * _GIB) * stages
    elif effective_per_gpu <= 12.5 * _GIB and entry.architecture == "qwen4exp":
        overhead = int(1.4 * _GIB) * stages
    elif effective_per_gpu <= 16 * _GIB:
        overhead = int(1.8 * _GIB) * stages
    elif entry.architecture == "qwen4exp" and use_dflash:
        overhead = max(int(2.5 * _GIB), int(effective_per_gpu * 0.08)) * stages
    else:
        overhead = max(int(3.0 * _GIB), int(effective_per_gpu * 0.08)) * stages

    if entry.architecture == "qwen4exp" and effective_per_gpu <= 12.5 * _GIB:
        weight_pad = 1.04
    elif entry.architecture == "qwen4exp" and use_dflash:
        weight_pad = 1.05
    else:
        weight_pad = 1.08
    weights_padded = int(raw_weights * weight_pad)

    if entry.architecture == "inkling2_loop" and use_dspark:
        base_bpt *= 1.65 / 1.35

    # Account for embedded MTP scratch only when MTP runs (not replaced by DFlash2).
    if entry.has_embedded_mtp and not use_dflash and entry.architecture == "qwen4exp":
        drafter_bytes += int(1.75 * _GIB) * stages
        base_bpt *= 11.0 / 10.0

    avail_kv = _align_down(budget_bytes - weights_padded - overhead - drafter_bytes, 64 * _MIB)
    if avail_kv < int(0.75 * _GIB):
        return FitEvaluation(
            entry=entry,
            fits=False,
            reason=f"Weights ({entry.vram_weight_bytes / _GIB:.1f} GiB) leave insufficient KV headroom on {total_per_gpu * stages / _GIB:.1f} GiB VRAM",
            target_context=0,
            kv_mode="auto",
            kv_bytes=0,
            vram_budget_bytes=budget_bytes,
            vram_used_bytes=weights_padded + overhead + drafter_bytes,
            vram_utilization=min(1.5, (weights_padded + overhead + drafter_bytes) / max(budget_bytes, 1)),
            est_kv_tokens=0,
            auto_consensus_n=1,
            use_dflash=use_dflash,
            use_dspark=use_dspark,
            uses_cpu_offload=uses_offload,
        )

    # Choose KV mode maximizing context up to desired_ctx (262k), preferring highest-precision KV that reaches it.
    # Public / custom general HF GGUFs stay on exact BF16/FP16 KV ("auto") by default because uncalibrated
    # fp8 KV (without per-head scaling factors) can degrade accuracy on arbitrary architectures.
    kv_candidates: list[tuple[str, float]] = [("auto", 1.0)]
    if entry.architecture == "qwen4exp":
        # Prefer BF16 if plenty of VRAM (>=11 GiB free for 262k+consensus), else k8v4, else tq4.
        kv_candidates = [("auto", 1.0), ("k8v4", _QWEN4_KV_FACTORS["k8v4"]), ("tq4", _QWEN4_KV_FACTORS["tq4"])]
    elif entry.tier != "public" and hw.compute_capability in ("8.9", "9.0", "10.0", "12.0"):
        kv_candidates = [("auto", 1.0), ("fp8", 0.54)]

    chosen_mode = "auto"
    chosen_factor = 1.0
    chosen_ctx = 0

    # First pass: find highest-precision KV mode that reaches desired_ctx (262k or native max)
    # with enough KV tokens for healthy serving (>= desired_ctx).
    for mode, factor in kv_candidates:
        eff_bpt = base_bpt * factor
        min_kv_need = _align_up(int(desired_ctx * eff_bpt) + fixed_kv, 64 * _MIB)
        # On Qwen4, require extra consensus headroom for bf16/k8v4 when tighter modes unlock multi-stream consensus.
        min_preferred = min_kv_need
        if entry.architecture == "qwen4exp" and mode == "auto":
            min_preferred = int(min_kv_need * 1.6)
        elif entry.architecture == "qwen4exp" and mode == "k8v4":
            min_preferred = int(min_kv_need * 1.15)
        if avail_kv >= min_preferred:
            chosen_mode = mode
            chosen_factor = factor
            chosen_ctx = desired_ctx
            break

    # Second pass: if none hit preferred headroom at desired_ctx, accept tight exact fit at desired_ctx,
    # otherwise pick the largest context below 262k using the most compact safe KV mode.
    if chosen_ctx == 0:
        for mode, factor in kv_candidates:
            eff_bpt = base_bpt * factor
            min_kv_need = _align_up(int(desired_ctx * eff_bpt) + fixed_kv, 64 * _MIB)
            if avail_kv >= min_kv_need:
                chosen_mode = mode
                chosen_factor = factor
                chosen_ctx = desired_ctx
                break

    if chosen_ctx == 0:
        # Use most compact KV mode to maximize context below 262k!
        chosen_mode, chosen_factor = kv_candidates[-1]
        eff_bpt = base_bpt * chosen_factor
        for ctx in _CONTEXT_LADDER:
            if ctx > desired_ctx:
                continue
            min_kv_need = _align_up(int(ctx * eff_bpt) + fixed_kv, 64 * _MIB)
            if avail_kv >= min_kv_need:
                chosen_ctx = ctx
                break

    min_allowed_ctx = 4_096 if uses_offload else 8_192
    if chosen_ctx < min_allowed_ctx:
        return FitEvaluation(
            entry=entry,
            fits=False,
            reason=f"Even compressed KV cannot reach {min_allowed_ctx} tokens on {total_per_gpu * stages / _GIB:.1f} GiB VRAM",
            target_context=chosen_ctx,
            kv_mode=chosen_mode,
            kv_bytes=avail_kv,
            vram_budget_bytes=budget_bytes,
            vram_used_bytes=weights_padded + overhead + drafter_bytes + avail_kv,
            vram_utilization=1.0,
            est_kv_tokens=0,
            auto_consensus_n=1,
            use_dflash=use_dflash,
            use_dspark=use_dspark,
            uses_cpu_offload=uses_offload,
        )

    eff_bpt = base_bpt * chosen_factor
    n_streams, est_kv_tok = _auto_consensus_n(
        avail_kv,
        eff_bpt,
        chosen_ctx,
        architecture=entry.architecture,
        fixed_kv_bytes=fixed_kv,
    )

    if entry.host_engram_bytes > 0 and hw.host_ram_gib is not None:
        engram_gib = entry.host_engram_bytes / float(_GIB)
        if hw.host_ram_gib < engram_gib * 1.1:
            warnings.append(
                f"Host Engram table is {engram_gib:.1f} GiB (available RAM: {hw.host_ram_gib:.1f} GiB); "
                "OS will page-cache from SSD."
            )

    if hw.disk_free_gib is not None:
        disk_need_gib = entry.disk_bytes / float(_GIB)
        if hw.disk_free_gib < disk_need_gib + 2.0:
            warnings.append(
                f"Model requires ~{disk_need_gib:.1f} GiB disk space (only {hw.disk_free_gib:.1f} GiB free)."
            )

    vram_used = weights_padded + overhead + drafter_bytes + avail_kv
    vram_util = min(1.0, vram_used / max(total_per_gpu * stages, 1))

    return FitEvaluation(
        entry=entry,
        fits=True,
        reason=None,
        target_context=chosen_ctx,
        kv_mode=chosen_mode,
        kv_bytes=avail_kv,
        vram_budget_bytes=total_per_gpu * stages,
        vram_used_bytes=vram_used,
        vram_utilization=round(vram_util, 4),
        est_kv_tokens=est_kv_tok,
        auto_consensus_n=n_streams,
        use_dflash=use_dflash,
        use_dspark=use_dspark,
        uses_cpu_offload=uses_offload,
        warnings=tuple(warnings),
    )


def _variant_rank_key(ev: FitEvaluation) -> tuple[int, int, int, int, int, int]:
    """Rank suitable variants within the SAME tier:
    1. Prefer full-VRAM models over CPU-RAM offloaded models whenever a full-VRAM fit exists.
    2. Prefer >=2-bit checkpoints (avoid downgrading to 1-bit Q1_0/IQ1 when a >=2-bit checkpoint fits >=64k).
    3. Reaches target 262k (or model's max native context) first.
    4. Highest achievable context below 262k if 262k cannot be reached.
    5. Largest GPU weight footprint (maximizes memory consumption & quality at that context).
    6. Higher-precision KV cache (bf16 > k8v4 > fp8 > tq4).
    """
    prefer_full_vram = 0 if ev.uses_cpu_offload else 1
    low_id = f"{ev.entry.id} {ev.entry.variant_label}".lower()
    is_1bit = any(tok in low_id for tok in ("q1_0", "iq1_", "iq1-"))
    prefer_non_1bit = 0 if is_1bit else (1 if ev.target_context >= 65_536 else 0)
    reaches_full = 1 if ev.target_context >= min(TARGET_CONTEXT_TOKENS, ev.entry.native_context_len) else 0
    kv_prec = {"auto": 3, "k8v4": 2, "fp8": 2, "tq4": 1}.get(ev.kv_mode, 0)
    return (prefer_full_vram, prefer_non_1bit, reaches_full, ev.target_context, ev.entry.vram_weight_bytes, kv_prec)


rank_fit_evaluation = _variant_rank_key


def recommend_models(
    hw: HardwareProfile,
    *,
    max_context_cap: int = TARGET_CONTEXT_TOKENS,
    include_all_variants: bool = False,
) -> list[FitEvaluation]:
    """Return GPU-matched model recommendations following strict promotion & VRAM-max rules.

    For each supported model family:
      1. Evaluate all catalog checkpoints on `hw`.
      2. Promote strictly: `chimachima` first -> `dondon` if no suitable `chimachima` -> `public`.
      3. Within the winning tier, select the variant maximizing VRAM usage at 262k context
         (or the highest achievable context below 262k).

    When `include_all_variants=True`, returns ALL fitting checkpoints across all tiers sorted
    by family display order, tier priority (chimachima -> dondon -> public), and VRAM-max rank.
    """
    by_family: dict[str, list[FitEvaluation]] = {}
    for entry in MODEL_CATALOG:
        ev = evaluate_checkpoint_fit(entry, hw, max_context_cap=max_context_cap)
        if not ev.fits:
            continue
        by_family.setdefault(entry.family_id, []).append(ev)

    family_order = {fid: idx for idx, fid in enumerate(FAMILY_DISPLAY_ORDER)}
    ordered_families = sorted(by_family.keys(), key=lambda fid: family_order.get(fid, 999))

    if include_all_variants:
        all_out: list[FitEvaluation] = []
        for fid in ordered_families:
            evs = by_family[fid]
            evs.sort(
                key=lambda e: (TIER_PRIORITY.get(e.entry.tier, 99), tuple(-x for x in _variant_rank_key(e)))
            )
            all_out.extend(evs)
        return all_out

    promoted: list[FitEvaluation] = []
    for fid in ordered_families:
        evs = by_family[fid]
        # Strict tier promotion: chimachima -> dondon -> public
        best_tier_prio = min(TIER_PRIORITY.get(e.entry.tier, 99) for e in evs)
        tier_evs = [e for e in evs if TIER_PRIORITY.get(e.entry.tier, 99) == best_tier_prio]
        winner = max(tier_evs, key=_variant_rank_key)
        promoted.append(winner)
    return promoted


def find_checkpoint_by_id(checkpoint_id: str) -> CheckpointEntry | None:
    needle = checkpoint_id.strip().lower()
    for entry in MODEL_CATALOG:
        if entry.id.lower() == needle:
            return entry
    return None


def gpu_match_badge(entry: CheckpointEntry, hw: HardwareProfile) -> str:
    """Human-readable label indicating whether the checkpoint is optimized for this GPU or nearest."""
    if hw.backend == "vulkan":
        return f"Vulkan GPU ({hw.gpu_name})"
    if hw.backend == "cpu":
        return "CPU mode (llama.cpp)"
    if hw.matched_gpu_profile in entry.optimized_gpus:
        if hw.exact_gpu_match:
            return f"Optimized for {hw.matched_gpu_profile}"
        return f"Nearest optimized: {hw.matched_gpu_profile}"
    if entry.optimized_gpus:
        return f"Compatible (nearest: {hw.matched_gpu_profile})"
    return "Compatible"
