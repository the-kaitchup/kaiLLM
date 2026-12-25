# SPDX-License-Identifier: Apache-2.0
"""Zero-VRAM host-mmap `exl3_ngram_trellis` (ng2..ng8) PLE / Engram table for EXL3-KFC.

EXL3-KFC checkpoints (e.g. `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-*`) store Qwen4's
20.80 GB per-layer n-gram embedding table in a side file `ngram_embedding.safetensors`
with header metadata `format = "exl3_ngram_trellis"`:
  - `...ngram_embedding.shard_{0..S-1}.trellis`: int16 `[shard_rows, 1 + (row_dim/16)*K]`
  - `...ngram_embedding.head_bias`: fp16 `[n_heads, row_dim]`
  - `...ngram_embedding.head_offsets`: int64 `[n_heads]`
  - `...ngram_embedding.head_vocab_sizes`: int64 `[n_heads]`
  - `...ngram_embedding.layer_multipliers`: int64 `[ngram_size]`

Each row is stored as:
  - word 0 (2 bytes): FP16 row scale `d`
  - remaining `(row_dim / 16) * K` int16 words: `row_dim` LSB-first K-bit chunks
  - element `i` decodes `mul1(state_i) * d` (+ `head_bias[head, i]`) where `state_i`
    is the 16-bit tail-biting sliding window ending at chunk `i` (matching
    `buun-llama-cpp`'s `dequantize_row_exl3n_dim` bit-for-bit).

This module maps the raw `.trellis` bytes directly on the host with 0 MiB VRAM,
gathers only the `n_heads * T` active rows per step, and plugs directly into
`Qwen4GGUFHostNGramEmbedding` (`qwen4/engram.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import mmap
import os
from pathlib import Path
import struct
import sys
import time
import warnings
import weakref

import numpy as np
import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)


# Exact EXL3 `mul1` byte-sum LUT (index 0..1020 -> fp16-rounded value in float32).
# Matches `exl3_decode_h_t<2>` in `exl3_cuda.cu` and `ggml_exl3_mul1_lut()` in buun-llama-cpp.
def _build_mul1_lut_f32() -> np.ndarray:
    k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    bsums = np.arange(1021, dtype=np.float64)
    vals_f16 = ((1024.0 + bsums) * k_inv + k_bias).astype(np.float16)
    return vals_f16.astype(np.float32)


_MUL1_LUT_NP = _build_mul1_lut_f32()
_MUL1_LUT_TORCH_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_mul1_lut_torch(device: torch.device) -> torch.Tensor:
    lut = _MUL1_LUT_TORCH_CACHE.get(device)
    if lut is None:
        lut = torch.from_numpy(_MUL1_LUT_NP.copy()).to(device=device)
        _MUL1_LUT_TORCH_CACHE[device] = lut
    return lut


def dequantize_exl3_ngram_rows(
    packed: torch.Tensor,
    k_bits: int,
    row_dim: int,
    dtype: torch.dtype,
    *,
    head_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact vectorized dequantization of `[N, row_bytes]` `exl3_ngram_trellis` rows.

    If `head_bias` (`[n_heads, row_dim]`) is provided and `N` is a multiple of `n_heads`,
    adds `head_bias[row_idx % n_heads]` in float32 before casting to `dtype`.
    """
    n_rows = int(packed.shape[0])
    if n_rows == 0:
        return packed.new_empty((0, row_dim), dtype=dtype)
    expected_bytes = 2 * (1 + (row_dim // 16) * k_bits)
    if int(packed.shape[1]) != expected_bytes:
        raise ValueError(
            f"EXL3 ngram row width mismatch: expected {expected_bytes} bytes "
            f"(K={k_bits}, row_dim={row_dim}), got {packed.shape[1]}"
        )
    if k_bits < 2 or k_bits > 8:
        raise ValueError(f"Unsupported EXL3 ngram bit width K={k_bits} (expected 2..8)")

    dev = packed.device
    raw = packed.contiguous()
    scale = raw[:, :2].contiguous().view(torch.float16).to(torch.float32)  # [N, 1]
    lut = _get_mul1_lut_torch(dev)

    if k_bits == 8:
        cur = raw[:, 2:]  # [N, row_dim] uint8
        prev = torch.roll(cur, shifts=1, dims=-1)
        state = cur.to(torch.int64) | (prev.to(torch.int64) << 8)
    else:
        # General K in 2..7: extract `row_dim` LSB-first K-bit chunks from int16 words,
        # then assemble 16-bit tail-biting sliding window state_i = concat(c_{i-p}..c_i).
        words = raw[:, 2:].contiguous().view(torch.uint16).to(torch.int64)  # [N, W]
        pos = torch.arange(row_dim, device=dev, dtype=torch.int64)
        bit_pos = pos * k_bits
        w_idx = bit_pos >> 4
        shift = bit_pos & 15
        mask = (1 << k_bits) - 1
        lo = words[:, w_idx] >> shift
        hi_idx = torch.clamp(w_idx + 1, max=words.shape[1] - 1)
        hi = torch.where(
            (shift + k_bits) > 16,
            words[:, hi_idx] << (16 - shift),
            torch.zeros_like(lo),
        )
        chunks = (lo | hi) & mask  # [N, row_dim]
        pre_chunks = (15 + k_bits - 1) // k_bits
        # Assemble 16-bit state_i = sum_{j=0..pre_chunks} chunks[(i - j) % row_dim] << (j * K), masked to 16 bits.
        state = torch.zeros((n_rows, row_dim), dtype=torch.int64, device=dev)
        for j in range(pre_chunks + 1):
            shifted_chunks = torch.roll(chunks, shifts=j, dims=-1) if j > 0 else chunks
            state = state | (shifted_chunks << (j * k_bits))
        state = state & 0xFFFF

    x = (state * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    out = lut[bsum] * scale  # [N, row_dim] float32

    if head_bias is not None:
        n_heads = int(head_bias.shape[0])
        if n_rows % n_heads == 0:
            hb = head_bias if head_bias.device == dev else head_bias.to(device=dev)
            if hb.dtype != torch.float32:
                hb = hb.to(torch.float32)
            out = (out.view(n_rows // n_heads, n_heads, row_dim) + hb.unsqueeze(0)).reshape(n_rows, row_dim)

    return out.to(dtype)


@dataclass(frozen=True)
class EXL3NGramShardInfo:
    offset: int
    nbytes: int
    rows: int


@dataclass(frozen=True)
class EXL3NGramSpec:
    path: str
    k_bits: int
    row_dim: int
    total_rows: int
    row_bytes: int
    shards: tuple[EXL3NGramShardInfo, ...]
    contiguous_offset: int | None
    contiguous_nbytes: int | None
    head_bias_key: str | None
    head_offsets_key: str | None
    head_vocab_sizes_key: str | None
    layer_multipliers_key: str | None


def _read_sf_header_with_data_start(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def scan_exl3_ngram_file(model_dir: str | Path) -> EXL3NGramSpec | None:
    """Detect and parse an `exl3_ngram_trellis` side file (e.g. `ngram_embedding.safetensors`)."""
    root = Path(model_dir)
    if not root.is_dir():
        return None
    candidates: list[Path] = []
    primary = root / "ngram_embedding.safetensors"
    if primary.is_file():
        candidates.append(primary)
    for p in sorted(root.glob("*ngram*.safetensors")):
        if p.is_file() and p not in candidates:
            candidates.append(p)
    if not candidates:
        return None

    for sf_path in candidates:
        try:
            hdr, data_start = _read_sf_header_with_data_start(sf_path)
        except (OSError, ValueError):
            continue
        meta = hdr.get("__metadata__") or {}
        shard_entries: list[tuple[int, str, dict]] = []
        head_bias_key = None
        head_offsets_key = None
        head_vocab_sizes_key = None
        layer_multipliers_key = None
        for key, info in hdr.items():
            if key == "__metadata__" or not isinstance(info, dict):
                continue
            if ".ngram_embedding.shard_" in key and key.endswith(".trellis"):
                tail = key.split(".ngram_embedding.shard_", 1)[1]
                idx_str = tail[: -len(".trellis")]
                if idx_str.isdigit():
                    shard_entries.append((int(idx_str), key, info))
            elif key.endswith(".ngram_embedding.head_bias"):
                head_bias_key = key
            elif key.endswith(".ngram_embedding.head_offsets") or key.endswith(".ngram_heads_offsets"):
                head_offsets_key = key
            elif key.endswith(".ngram_embedding.head_vocab_sizes") or key.endswith(".ngram_heads_vocab_sizes"):
                head_vocab_sizes_key = key
            elif key.endswith(".layer_multipliers"):
                layer_multipliers_key = key

        if not shard_entries:
            continue
        shard_entries.sort(key=lambda item: item[0])

        # Determine row_dim from metadata or head_bias.shape[1]
        row_dim = int(meta.get("row_dim") or 0)
        if row_dim <= 0 and head_bias_key is not None:
            b_shape = hdr[head_bias_key].get("shape") or []
            if len(b_shape) == 2:
                row_dim = int(b_shape[1])
        if row_dim <= 0:
            row_dim = 128
        if row_dim % 16 != 0:
            raise ValueError(f"Unsupported exl3_ngram_trellis row_dim={row_dim} in {sf_path}")

        first_shape = shard_entries[0][2].get("shape") or []
        if len(first_shape) != 2:
            raise ValueError(f"Invalid exl3_ngram_trellis shard shape {first_shape} in {sf_path}")
        words = int(first_shape[1])
        step = row_dim // 16
        k_bits = (words - 1) // step
        if k_bits < 2 or k_bits > 8 or 1 + step * k_bits != words:
            raise ValueError(
                f"Invalid exl3_ngram_trellis row width words={words} for row_dim={row_dim} in {sf_path}"
            )
        row_bytes = words * 2

        shards: list[EXL3NGramShardInfo] = []
        total_rows = 0
        for idx, _, info in shard_entries:
            sh = info.get("shape") or []
            offs = info.get("data_offsets") or []
            if len(sh) != 2 or int(sh[1]) != words or len(offs) != 2:
                raise ValueError(f"Inconsistent exl3_ngram_trellis shard_{idx} in {sf_path}")
            s_rows = int(sh[0])
            s_off = data_start + int(offs[0])
            s_bytes = int(offs[1]) - int(offs[0])
            if s_bytes != s_rows * row_bytes:
                raise ValueError(
                    f"Byte size mismatch in shard_{idx}: {s_bytes} != {s_rows} * {row_bytes}"
                )
            shards.append(EXL3NGramShardInfo(offset=s_off, nbytes=s_bytes, rows=s_rows))
            total_rows += s_rows

        is_contiguous = all(
            shards[i].offset == shards[i - 1].offset + shards[i - 1].nbytes
            for i in range(1, len(shards))
        )
        contig_off = shards[0].offset if is_contiguous else None
        contig_bytes = sum(s.nbytes for s in shards) if is_contiguous else None

        return EXL3NGramSpec(
            path=str(sf_path),
            k_bits=k_bits,
            row_dim=row_dim,
            total_rows=total_rows,
            row_bytes=row_bytes,
            shards=tuple(shards),
            contiguous_offset=contig_off,
            contiguous_nbytes=contig_bytes,
            head_bias_key=head_bias_key,
            head_offsets_key=head_offsets_key,
            head_vocab_sizes_key=head_vocab_sizes_key,
            layer_multipliers_key=layer_multipliers_key,
        )
    return None


def load_exl3_ngram_aux_tensors(spec: EXL3NGramSpec) -> dict[str, torch.Tensor]:
    """Load small auxiliary tensors (`head_bias`, `head_offsets`, `head_vocab_sizes`, `layer_multipliers`)."""
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    with safe_open(spec.path, framework="pt", device="cpu") as fh:
        if spec.head_bias_key:
            out["head_bias"] = fh.get_tensor(spec.head_bias_key).to(torch.float32).contiguous()
        if spec.head_offsets_key:
            out["head_offsets"] = fh.get_tensor(spec.head_offsets_key).to(torch.long).contiguous()
        if spec.head_vocab_sizes_key:
            out["head_vocab_sizes"] = fh.get_tensor(spec.head_vocab_sizes_key).to(torch.long).contiguous()
        if spec.layer_multipliers_key:
            out["layer_multipliers"] = fh.get_tensor(spec.layer_multipliers_key).to(torch.long).contiguous()
    return out


class EXL3HostEngramTable:
    """Zero-VRAM host-mmap storage for `exl3_ngram_trellis` (`ng2..ng8`) PLE tables.

    Duck-types `Qwen4HostEngramTable` (`qwen4/engram.py`) so `Qwen4GGUFHostNGramEmbedding`
    supports both GGUF and EXL3-KFC PLE tables with identical UVA / demand-paged paths.
    """

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

    def __init__(
        self,
        spec: EXL3NGramSpec,
        *,
        head_bias: torch.Tensor | None = None,
    ) -> None:
        self.spec = spec
        self.path = spec.path
        self.k_bits = int(spec.k_bits)
        self.rows = int(spec.total_rows)
        self.dim = int(spec.row_dim)
        self.row_bytes = int(spec.row_bytes)
        self.nbytes = self.rows * self.row_bytes
        self.type = f"EXL3N{self.dim}_{self.k_bits}"
        self.head_bias_cpu = head_bias.to(dtype=torch.float32, device="cpu").contiguous() if head_bias is not None else None
        self._head_bias_by_dev: dict[torch.device, torch.Tensor] = {}

        self._mmap_single: np.memmap | None = None
        self.packed: torch.Tensor | None = None
        self._shard_mmaps: list[np.memmap] = []
        self._shard_tensors: list[torch.Tensor] = []
        self._shard_starts: np.ndarray = np.zeros(len(spec.shards), dtype=np.int64)
        self._shard_rows_uniform: int | None = None

        if spec.contiguous_offset is not None and spec.contiguous_nbytes is not None:
            raw = np.memmap(
                self.path,
                dtype=np.uint8,
                mode="r",
                offset=spec.contiguous_offset,
                shape=(spec.contiguous_nbytes,),
            )
            self._mmap_single = raw
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.packed = torch.from_numpy(raw).view(self.rows, self.row_bytes)
        else:
            pos = 0
            for idx, s in enumerate(spec.shards):
                self._shard_starts[idx] = pos
                mm = np.memmap(
                    self.path,
                    dtype=np.uint8,
                    mode="r",
                    offset=s.offset,
                    shape=(s.nbytes,),
                )
                self._shard_mmaps.append(mm)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self._shard_tensors.append(torch.from_numpy(mm).view(s.rows, self.row_bytes))
                pos += s.rows
            # Fast O(1) division indexing when all non-final shards share identical row count.
            if len(spec.shards) >= 2:
                r0 = spec.shards[0].rows
                if all(s.rows == r0 for s in spec.shards[:-1]) and spec.shards[-1].rows <= r0:
                    self._shard_rows_uniform = r0

        self._uva_packed: torch.Tensor | None = None
        self._pinned_backing: torch.Tensor | None = None
        self._finalizer = None

    @property
    def has_uva(self) -> bool:
        return self._uva_packed is not None

    def _get_head_bias(self, device: torch.device) -> torch.Tensor | None:
        if self.head_bias_cpu is None:
            return None
        if device.type == "cpu":
            return self.head_bias_cpu
        hb = self._head_bias_by_dev.get(device)
        if hb is None:
            hb = self.head_bias_cpu.to(device=device)
            self._head_bias_by_dev[device] = hb
        return hb

    def gather_packed_cpu(
        self,
        flat_ids_cpu: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather `[N, row_bytes]` packed uint8 rows on CPU from contiguous or sharded mmap."""
        n = int(flat_ids_cpu.numel())
        if self.packed is not None:
            if out is not None:
                torch.index_select(self.packed, 0, flat_ids_cpu, out=out)
                return out
            return self.packed.index_select(0, flat_ids_cpu)

        dst = out if out is not None else torch.empty((n, self.row_bytes), dtype=torch.uint8)
        if n == 0:
            return dst
        ids_np = flat_ids_cpu.numpy()
        if self._shard_rows_uniform is not None:
            s_ids = ids_np // self._shard_rows_uniform
            local = ids_np - s_ids * self._shard_rows_uniform
        else:
            s_ids = np.searchsorted(self._shard_starts, ids_np, side="right") - 1
            local = ids_np - self._shard_starts[s_ids]
        dst_np = dst.numpy()
        for s_idx in np.unique(s_ids):
            mask = s_ids == s_idx
            shard_arr = self._shard_mmaps[int(s_idx)].reshape(-1, self.row_bytes)
            dst_np[mask] = shard_arr[local[mask]]
        return dst

    def dequantize_packed_rows(
        self,
        packed_rows: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        hb = self._get_head_bias(packed_rows.device)
        return dequantize_exl3_ngram_rows(
            packed_rows,
            self.k_bits,
            self.dim,
            dtype,
            head_bias=hb,
        )

    def maybe_register_uva(self, device: torch.device | None = None) -> bool:
        """Register contiguous/loaded packed bytes for CUDA UVA if policy & host RAM allow."""
        if self._uva_packed is not None:
            return True
        if device is not None and torch.device(device).type != "cuda":
            return False
        if not torch.cuda.is_available():
            return False
        from ..qwen4.engram import (
            _clear_cuda_last_error,
            _is_pin_memory_available,
            effective_host_mem_bytes,
        )

        if not _is_pin_memory_available():
            return False
        policy = os.environ.get("KAILLM_QWEN4_ENGRAM_PIN", "auto").strip().lower()
        if policy in ("0", "false", "no", "off"):
            print(
                f"kaiLLM exl3 engram: demand-paged CPU mmap {self.type} table "
                f"({self.rows}x{self.dim}, {self.nbytes / (1 << 30):.2f} GiB disk, "
                f"0 MiB VRAM, 0 MiB pinned RAM; KAILLM_QWEN4_ENGRAM_PIN={policy})",
                file=sys.stderr,
                flush=True,
            )
            return False
        if policy == "auto":
            _, avail = effective_host_mem_bytes()
            total_vram = 0
            try:
                _, total_vram = torch.cuda.mem_get_info(device)
            except Exception:
                pass
            headroom = (24 if 0 < total_vram < 10 * (1 << 30) else 6) * (1 << 30)
            if avail is not None and avail < self.nbytes + headroom:
                print(
                    f"kaiLLM exl3 engram: MemAvailable={avail / (1 << 30):.1f} GiB < "
                    f"table {self.nbytes / (1 << 30):.1f} GiB + {headroom // (1 << 30)} GiB; "
                    f"using demand-paged CPU mmap (0 MiB VRAM, 0 MiB pinned RAM)",
                    file=sys.stderr,
                    flush=True,
                )
                return False

        try:
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        except ImportError:
            return False

        # Try zero-copy mmap registration first when shards are contiguous on disk.
        reg_exc: Exception | None = None
        if self.packed is not None:
            try:
                address = self.packed.data_ptr()
                aligned = address - (address % mmap.PAGESIZE)
                length = (
                    (address + self.packed.nbytes - aligned + mmap.PAGESIZE - 1)
                    // mmap.PAGESIZE
                ) * mmap.PAGESIZE
                api = torch.cuda.cudart()
                ret = api.cudaHostRegister(aligned, length, 2 | 8)
                ret_code = ret.value if hasattr(ret, "value") else int(ret)
                if ret_code != 0:
                    _clear_cuda_last_error(api)
                    raise RuntimeError(f"cudaHostRegister({length} bytes) failed with {ret}")
                try:
                    if not self.packed.is_pinned():
                        raise RuntimeError("CUDA did not mark mapped EXL3 Engram pages as pinned")
                    uva = get_accelerator_view_from_cpu_tensor(self.packed)
                except Exception:
                    try:
                        api.cudaHostUnregister(aligned)
                    finally:
                        _clear_cuda_last_error(api)
                    raise
                self._uva_packed = uva
                finalizer = weakref.finalize(self, self._unregister, api, aligned, self.packed)
                finalizer.atexit = False
                self._finalizer = finalizer
                print(
                    f"kaiLLM exl3 engram: UVA-pinned {self.type} table "
                    f"({self.rows}x{self.dim}, {self.nbytes / (1 << 30):.2f} GiB host, 0 MiB VRAM)",
                    file=sys.stderr,
                    flush=True,
                )
                return True
            except Exception as exc:
                _clear_cuda_last_error()
                reg_exc = exc

        # Fallback: stream shard bytes into anonymous pinned host RAM + CUDA UVA.
        try:
            return self._load_pinned_uva(get_accelerator_view_from_cpu_tensor, reg_exc=reg_exc)
        except Exception as pin_exc:
            _clear_cuda_last_error()
            if policy in ("1", "true", "yes", "on"):
                raise RuntimeError(
                    f"EXL3 Engram UVA failed ({reg_exc}); pinned fallback failed ({pin_exc})"
                ) from pin_exc
            print(
                f"kaiLLM exl3 engram: UVA pin unavailable ({pin_exc}); falling back to demand-paged CPU mmap",
                file=sys.stderr,
                flush=True,
            )
            return False

    def _load_pinned_uva(self, get_uva_view, reg_exc: Exception | None = None) -> bool:
        from ..qwen4.engram import _clear_cuda_last_error

        t0 = time.monotonic()
        if self.nbytes >= (1 << 30):
            reason = f" ({reg_exc})" if reg_exc is not None else ""
            print(
                f"kaiLLM exl3 engram: loading {self.nbytes / (1 << 30):.2f} GiB {self.type} "
                f"table into UVA pinned host RAM{reason}...",
                file=sys.stderr,
                flush=True,
            )
        buf: torch.Tensor | None = None
        pinned_view: torch.Tensor | None = None
        try:
            buf = torch.empty(self.nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            chunk_bytes = 128 * (1 << 20)
            view = memoryview(buf.numpy())
            dst_pos = 0
            with open(self.path, "rb", buffering=0) as f:
                fd = f.fileno()
                for s in self.spec.shards:
                    f.seek(s.offset)
                    rem = s.nbytes
                    src_off = s.offset
                    while rem > 0:
                        take = min(rem, chunk_bytes)
                        n = f.readinto(view[dst_pos : dst_pos + take])
                        if not n:
                            raise EOFError(
                                f"Short read on EXL3 Engram table {self.path}: {dst_pos}/{self.nbytes}"
                            )
                        if hasattr(os, "posix_fadvise"):
                            try:
                                os.posix_fadvise(fd, src_off, n, os.POSIX_FADV_DONTNEED)
                            except OSError:
                                pass
                        dst_pos += n
                        src_off += n
                        rem -= n
            pinned_view = buf.view(self.rows, self.row_bytes)
            uva = get_uva_view(pinned_view)
        except Exception:
            _clear_cuda_last_error()
            del pinned_view
            del buf
            raise
        self._pinned_backing = pinned_view
        self.packed = pinned_view
        self._mmap_single = None
        self._shard_mmaps.clear()
        self._shard_tensors.clear()
        self._uva_packed = uva
        elapsed = time.monotonic() - t0
        print(
            f"kaiLLM exl3 engram: UVA-pinned {self.type} table in pinned host RAM "
            f"({self.rows}x{self.dim}, {self.nbytes / (1 << 30):.2f} GiB host, "
            f"0 MiB VRAM, loaded in {elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        return True

    @staticmethod
    def _unregister(api, aligned: int, backing) -> None:
        from ..qwen4.engram import _clear_cuda_last_error

        del backing
        try:
            ret = api.cudaHostUnregister(aligned)
            ret_code = (
                ret.value
                if hasattr(ret, "value")
                else (int(ret) if ret is not None else 0)
            )
            if ret_code != 0:
                _clear_cuda_last_error(api)
        except Exception:
            _clear_cuda_last_error(api)

    def gather(
        self,
        ids: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Gather & dequantize arbitrary-shaped `ids` -> `(*ids.shape, dim)` in `dtype`."""
        from ..qwen4.engram import _is_pin_memory_available

        target_device = ids.device if device is None else torch.device(device)
        out_shape = (*ids.shape, self.dim)
        if ids.numel() == 0:
            return torch.empty(out_shape, dtype=dtype, device=target_device)

        flat_ids = ids.reshape(-1)
        if self._uva_packed is not None and ids.is_cuda and target_device.type == "cuda":
            picked = self._uva_packed.index_select(0, flat_ids.to(torch.long))
            out = self.dequantize_packed_rows(picked, dtype)
            return out.reshape(out_shape)

        picked_cpu = self.gather_packed_cpu(flat_ids.to(device="cpu", dtype=torch.long))
        if target_device.type == "cuda":
            if _is_pin_memory_available():
                picked_dev = picked_cpu.pin_memory().to(target_device, non_blocking=True)
            else:
                picked_dev = picked_cpu.to(target_device)
            out = self.dequantize_packed_rows(picked_dev, dtype)
        else:
            out = self.dequantize_packed_rows(picked_cpu, dtype).to(target_device)
        return out.reshape(out_shape)
