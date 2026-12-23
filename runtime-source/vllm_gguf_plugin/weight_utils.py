# SPDX-License-Identifier: Apache-2.0

import ctypes
import glob
import itertools
import logging
import mmap
import os
import sys
from collections.abc import Generator
from pathlib import Path

import gguf
import numpy as np
import torch
from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)
SCALAR_GGUF_TYPES = frozenset(("F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64"))
_LIBC_MADVISE = None


def _find_memmap_mmap(obj) -> tuple[object | None, np.ndarray | None]:
    """Walk numpy `.base` chain to locate the underlying `mmap.mmap` and root memmap array."""
    cur = obj
    seen: set[int] = set()
    root_arr = None
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, np.ndarray):
            root_arr = cur
        mm = getattr(cur, "_mmap", None)
        if mm is not None:
            return mm, root_arr
        cur = getattr(cur, "base", None)
    return None, root_arr


def _evict_gguf_reader_pages(reader, path: str | Path | None = None) -> bool:
    """Unmap read-once GGUF memmap PTEs (`MADV_DONTNEED`) and drop OS page cache.

    In cgroup-limited 0B-swap containers (e.g. 21.19 GiB GTX 1660 Super), `posix_fadvise`
    alone cannot evict file pages still mapped into a `np.memmap` VMA. Combining
    `madvise(MADV_DONTNEED)` with `posix_fadvise(POSIX_FADV_DONTNEED)` immediately
    reclaims read-once shard pages during CPU-offloaded weight loading.
    """
    global _LIBC_MADVISE
    evicted = False
    data_obj = getattr(reader, "data", reader)
    mm, root_arr = _find_memmap_mmap(data_obj)
    if mm is not None:
        madv_dontneed = getattr(mmap, "MADV_DONTNEED", 4)
        if hasattr(mm, "madvise"):
            try:
                mm.madvise(madv_dontneed)
                evicted = True
            except OSError:
                pass
        if not evicted and root_arr is not None and sys.platform != "win32":
            try:
                if _LIBC_MADVISE is None:
                    libc = ctypes.CDLL("libc.so.6")
                    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    libc.madvise.restype = ctypes.c_int
                    _LIBC_MADVISE = libc.madvise
                addr = int(root_arr.ctypes.data)
                page = mmap.PAGESIZE
                aligned = addr - (addr % page)
                length = int(root_arr.nbytes) + (addr - aligned)
                if _LIBC_MADVISE(aligned, length, 4) == 0:
                    evicted = True
            except Exception:
                pass
    if path is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            fd = os.open(str(path), os.O_RDONLY)
        except OSError:
            fd = -1
        if fd >= 0:
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                evicted = True
            except OSError:
                pass
            finally:
                os.close(fd)
    return evicted


def download_gguf(
    repo_id: str,
    quant_type: str,
    cache_dir: str | None = None,
    revision: str | None = None,
    ignore_patterns: str | list[str] | None = None,
) -> str:
    prefix_list = ["*.", "*-"]
    suffix_list = ["-*", ""]
    allow_patterns = [
        f"{prefix}{qt}{suffix}.gguf"
        for qt in (quant_type.upper(), quant_type.lower())
        for prefix, suffix in itertools.product(prefix_list, suffix_list)
    ]

    folder = snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        allow_patterns=allow_patterns,
        revision=revision,
        ignore_patterns=ignore_patterns,
    )

    local_files: list[str] = []
    for pattern in allow_patterns:
        local_files.extend(glob.glob(os.path.join(folder, pattern)))

    if not local_files:
        raise ValueError(
            f"Downloaded GGUF files not found in {folder} for quant_type {quant_type}"
        )

    local_files.sort(key=lambda x: (x.count("-"), x))
    return local_files[0]


def resolve_local_gguf(local_dir: str, quant_type: str) -> str:
    """Find a GGUF file matching *quant_type* in a local directory."""
    import glob as glob_mod

    patterns = [
        f"*-{quant_type}.gguf",
        f"*-{quant_type}-*.gguf",
    ]
    matches: list[str] = []
    for pat in patterns:
        matches.extend(glob_mod.glob(os.path.join(local_dir, pat)))
    if not matches:
        raise ValueError(
            f"No GGUF file matching quant_type '{quant_type}' found in {local_dir}"
        )
    matches.sort(key=lambda x: (x.count("-"), x))
    return matches[0]


def _fast_yaqa_manifest_names(metadata: dict) -> set[str]:
    """Extract YAQA tensor names directly from header metadata without constructing GGUFReader."""
    import json as _json

    raw = metadata.get("yaqa.manifest")
    if not isinstance(raw, str) or not raw:
        return set()
    try:
        profile = _json.loads(raw)
        if isinstance(profile, dict) and isinstance(profile.get("tensors"), dict):
            return set(profile["tensors"].keys())
    except ValueError:
        pass
    return set()


def get_gguf_extra_tensor_names(
    gguf_file: str | Path, gguf_to_hf_name_map: dict[str, str]
) -> list[str]:
    from .qwen4_metadata import read_gguf_header_fast

    md, tensors, _ = read_gguf_header_fast(gguf_file, include_tokenizer_arrays=False)
    expected_gguf_keys = set(gguf_to_hf_name_map.keys())
    exact_gguf_keys = {t["name"] for t in tensors}
    exact_gguf_keys.update(_fast_yaqa_manifest_names(md))
    extra_keys = expected_gguf_keys - exact_gguf_keys
    return [gguf_to_hf_name_map[key] for key in extra_keys]


def get_gguf_weight_type_map(
    gguf_file: str | Path, gguf_to_hf_name_map: dict[str, str]
) -> dict[str, str]:
    from .qwen4_metadata import read_gguf_header_fast

    md, tensors, _ = read_gguf_header_fast(gguf_file, include_tokenizer_arrays=False)
    result = {
        gguf_to_hf_name_map[t["name"]]: t["tensor_type"].name
        for t in tensors
        if t["name"] in gguf_to_hf_name_map
    }
    for name in _fast_yaqa_manifest_names(md):
        if name in gguf_to_hf_name_map:
            result[gguf_to_hf_name_map[name]] = "YAQA"
    return result


def gguf_tensor_views(tensors, row_splits=None, *, row_concats=None, col_splits=None):
    """Expose virtual split/concatenated views of GGUF 2D matrices."""
    if not row_splits and not row_concats and not col_splits:
        yield from tensors
        return
    concat_sources: dict[str, str] = {}
    if row_concats:
        for target, sources in row_concats.items():
            for src in sources:
                if src in concat_sources:
                    raise ValueError(f"GGUF tensor {src} listed in multiple row_concats")
                concat_sources[src] = target
    concat_buckets: dict[str, dict[str, object]] = {}

    for tensor in tensors:
        if row_splits and tensor.name in row_splits:
            splits = row_splits[tensor.name]
            if (len(tensor.shape) != 2 or tensor.data.ndim != 2
                    or int(tensor.shape[1]) != tensor.data.shape[0]
                    or any(rows <= 0 for _, rows in splits)
                    or sum(rows for _, rows in splits) != tensor.data.shape[0]):
                raise ValueError(f"Invalid GGUF row split for {tensor.name}: {tuple(tensor.shape)}")
            start = 0
            for name, rows in splits:
                shape = tensor.shape.copy()
                shape[1] = rows
                data = tensor.data[start:start + rows]
                yield tensor._replace(name=name, shape=shape, data=data, n_bytes=data.nbytes,
                                      n_elements=int(shape[0]) * rows,
                                      data_offset=tensor.data_offset + start * tensor.data.strides[0])
                start += rows
            continue

        if col_splits and tensor.name in col_splits:
            splits = col_splits[tensor.name]
            in_cols = int(tensor.shape[0])
            if (len(tensor.shape) != 2 or tensor.data.ndim != 2
                    or any(cols <= 0 for _, cols in splits)
                    or sum(cols for _, cols in splits) != in_cols):
                raise ValueError(f"Invalid GGUF col split for {tensor.name}: {tuple(tensor.shape)}")
            qtype = tensor.tensor_type
            if qtype.name in SCALAR_GGUF_TYPES:
                elem_scale = 2 if qtype.name == "BF16" and tensor.data.dtype == np.uint8 else 1
                col_pos = 0
                for name, cols in splits:
                    shape = tensor.shape.copy()
                    shape[0] = cols
                    data = np.ascontiguousarray(
                        tensor.data[:, col_pos * elem_scale : (col_pos + cols) * elem_scale]
                    )
                    yield tensor._replace(name=name, shape=shape, data=data, n_bytes=data.nbytes,
                                          n_elements=cols * int(shape[1]))
                    col_pos += cols
            else:
                block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
                if any(cols % block_size != 0 for _, cols in splits):
                    raise ValueError(
                        f"GGUF col split for {tensor.name} ({qtype.name}) must align to block_size={block_size}"
                    )
                byte_pos = 0
                for name, cols in splits:
                    n_bytes_row = (cols // block_size) * type_size
                    shape = tensor.shape.copy()
                    shape[0] = cols
                    data = np.ascontiguousarray(tensor.data[:, byte_pos : byte_pos + n_bytes_row])
                    yield tensor._replace(name=name, shape=shape, data=data, n_bytes=data.nbytes,
                                          n_elements=cols * int(shape[1]))
                    byte_pos += n_bytes_row
            continue

        if tensor.name in concat_sources:
            target = concat_sources[tensor.name]
            bucket = concat_buckets.setdefault(target, {})
            bucket[tensor.name] = tensor
            ordered = row_concats[target]
            if len(bucket) == len(ordered):
                parts = [bucket[src] for src in ordered]
                first = parts[0]
                if any(p.tensor_type != first.tensor_type for p in parts):
                    raise ValueError(f"Mixed GGUF dtypes in row_concats for {target}")
                if any(len(p.shape) != 2 or int(p.shape[0]) != int(first.shape[0]) for p in parts):
                    raise ValueError(f"Mismatched input width in row_concats for {target}")
                data = np.ascontiguousarray(np.concatenate([p.data for p in parts], axis=0))
                total_rows = sum(int(p.shape[1]) for p in parts)
                shape = first.shape.copy()
                shape[1] = total_rows
                yield first._replace(
                    name=target,
                    shape=shape,
                    data=data,
                    n_bytes=data.nbytes,
                    n_elements=int(shape[0]) * total_rows,
                )
            continue

        yield tensor


def gguf_quant_weights_iterator(
    gguf_file: str | Path, gguf_to_hf_name_map: dict[str, str] | None
) -> Generator[tuple[str, torch.Tensor], None, None]:
    yield from gguf_quant_weights_iterator_multi([gguf_file], gguf_to_hf_name_map)


_FAST_SCALAR_NP_DTYPES = {
    gguf.GGMLQuantizationType.F16: np.float16,
    gguf.GGMLQuantizationType.F32: np.float32,
    gguf.GGMLQuantizationType.F64: np.float64,
    gguf.GGMLQuantizationType.I8: np.int8,
    gguf.GGMLQuantizationType.I16: np.int16,
    gguf.GGMLQuantizationType.I32: np.int32,
    gguf.GGMLQuantizationType.I64: np.int64,
}


def _fast_open_gguf_tensors(gguf_file: str | Path):
    """Build ReaderTensor views via fast header scan + single memmap (avoids slow vocab parsing)."""
    from .qwen4_metadata import read_gguf_header_fast

    _, entries, _ = read_gguf_header_fast(gguf_file, include_tokenizer_arrays=False)
    mm = np.memmap(str(gguf_file), mode="r")
    tensors: list[gguf.ReaderTensor] = []
    for ent in entries:
        qtype = ent["tensor_type"]
        dims_tuple = ent["shape"]
        dims_arr = np.array(dims_tuple, dtype=np.uint64)
        n_elems = 1
        for d in dims_tuple:
            n_elems *= int(d)
        np_dims = tuple(reversed(dims_tuple))
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        n_bytes = n_elems * type_size // block_size
        offs = int(ent["data_offset"])
        raw_slice = mm[offs : offs + n_bytes]
        item_type = _FAST_SCALAR_NP_DTYPES.get(qtype)
        if item_type is not None:
            view = raw_slice.view(dtype=item_type).reshape(np_dims)
        else:
            byte_dims = gguf.quant_shape_to_byte_shape(np_dims, qtype)
            view = raw_slice.reshape(byte_dims)
        tensors.append(
            gguf.ReaderTensor(
                name=ent["name"],
                tensor_type=qtype,
                shape=dims_arr,
                n_elements=n_elems,
                n_bytes=n_bytes,
                data_offset=offs,
                data=view,
                field=None,  # type: ignore[arg-type]
            )
        )
    return mm, tensors


class _FastGGUFField:
    __slots__ = ("_value",)

    def __init__(self, value):
        self._value = value

    def contents(self):
        return self._value


class FastGGUFReader:
    """Drop-in fast subset of ``gguf.GGUFReader`` skipping slow vocab array decoding.

    Exposes ``.fields``, ``.get_field(key)``, ``.tensors`` (``gguf.ReaderTensor`` views),
    ``.data`` (underlying ``np.memmap``), and ``.byte_order``. Takes ~2-10 ms on 128k+
    vocab GGUFs where ``gguf.GGUFReader`` spends ~10-15 s materializing every token/merge string.
    """

    byte_order = "I"

    def __init__(self, path: str | Path, *, include_tokenizer_arrays: bool = False):
        from .qwen4_metadata import read_gguf_header_fast

        md, _, _ = read_gguf_header_fast(
            path, include_tokenizer_arrays=include_tokenizer_arrays
        )
        mm, tensors = _fast_open_gguf_tensors(path)
        self.data = mm
        self.tensors = tensors
        self.fields = {k: _FastGGUFField(v) for k, v in md.items() if not k.endswith(".__len__")}

    def get_field(self, key: str):
        return self.fields.get(key)


def open_fast_gguf_reader(path: str | Path, *, include_tokenizer_arrays: bool = False):
    """Open a ``FastGGUFReader`` with automatic fallback to ``gguf.GGUFReader``."""
    try:
        return FastGGUFReader(path, include_tokenizer_arrays=include_tokenizer_arrays)
    except Exception:
        return gguf.GGUFReader(str(path))


def gguf_quant_weights_iterator_multi(
    gguf_files: list[str],
    gguf_to_hf_name_map: dict[str, str] | None = None,
    *,
    row_splits=None,
    row_concats=None,
    col_splits=None,
    evict_page_cache: bool = False,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield ``(name, tensor)`` for all tensors in *gguf_files*.

    When *gguf_to_hf_name_map* is ``None``, raw GGUF tensor names are used
    directly (useful when a caller will apply a :class:`WeightsMapper`
    afterwards).  When a mapping is provided, tensors not present in the map
    are skipped and names are translated accordingly.
    """
    class _MMHolder:
        def __init__(self, mm):
            self.data = mm

    for gguf_file in gguf_files:
        mm, fast_tensors = _fast_open_gguf_tensors(gguf_file)
        holder = _MMHolder(mm)
        try:
            for tensor in gguf_tensor_views(
                fast_tensors, row_splits, row_concats=row_concats, col_splits=col_splits
            ):
                if gguf_to_hf_name_map is not None:
                    if tensor.name not in gguf_to_hf_name_map:
                        continue
                    name = gguf_to_hf_name_map[tensor.name]
                else:
                    name = tensor.name

                weight_type = tensor.tensor_type
                if weight_type.name not in SCALAR_GGUF_TYPES:
                    if name.endswith(".weight"):
                        stem = name[:-7]
                        yield (
                            stem + ".qweight_type",
                            torch.tensor(weight_type, dtype=torch.uint8),
                        )
                        name = stem + ".qweight"
                    else:
                        yield (
                            name.replace("weight", "qweight_type"),
                            torch.tensor(weight_type, dtype=torch.uint8),
                        )
                        name = name.replace("weight", "qweight")

                weight = tensor.data
                if weight_type.name == "BF16" and weight.dtype == np.uint8:
                    weight = weight.view(np.uint16)
                    param = torch.from_numpy(np.array(weight, copy=True)).view(torch.bfloat16)
                else:
                    param = torch.from_numpy(np.array(weight, copy=True))
                nbytes = int(param.nbytes)
                yield name, param
                if evict_page_cache and nbytes >= (16 << 20):
                    _evict_gguf_reader_pages(holder, gguf_file)
        finally:
            if evict_page_cache:
                _evict_gguf_reader_pages(holder, gguf_file)
            del fast_tensors, holder, mm


def get_gguf_unquantized_params(gguf_files: list[str]) -> list[str]:
    from .qwen4_metadata import read_gguf_header_fast

    out: set[str] = set()
    for gguf_file in gguf_files:
        _, tensors, _ = read_gguf_header_fast(gguf_file, include_tokenizer_arrays=False)
        for t in tensors:
            if t["tensor_type"].name in SCALAR_GGUF_TYPES:
                out.add(t["name"])
    return list(out)
    # for gguf_file in gguf_files:
    #     reader = gguf.GGUFReader(gguf_file)
    #     for tensor in reader.tensors:
    #         if tensor.tensor_type.name in unquant_types:
    #             yield tensor.name.rsplit(".", 1)[0]
