"""Zero-stall 2-slot contiguous pinned ring-buffer streamer for PyTorch DiT models.

Pure PyTorch + CUDA module with zero framework lock-in (ComfyUI integration lives
in `nodes.py`). Designed to stream full-precision (BF16/FP16) DiT weights whose
footprint exceeds GPU VRAM (e.g. 12–30 GB models on 8–12 GB GPUs) with near-100%
PCIe DMA hiding and bit-exact parity.

Key architectural properties:
  1. Contiguous 256-byte-aligned pinned host slabs: packs every DiT block's
     parameters and buffers into ONE pinned host buffer -> 1 coalesced
     `cudaMemcpyAsync` per block instead of 20–40 fragmented tensor copies.
  2. Pre-allocated 2-slot ping-pong GPU VRAM arena: zero `cudaMalloc`/`free`
     during sampling -> eliminates allocator fragmentation and stalls.
  3. Cross-step lookahead prefetch: while the last streamed block of step t
     computes, the first streamed block of step t+1 is already transferred over
     PCIe (handles both even and odd block counts via dynamic start-slot parity).
  4. Interleaved hybrid VRAM caching: when spare VRAM is available, pins evenly
     spaced blocks permanently on GPU so DMA gets 2x compute windows between
     streamed blocks.
  5. Immutable base host slabs + on-slot GPU LoRA patching: pinned host RAM
     never duplicates (1x model size even on 32 GB RAM machines), and switching
     LoRAs or strengths takes milliseconds without repacking.
  6. Safe GPU slab lifecycle: `release_gpu()` frees 100% of VRAM while keeping
     pinned host slabs warm in RAM for 0.00s startup on subsequent generations.
"""
from __future__ import annotations

import ctypes
import dataclasses
import gc
import mmap
import os
import queue
import statistics
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import torch
import torch.nn as nn

_IO_ALIGN = 4096
# Tensors at least this large are read from disk for disk-tier blocks; smaller ones stay in pinned RAM.
_DISK_MIN_PART_BYTES = 1 << 20

if os.name == "nt":
    import ctypes.wintypes as _wt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.ReOpenFile.restype = _wt.HANDLE
    _k32.ReOpenFile.argtypes = [_wt.HANDLE, _wt.DWORD, _wt.DWORD, _wt.DWORD]
    _k32.ReadFile.argtypes = [_wt.HANDLE, ctypes.c_void_p, _wt.DWORD, ctypes.POINTER(_wt.DWORD), ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [_wt.HANDLE]

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                    ("Offset", _wt.DWORD), ("OffsetHigh", _wt.DWORD), ("hEvent", _wt.HANDLE)]

    def _open_unbuffered(file_ref: int) -> int:
        # GENERIC_READ, share read|write|delete, FILE_FLAG_NO_BUFFERING: bypass the OS file cache
        h = _k32.ReOpenFile(file_ref, 0x80000000, 7, 0x20000000)
        if not h or h == _wt.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return h

    def _close_unbuffered(h: int) -> None:
        _k32.CloseHandle(h)

    def _pread(h: int, ptr: int, offset: int, nbytes: int) -> int:
        ov = _OVERLAPPED(0, 0, offset & 0xFFFFFFFF, offset >> 32, None)
        got = _wt.DWORD(0)
        if not _k32.ReadFile(h, ptr, nbytes, ctypes.byref(got), ctypes.byref(ov)):
            raise ctypes.WinError(ctypes.get_last_error())
        return got.value
else:
    def _open_unbuffered(file_ref: int) -> int:
        return os.open(f"/proc/self/fd/{file_ref}", os.O_RDONLY | os.O_DIRECT)

    def _close_unbuffered(h: int) -> None:
        os.close(h)

    def _pread(h: int, ptr: int, offset: int, nbytes: int) -> int:
        return os.preadv(h, [(ctypes.c_ubyte * nbytes).from_address(ptr)], offset)


@dataclass(frozen=True)
class _QuantParamField:
    field_name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class _QuantMeta:
    """Zero-dependency descriptor for ComfyUI `QuantizedTensor` subclasses
    (int8_convrot, fp8_e4m3/e5m2, mxfp8, nvfp4, w4a8, w4a4_convrot)."""

    qt_cls: type
    layout_cls: str
    params_cls: type
    scalar_fields: tuple[tuple[str, Any], ...]
    tensor_fields: tuple[_QuantParamField, ...]

    @property
    def orig_dtype(self) -> torch.dtype:
        for k, v in self.scalar_fields:
            if k == "orig_dtype" and isinstance(v, torch.dtype):
                return v
        return torch.bfloat16


@dataclass(frozen=True)
class _SlabEntry:
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int
    is_param: bool
    quant: Optional[_QuantMeta] = None


def _is_quantized_tensor(t: Any) -> bool:
    return (
        type(t) is not torch.Tensor
        and isinstance(t, torch.Tensor)
        and hasattr(t, "_qdata")
        and hasattr(t, "_layout_cls")
        and hasattr(t, "_params")
        and type(t._qdata) is torch.Tensor
        and isinstance(t._layout_cls, str)
        and dataclasses.is_dataclass(t._params)
    )


def _materialize_entry_view(slab: torch.Tensor, e: _SlabEntry) -> torch.Tensor:
    qdata = slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape)
    if e.quant is None:
        return qdata
    q = e.quant
    p_kwargs = dict(q.scalar_fields)
    for tf in q.tensor_fields:
        p_kwargs[tf.field_name] = slab[tf.offset : tf.offset + tf.nbytes].view(tf.dtype).view(tf.shape)
    return q.qt_cls(qdata, q.layout_cls, q.params_cls(**p_kwargs))


def _slab_parts(raw: torch.Tensor, e: _SlabEntry) -> list[tuple[int, int, torch.Tensor]]:
    """`(slab_offset, nbytes, source)` for every plain tensor that entry `e` packs into a slab."""
    if e.quant is None:
        # Cast to the model dtype like ComfyUI's weight cast does (e.g. an fp16 bias stored in a bf16 model)
        return [(e.offset, e.nbytes, raw.to(e.dtype))]
    return [(e.offset, e.nbytes, raw._qdata)] + [
        (tf.offset, tf.nbytes, getattr(raw._params, tf.field_name)) for tf in e.quant.tensor_fields
    ]


def _pack_entry_into_slab(slab: torch.Tensor, raw: torch.Tensor, e: _SlabEntry) -> None:
    for off, nbytes, src in _slab_parts(raw, e):
        slab[off : off + nbytes].view(src.dtype).view(src.shape).copy_(src.detach().cpu())


def _file_slice(t: torch.Tensor) -> Any:
    """ComfyUI's mmap loader tags each tensor storage with its (file handle, offset, size) in the checkpoint."""
    fs = getattr(t.untyped_storage(), "_comfy_tensor_file_slice", None)
    if fs is None or t.storage_offset() != 0 or not t.is_contiguous() or t.numel() * t.element_size() != fs.size:
        return None
    return fs


@dataclass
class _DiskPlan:
    """How to rebuild one block's slab from the checkpoint file: aligned file runs read into a
    staging buffer, then per-tensor copies (staging -> slab) plus small tensors kept in pinned RAM."""

    runs: list[tuple[int, int, int]]  # (aligned file offset, aligned nbytes, staging offset)
    parts: list[tuple[int, int, int]]  # (staging offset, slab offset, nbytes)
    side: Optional[torch.Tensor]  # pinned RAM for parts that are small or not file-backed
    side_parts: list[tuple[int, int, int]]  # (side offset, slab offset, nbytes)


def _build_disk_plan(raws: list[tuple[torch.Tensor, _SlabEntry]]) -> Optional[tuple[_DiskPlan, int]]:
    """Plan a disk-tier block; returns `(plan, file_ref)` or None if nothing large is file-backed."""
    file_ref = None
    disk: list[tuple[int, int, int]] = []  # (file offset, slab offset, nbytes)
    small: list[tuple[int, int, torch.Tensor]] = []
    for raw, e in raws:
        for off, nbytes, src in _slab_parts(raw, e):
            fs = _file_slice(src) if nbytes >= _DISK_MIN_PART_BYTES else None
            if fs is not None and file_ref in (None, fs.file_ref):
                file_ref = fs.file_ref
                disk.append((fs.offset, off, nbytes))
            else:
                small.append((off, nbytes, src))
    if not disk:
        return None

    disk.sort()
    spans: list[list[int]] = []
    for f_off, _, nbytes in disk:
        if spans and f_off <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], f_off + nbytes)
        else:
            spans.append([f_off, f_off + nbytes])
    runs = []
    staged = 0
    for a, b in spans:
        a0 = a & ~(_IO_ALIGN - 1)
        b0 = (b + _IO_ALIGN - 1) & ~(_IO_ALIGN - 1)
        runs.append((a0, b0 - a0, staged))
        staged += b0 - a0
    parts = []
    for f_off, slab_off, nbytes in disk:
        a0, _, s_off = next(r for r in reversed(runs) if r[0] <= f_off)
        parts.append((s_off + f_off - a0, slab_off, nbytes))

    side = None
    side_parts = []
    if small:
        side_bytes = sum((n + 255) & ~255 for _, n, _ in small)
        if side_bytes > 0:
            side = _alloc_pinned_slab(side_bytes)
            pos = 0
            for slab_off, nbytes, src in small:
                if nbytes == 0:
                    continue
                side[pos : pos + nbytes].view(src.dtype).view(src.shape).copy_(src.detach().cpu())
                side_parts.append((pos, slab_off, nbytes))
                pos += (nbytes + 255) & ~255
    return _DiskPlan(runs, parts, side, side_parts), file_ref


def _alloc_pinned_slab(nbytes: int) -> torch.Tensor:
    # pin_memory=True goes through torch's caching host allocator, which rounds every block up to a
    # power of two (a 370 MB slab costs 512 MB) and never returns freed blocks. torch.empty is no better on
    # Windows, where mimalloc keeps freed slabs committed. Register an exact-size anonymous mapping instead:
    # page-aligned, and unmapped as soon as the last tensor on it is freed.
    buf = mmap.mmap(-1, nbytes) if os.name == "nt" else mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE)
    slab = torch.frombuffer(buf, dtype=torch.uint8)
    if torch.cuda.cudart().cudaHostRegister(slab.data_ptr(), nbytes, 0) != torch.cuda.cudart().cudaError.success:
        raise RuntimeError(f"cudaHostRegister failed for a {nbytes / 2 ** 20:.0f} MB slab")
    # Attach finalizer to `slab` (not `buf`): CPython's mmap_dealloc unmaps before clearing weakrefs,
    # whereas THPVariable_dealloc clears weakrefs before dropping Storage/mmap, so unregister runs while mapped.
    weakref.finalize(slab, torch.cuda.cudart().cudaHostUnregister, slab.data_ptr())
    return slab


def _get_parent_and_leaf(module: nn.Module, qualname: str) -> tuple[nn.Module, str]:
    parts = qualname.split(".")
    parent = module
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _as_binding(t: torch.Tensor, is_param: bool) -> torch.Tensor:
    if not is_param:
        return t
    p = nn.Parameter(t, requires_grad=False)
    if type(t) is not torch.Tensor:
        # QuantizedTensor detach (inside nn.Parameter) clones _params; keep the scales aliased to the slab
        p._params = t._params
    return p


def _compute_interleaved_resident_indices(n_layers: int, num_resident: int) -> set[int]:
    """Select `num_resident` evenly interleaved block indices across [0, n_layers).

    Interleaving beats contiguous prefix caching because each GPU-resident block
    sits between streamed blocks, giving the DMA stream an extra compute window
    to hide PCIe transfers and jitter.
    """
    num_resident = max(0, min(num_resident, n_layers))
    if num_resident == 0:
        return set()
    if num_resident >= n_layers:
        return set(range(n_layers))
    # Leave block 0 streamed unless nearly everything fits so slot 0 priming stays uniform
    step = n_layers / num_resident
    indices: set[int] = set()
    for k in range(num_resident):
        idx = int(round((k + 0.5) * step)) % n_layers
        while idx in indices:
            idx = (idx + 1) % n_layers
        indices.add(idx)
    return indices


def _build_entry(name: str, raw: torch.Tensor, is_param: bool, offset: int, model_dtype: torch.dtype) -> Optional[tuple[_SlabEntry, int]]:
    if type(raw) is torch.Tensor:
        offset = (offset + 255) & ~255
        nbytes = raw.numel() * model_dtype.itemsize
        return _SlabEntry(name, raw.shape, model_dtype, offset, nbytes, is_param, quant=None), offset + nbytes

    if _is_quantized_tensor(raw):
        qdata = raw._qdata
        offset = (offset + 255) & ~255
        q_nbytes = qdata.numel() * qdata.element_size()
        q_off = offset
        offset += q_nbytes

        scalar_fields: list[tuple[str, Any]] = []
        tensor_fields: list[_QuantParamField] = []
        params = raw._params
        for f in dataclasses.fields(params):
            val = getattr(params, f.name)
            if isinstance(val, torch.Tensor):
                if type(val) is not torch.Tensor:
                    return None
                offset = (offset + 255) & ~255
                f_nbytes = val.numel() * val.element_size()
                tensor_fields.append(_QuantParamField(f.name, val.shape, val.dtype, offset, f_nbytes))
                offset += f_nbytes
            else:
                scalar_fields.append((f.name, val))

        qmeta = _QuantMeta(
            qt_cls=type(raw),
            layout_cls=raw._layout_cls,
            params_cls=type(params),
            scalar_fields=tuple(scalar_fields),
            tensor_fields=tuple(tensor_fields),
        )
        return _SlabEntry(name, qdata.shape, qdata.dtype, q_off, q_nbytes, is_param, quant=qmeta), offset

    return None


def _matches_entry(raw: torch.Tensor, e: _SlabEntry, model_dtype: Optional[torch.dtype] = None) -> bool:
    if e.quant is None:
        if type(raw) is not torch.Tensor or raw.shape != e.shape:
            return False
        if model_dtype is not None and model_dtype != e.dtype:
            return False
        return True
    if not _is_quantized_tensor(raw):
        return False
    q = e.quant
    if type(raw) is not q.qt_cls or raw._layout_cls != q.layout_cls or type(raw._params) is not q.params_cls:
        return False
    if raw._qdata.shape != e.shape or raw._qdata.dtype != e.dtype:
        return False
    params = raw._params
    for k, expected_v in q.scalar_fields:
        if getattr(params, k, None) != expected_v:
            return False
    for tf in q.tensor_fields:
        v = getattr(params, tf.field_name, None)
        if type(v) is not torch.Tensor or v.shape != tf.shape or v.dtype != tf.dtype:
            return False
    return True


def inspect_homogeneous_module_list(
    blocks: nn.ModuleList,
    min_blocks: int = 4,
    min_total_bytes: int = 128 * 1024 * 1024,
) -> Optional[tuple[list[_SlabEntry], int, int]]:
    """Inspect whether `blocks` is a homogeneous DiT ModuleList suitable for slab streaming.

    Returns `(entries, slab_bytes, total_bytes)` if compatible, else `None`.
    Supports BOTH plain `torch.Tensor` weights (BF16/FP16/FP32) AND ComfyUI
    `QuantizedTensor` weights (int8_convrot, fp8, mxfp8, nvfp4, w4a8, w4a4_convrot)
    whose underlying `_qdata` and scale/metadata tensors match across blocks `0..N-1`.
    """
    n = len(blocks)
    if n < min_blocks:
        return None

    entries: list[_SlabEntry] = []
    offset = 0
    for name, p in blocks[0].named_parameters():
        parent, leaf = _get_parent_and_leaf(blocks[0], name)
        built = _build_entry(name, p.data, True, offset, getattr(parent, leaf + "_comfy_model_dtype", p.dtype))
        if built is None:
            return None
        entry, offset = built
        entries.append(entry)
    for name, b in blocks[0].named_buffers():
        if b is None:
            continue
        parent, leaf = _get_parent_and_leaf(blocks[0], name)
        built = _build_entry(name, b, False, offset, getattr(parent, leaf + "_comfy_model_dtype", b.dtype))
        if built is None:
            return None
        entry, offset = built
        entries.append(entry)

    if not entries:
        return None

    # Pad total slab size to OS 4 KB page boundary for clean page-locked DMA transfers
    slab_bytes = (offset + 4095) & ~4095
    total_bytes = slab_bytes * n
    if total_bytes < min_total_bytes:
        return None

    # Verify structural homogeneity across all N blocks
    expected_n_params = sum(1 for e in entries if e.is_param)
    for i in range(1, n):
        blk = blocks[i]
        p_map = dict(blk.named_parameters())
        b_map = dict(blk.named_buffers())
        if len(p_map) != expected_n_params:
            return None
        for e in entries:
            src = p_map.get(e.name) if e.is_param else b_map.get(e.name)
            if src is None:
                return None
            raw = src.data if e.is_param else src
            target_dtype = None
            if e.quant is None:
                parent, leaf = _get_parent_and_leaf(blk, e.name)
                target_dtype = getattr(parent, leaf + "_comfy_model_dtype", raw.dtype)
            if not _matches_entry(raw, e, target_dtype):
                return None

    return entries, slab_bytes, total_bytes


class _RingBlockCallable:
    """Lazy proxy yielded by `StrataRingModuleList.__iter__` / `__getitem__`.

    Deferring DMA scheduling until `__call__` guarantees that inspection patterns
    such as `list(self.blocks)` (used by ComfyUI's `make_prefetch_queue` in MiniMax H3
    and LTX-2) or slicing `self.blocks[:k]` trigger ZERO premature transfers or step
    increments. Exposes empty `.modules()` / `.parameters()` iterators so host prefetch
    walkers safely treat StrataRing-managed blocks as a no-op.
    """

    __slots__ = ("_ring_ref", "_idx")

    def __init__(self, ring: "StrataRingModuleList", idx: int):
        self._ring_ref = weakref.ref(ring)
        self._idx = idx

    def _get_ring(self) -> "StrataRingModuleList":
        ring = object.__getattribute__(self, "_ring_ref")()
        if ring is None:
            idx = object.__getattribute__(self, "_idx")
            raise RuntimeError(
                f"StrataRing block proxy {idx} was accessed after its StrataRingModuleList was released"
            )
        return ring

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_ring()._exec_block(object.__getattribute__(self, "_idx"), args, kwargs)

    def modules(self) -> Iterator[nn.Module]:
        return iter(())

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        return iter(())

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, nn.Parameter]]:
        return iter(())

    def __getattr__(self, name: str) -> Any:
        ring = self._get_ring()
        idx = object.__getattribute__(self, "_idx")
        return getattr(ring._layers[idx], name)


def _finalize_ring(
    leaves: list[list[tuple[nn.Module, str]]],
    entries: list[_SlabEntry],
    handle_box: list[Optional[int]],
    reader_ctl: list[Any],
) -> None:
    """Release OS handles, stop any lingering disk-reader thread, and drop layer weight views on GC."""
    stop, free, thread = reader_ctl[0], reader_ctl[1], reader_ctl[2]
    reader_ctl[0] = reader_ctl[1] = reader_ctl[2] = None
    if stop is not None:
        stop.set()
    if free is not None:
        for q in free:
            q.put(None)
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=5.0)
    h = handle_box[0]
    if h is not None:
        handle_box[0] = None
        try:
            _close_unbuffered(h)
        except Exception:
            pass
    empty = [_as_binding(torch.empty(0, dtype=e.dtype), e.is_param) for e in entries]
    for layer_leaves in leaves:
        for (parent, leaf), e, t in zip(layer_leaves, entries, empty):
            (parent._parameters if e.is_param else parent._buffers)[leaf] = t


class StrataRingModuleList(nn.Module):
    """Drop-in replacement for a DiT's homogeneous `nn.ModuleList`.

    All GPU slabs, pinned host slabs, and template block shells are intentionally
    kept outside PyTorch's `_modules` / `_parameters` / `_buffers` registries so
    host frameworks (like ComfyUI's ModelPatcher) manage small head/tail layers
    normally while leaving the streaming ring completely untouched.
    """

    def __init__(
        self,
        orig_blocks: nn.ModuleList,
        device: str | torch.device = "cuda",
        enable_timing: bool = True,
        max_pinned_blocks: Optional[int] = None,
    ):
        """`max_pinned_blocks`: see `set_pinned_budget`. None pins all blocks."""
        super().__init__()
        spec = inspect_homogeneous_module_list(orig_blocks, min_blocks=2, min_total_bytes=0)
        if spec is None:
            raise TypeError("orig_blocks is not a homogeneous ModuleList")
        entries, slab_bytes, total_bytes = spec

        self._n_layers: int = len(orig_blocks)
        self._device: torch.device = torch.device(device)
        self._enable_timing: bool = enable_timing
        self._entries: list[_SlabEntry] = entries
        self._entry_by_name: dict[str, _SlabEntry] = {e.name: e for e in entries}
        self.slab_bytes: int = slab_bytes
        self.total_bytes: int = total_bytes
        self.total_gb: float = total_bytes / 1e9
        self.has_quantized_weights: bool = any(e.quant is not None for e in entries)

        # 1. Pack all N blocks into immutable 256-byte-aligned pinned host slabs,
        #    releasing each original unpinned block IMMEDIATELY after copying so
        #    peak host RAM stays ~1.0x model size instead of spiking to 2.0x!
        import ctypes as _ctypes

        _libc_trim = None
        try:
            _libc = _ctypes.CDLL("libc.so.6")
            if hasattr(_libc, "malloc_trim"):
                _libc_trim = _libc.malloc_trim
        except Exception:
            pass

        t0 = time.perf_counter()
        self._host_slabs: list[Optional[torch.Tensor]] = []
        # Every block keeps its own module, kept out of `_modules` so ComfyUI never walks or moves it. Its
        # tensors are bound to host views at rest and to its GPU slot or resident slab while it runs, so
        # per-layer object patches (e.g. `blocks.N.forward`) and module references taken before packing
        # stay valid.
        self._layers: list[nn.Module] = list(orig_blocks)
        self._leaves: list[list[tuple[nn.Module, str]]] = [
            [_get_parent_and_leaf(blk, e.name) for e in self._entries] for blk in self._layers
        ]
        self._disk_plans: dict[int, _DiskPlan] = {}
        # File-backed blocks keep their original (mmap-backed) tensors so `set_pinned_budget` can move them
        # between tiers, and `state_dict()` can serve disk-tier blocks. Other blocks are always pinned.
        self._src: dict[int, dict[str, torch.Tensor]] = {}
        for i in range(self._n_layers):
            blk = orig_blocks[i]
            p_map = dict(blk.named_parameters())
            b_map = dict(blk.named_buffers())
            raws = [(p_map[e.name].data if e.is_param else b_map[e.name], e) for e in self._entries]
            slab = None
            if any(n >= _DISK_MIN_PART_BYTES and _file_slice(src) is not None for raw, e in raws for _, n, src in _slab_parts(raw, e)):
                self._src[i] = {e.name: raw for raw, e in raws}
            else:
                slab = _alloc_pinned_slab(self.slab_bytes)
            for raw, e in raws:
                if slab is not None:
                    _pack_entry_into_slab(slab, raw, e)
                # Free original CPU weight immediately to keep host RAM strictly ~1x
                parent, leaf = _get_parent_and_leaf(blk, e.name)
                empty = torch.empty(0, dtype=e.dtype)
                if e.is_param:
                    setattr(parent, leaf, nn.Parameter(empty, requires_grad=False))
                else:
                    parent._buffers[leaf] = empty
            self._host_slabs.append(slab)
            p_map.clear()
            b_map.clear()
            if self.slab_bytes >= 64 * 1024 * 1024 or (i & 3) == 3:
                gc.collect()
                if _libc_trim is not None:
                    _libc_trim(0)
        # Disk tier: one unbuffered handle and two pinned staging buffers filled by an I/O thread.
        # Mutable boxes hold handle and reader controls so the GC finalizer can clean them up without
        # capturing a strong reference to `self`.
        self._disk_file_ref: Optional[int] = None
        self._handle_box: list[Optional[int]] = [None]
        self._staging: list[torch.Tensor] = []
        self._disk_order: list[int] = []
        self._reader: Optional[threading.Thread] = None
        self._reader_ctl: list[Any] = [None, None, None]  # [stop_event, free_queues, thread]
        self._gpu_ready: bool = False
        self._host_ready: bool = False
        self._target_pinned_blocks: Optional[int] = max_pinned_blocks
        self.max_pinned_blocks: int = -1
        self._unbacked_over_budget: int = 0
        self._other_shard_over_budget: int = 0
        self._finalizer = weakref.finalize(
            self,
            _finalize_ring,
            self._leaves,
            self._entries,
            self._handle_box,
            self._reader_ctl,
        )
        self.set_pinned_budget(max_pinned_blocks)
        self.pack_s: float = time.perf_counter() - t0
        if _libc_trim is not None:
            _libc_trim(0)

        # 2. Strip any ComfyUI DynamicVRAM (comfy-aimdo) C-pointer handles (_v, _pin_state,
        #    _pins, _prefetch, _comfy_graph, etc.) from the layer modules so ModelVBAR/HostBuffer
        #    C pointers are NEVER duplicated and double-freed in tcache!
        #    Also enable `comfy_cast_weights = True` so mixed-precision layers (e.g. FP32 t_emb
        #    into BF16/FP16 adaln_proj under DynamicVRAM) auto-cast cleanly.
        _AIMDO_TRANSIENT_ATTRS = (
            "_v",
            "_v_weight",
            "_v_bias",
            "_v_signature",
            "_v_relayout",
            "_v_block",
            "_v_block_faulted",
            "_pin_state",
            "_pins",
            "_prefetch",
            "_comfy_graph",
            "weight_lowvram_function",
            "bias_lowvram_function",
        )
        for blk in self._layers:
            for sub in blk.modules():
                for a in _AIMDO_TRANSIENT_ATTRS:
                    if hasattr(sub, a):
                        try:
                            delattr(sub, a)
                        except Exception:
                            pass
                if hasattr(sub, "comfy_cast_weights"):
                    sub.comfy_cast_weights = True

        # Detach the layer modules from orig_blocks
        for i in range(self._n_layers - 1, -1, -1):
            del orig_blocks[i]
        gc.collect()

        # 3. GPU arena state (allocated lazily by `ensure_gpu_ready()`)
        self._dev_slabs: list[torch.Tensor] = []
        self._resident_indices: set[int] = set()
        self._resident_slabs: dict[int, torch.Tensor] = {}
        self._resident_dirty: set[int] = set()  # residents currently holding patched weights
        self._slot_bindings: list[list[torch.Tensor]] = []
        self._stream_order: list[int] = list(range(self._n_layers))
        self._stream_pos: dict[int, int] = {i: i for i in range(self._n_layers)}

        # Dedicated DMA stream + ping-pong CUDA events
        self._dma_stream: Optional[torch.cuda.Stream] = None
        self._dma_done: list[torch.cuda.Event] = []
        self._comp_done: list[torch.cuda.Event] = []
        self._slot_loaded_idx: list[int] = [-1, -1]
        self._slot_patched: list[bool] = [False, False]
        self._start_slot: int = 0
        self._initialized_events: bool = False

        # Active per-block GPU patch hooks: layer_idx -> list[(entry, patch_fn)], each mutating the entry's
        # GPU slab view in place (a QuantizedTensor view for quantized entries)
        self._active_patch_fingerprint: Any = None
        self._layer_patch_fns: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        self._resident_patched_fingerprint: Any = None

        # Telemetry accumulators
        self._step_count: int = 0
        self._comp_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._disk_read_ms: list[float] = []
        self._probe_read_ms: Optional[float] = None

        # Stable per-block lazy proxies (zero DMA on list(self.blocks) / indexing)
        self._proxies: list[_RingBlockCallable] = [
            _RingBlockCallable(self, i) for i in range(self._n_layers)
        ]

    @property
    def _disk_handle(self) -> Optional[int]:
        return self._handle_box[0]

    def _close_disk_handle(self) -> None:
        h = self._handle_box[0]
        if h is not None:
            self._handle_box[0] = None
            _close_unbuffered(h)

    def __len__(self) -> int:
        return self._n_layers

    def set_pinned_budget(self, max_pinned_blocks: Optional[int], *, force: bool = False) -> None:
        """Pin at most `max_pinned_blocks` interleaved blocks in host RAM and stream the other file-backed
        blocks from their checkpoint file on every step (None pins all). Re-tiers an already packed ring."""
        n_pinned = self._n_layers if max_pinned_blocks is None else max(0, min(self._n_layers, max_pinned_blocks))
        if not force and self._host_ready and n_pinned == self.max_pinned_blocks:
            return
        self._target_pinned_blocks = max_pinned_blocks
        self.max_pinned_blocks = n_pinned
        self.release_gpu()
        pinned_idx = _compute_interleaved_resident_indices(self._n_layers, n_pinned)
        unbacked = 0
        other_shard = 0
        # Demote first, so each demoted slab is unmapped before promoted slabs and staging buffers are allocated
        for i in sorted(range(self._n_layers), key=lambda i: i in pinned_idx):
            src = self._src.get(i)
            if src is None:
                if i not in pinned_idx:
                    unbacked += 1
                continue
            raws = [(src[e.name], e) for e in self._entries]
            if i not in pinned_idx:
                if i in self._disk_plans:
                    continue
                built = _build_disk_plan(raws)
                if built is not None and self._disk_file_ref in (None, built[1]):
                    self._disk_file_ref = built[1]
                    self._disk_plans[i] = built[0]
                    self._host_slabs[i] = None
                    self._bind_host_layer(i)
                    continue
                if built is None:
                    unbacked += 1
                else:
                    other_shard += 1
            if self._host_slabs[i] is None:
                slab = _alloc_pinned_slab(self.slab_bytes)
                for raw, e in raws:
                    _pack_entry_into_slab(slab, raw, e)
                self._host_slabs[i] = slab
                self._disk_plans.pop(i, None)

        self._unbacked_over_budget = unbacked
        self._other_shard_over_budget = other_shard
        if self._disk_plans:
            if self._handle_box[0] is None:
                self._handle_box[0] = _open_unbuffered(self._disk_file_ref)
            staging_bytes = max(sum(r[1] for r in p.runs) for p in self._disk_plans.values())
            if not self._staging or self._staging[0].numel() < staging_bytes:
                self._staging = []
                self._staging = [_alloc_pinned_slab(staging_bytes) for _ in range(2)]
                assert all(s.data_ptr() % _IO_ALIGN == 0 for s in self._staging)
        else:
            self._staging = []
            self._close_disk_handle()
        first_pinned = next((s for s in self._host_slabs if s is not None), None)
        if first_pinned is None and self._staging:
            first_pinned = self._staging[0]
        self.is_pinned_dma: bool = bool(first_pinned is not None and first_pinned.is_pinned())
        self.is_page_aligned: bool = bool(first_pinned is not None and first_pinned.data_ptr() % 4096 == 0)
        self._host_ready = True
        self._bind_host()

    def __getattr__(self, name: str) -> Any:
        # `blocks.N` resolves to layer N's module, so ComfyUI object patches such as `blocks.N.forward` apply
        if name.isascii() and name.isdigit():
            idx = int(name)
            if 0 <= idx < self._n_layers:
                return self._layers[idx]
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        return super().__getattr__(name)

    def _save_to_state_dict(
        self,
        destination: dict[str, torch.Tensor],
        prefix: str,
        keep_vars: bool,
    ) -> None:
        """Expose zero-copy CPU views into immutable host slabs for `state_dict()` callers.

        This allows ComfyUI's `model_lora_keys_unet()` and `ModelPatcher.add_patches()` to
        discover and attach LoRAs to cached models even AFTER StrataRing has already packed
        the transformer blocks, while `named_parameters()` / `_load_list()` remain empty so
        ComfyUI never tries to move the 20+ GB blocks to GPU.
        """
        for i, slab in enumerate(self._host_slabs):
            p_idx = f"{prefix}{i}."
            for e in self._entries:
                destination[p_idx + e.name] = self._src[i][e.name] if slab is None else _materialize_entry_view(slab, e)

    @property
    def num_resident_blocks(self) -> int:
        return len(self._resident_indices)

    @property
    def active_vram_bytes(self) -> int:
        if not self._gpu_ready:
            return 0
        return (len(self._dev_slabs) + len(self._resident_slabs)) * self.slab_bytes

    def estimate_vram_bytes(self, num_resident: int = 0) -> int:
        num_resident = max(0, min(num_resident, self._n_layers))
        n_streamed = self._n_layers - num_resident
        n_ring_slots = min(2, n_streamed)
        return (n_ring_slots + num_resident) * self.slab_bytes

    def _slab_binding(self, slab: torch.Tensor) -> list[torch.Tensor]:
        return [_as_binding(_materialize_entry_view(slab, e), e.is_param) for e in self._entries]

    def _bind_layer(self, idx: int, binding: list[torch.Tensor]) -> None:
        for (parent, leaf), e, t in zip(self._leaves[idx], self._entries, binding):
            (parent._parameters if e.is_param else parent._buffers)[leaf] = t

    def _bind_host_layer(self, idx: int) -> None:
        slab = self._host_slabs[idx]
        if slab is not None:
            self._bind_layer(idx, self._slab_binding(slab))
        else:
            self._bind_layer(idx, [_as_binding(self._src[idx][e.name], e.is_param) for e in self._entries])

    def _bind_host(self) -> None:
        """Bind every layer to zero-copy CPU views of its weights (pinned slab or checkpoint mmap)."""
        for i in range(self._n_layers):
            self._bind_host_layer(i)

    def rebind_streamed_to_host(self) -> None:
        """Rebind streamed layers back to their own host weights while keeping GPU slabs and residents intact."""
        if not self._gpu_ready:
            return
        for idx in self._stream_order:
            self._bind_host_layer(idx)

    def ensure_gpu_ready(
        self,
        device: Optional[str | torch.device] = None,
        cache_vram_gb: float = 0.0,
        vram_headroom_gb: float = 2.5,
        enable_timing: Optional[bool] = None,
        disk_residents: bool = False,
    ) -> int:
        """Allocate the 2-slot GPU ring arena and optional interleaved resident slabs.

        Args:
            device: Target CUDA device (defaults to init device).
            cache_vram_gb:
                `0.0`  -> pure 2-slot streaming (minimum VRAM).
                `> 0`  -> pin up to `floor(cache_vram_gb / slab_gb)` interleaved blocks in VRAM.
                `< 0`  -> auto-hybrid: use spare free VRAM above `2 * slab + vram_headroom_gb`.
            vram_headroom_gb: VRAM reserved for activations, attention, and VAE in auto mode.
            enable_timing: Optional override for CUDA event profiling.
            disk_residents: Keep disk-tier blocks in VRAM too, read from the checkpoint on every fill, and prefer
                them over pinned blocks, whose RAM is then left to streamed blocks.

        Returns:
            Number of GPU-resident blocks allocated.
        """
        if device is not None:
            new_dev = torch.device(device)
            if new_dev != self._device and self._gpu_ready:
                self.release_gpu()
            self._device = new_dev
        if enable_timing is not None:
            self._enable_timing = enable_timing
        if not self._host_ready:
            self.set_pinned_budget(self._target_pinned_blocks, force=True)

        # Determine target resident block count
        target_resident = 0
        if cache_vram_gb < 0.0:
            # Auto-hybrid: inspect free VRAM on target device (including PyTorch's unused cached reserve)
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            effective_free = free_bytes + cached_unused + self.active_vram_bytes
            base_needed = 2 * self.slab_bytes + int(vram_headroom_gb * (1024 ** 3))
            spare = max(0, effective_free - base_needed)
            target_resident = min(self._n_layers, int(spare // self.slab_bytes))
            # If all blocks except 1 fit, check whether all N fit (saves a ring slot!)
            if target_resident == self._n_layers - 1:
                if effective_free >= self._n_layers * self.slab_bytes + int(vram_headroom_gb * (1024 ** 3)):
                    target_resident = self._n_layers
        elif cache_vram_gb > 0.0:
            budget_bytes = int(cache_vram_gb * (1024 ** 3))
            # Safety cap against actual free VRAM so manual_gb never OOMs
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            effective_free = free_bytes + cached_unused + self.active_vram_bytes
            safety_headroom = int(max(1.5, min(vram_headroom_gb, 2.0)) * (1024 ** 3))
            max_safe_spare = max(0, effective_free - (2 * self.slab_bytes + safety_headroom))
            safe_budget = min(budget_bytes, max_safe_spare)
            target_resident = min(self._n_layers, int(safe_budget // self.slab_bytes))

        ram_tier = [i for i in range(self._n_layers) if i not in self._disk_plans]
        disk_tier = [i for i in range(self._n_layers) if i in self._disk_plans]
        residents: set[int] = set()
        for tier in (disk_tier, ram_tier) if disk_residents else (ram_tier,):
            k = min(target_resident - len(residents), len(tier))
            residents |= {tier[j] for j in _compute_interleaved_resident_indices(len(tier), k)}
        target_resident = len(residents)

        # Fast path: already allocated with identical resident count
        if self._gpu_ready and len(self._resident_indices) == target_resident:
            if self._disk_order and self._reader is None:
                self._start_reader(0)
            return target_resident

        # Reconfigure cleanly if changing resident count
        if self._gpu_ready:
            self.release_gpu()

        self._resident_indices = residents
        self._stream_order = [i for i in range(self._n_layers) if i not in self._resident_indices]
        self._stream_pos = {idx: k for k, idx in enumerate(self._stream_order)}

        # Allocate ring slots (0 if all resident, 1 if 1 streamed, 2 otherwise)
        n_slots = min(2, len(self._stream_order))
        self._dev_slabs = [
            torch.empty(self.slab_bytes, dtype=torch.uint8, device=self._device)
            for _ in range(n_slots)
        ]
        self._slot_bindings = [self._slab_binding(slab) for slab in self._dev_slabs]

        # Allocate and populate interleaved resident GPU slabs, with active patches, before the reader starts
        self._resident_slabs = {}
        for idx in sorted(self._resident_indices):
            r_slab = torch.empty(self.slab_bytes, dtype=torch.uint8, device=self._device)
            self._resident_slabs[idx] = r_slab
            self._load_resident_base(idx)
            self._patch_resident(idx)
            self._bind_layer(idx, self._slab_binding(r_slab))
        self._resident_patched_fingerprint = self._active_patch_fingerprint

        self._dma_stream = torch.cuda.Stream(device=self._device)
        self._dma_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._comp_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._slot_loaded_idx = [-1] * max(n_slots, 1)
        self._slot_patched = [False] * max(n_slots, 1)
        self._start_slot = 0
        self._initialized_events = False
        self._gpu_ready = True
        self._disk_order = [i for i in self._stream_order if i in self._disk_plans]
        self._start_reader(0)
        return len(self._resident_indices)

    def release_gpu(self) -> None:
        """Free all GPU VRAM slabs while keeping pinned host slabs warm in CPU RAM."""
        if not self._gpu_ready:
            return
        self._stop_reader()
        try:
            torch.cuda.synchronize(self._device)
        except Exception:
            pass
        self._dev_slabs = []
        self._slot_bindings = []
        self._resident_slabs.clear()
        self._resident_dirty.clear()
        self._bind_host()
        self._resident_indices.clear()
        self._dma_done = []
        self._comp_done = []
        self._dma_stream = None
        self._slot_loaded_idx = [-1, -1]
        self._slot_patched = [False, False]
        self._start_slot = 0
        self._initialized_events = False
        self._resident_patched_fingerprint = None
        self._gpu_ready = False
        self._comp_events.clear()
        self._dma_events.clear()
        self._disk_read_ms.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release_disk_buffers(self) -> None:
        """Free GPU slabs plus disk-tier staging/side buffers and close the checkpoint handle.

        Pinned RAM slabs stay warm; disk buffers and handle are rebuilt lazily on the next `ensure_gpu_ready()`.
        """
        self.release_gpu()
        if self._disk_plans or self._staging or self._handle_box[0] is not None:
            self._disk_plans.clear()
            self._staging = []
            self._close_disk_handle()
            self._host_ready = False

    def release_all(self) -> None:
        """Free both GPU VRAM slabs and pinned host slabs."""
        self.release_gpu()
        # Layer modules may outlive the ring (object patches, closures): drop their views into host memory
        empty = [_as_binding(torch.empty(0, dtype=e.dtype), e.is_param) for e in self._entries]
        for i in range(self._n_layers):
            self._bind_layer(i, empty)
        self._host_slabs = []
        self._disk_plans.clear()
        self._src.clear()
        self._staging = []
        self._close_disk_handle()
        self._host_ready = False
        self._layer_patch_fns.clear()
        self._active_patch_fingerprint = None
        gc.collect()

    def set_layer_patches(
        self,
        fingerprint: Any,
        layer_patch_fns: dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]],
    ) -> None:
        """Bind active per-layer GPU patch callables (e.g. LoRAs) without mutating base host slabs.

        Args:
            fingerprint: Hashable identity for the current patch configuration (e.g. `patches_uuid`).
            layer_patch_fns: Mapping `layer_idx -> [(param_name, fn(weight_view))]`.
        """
        if fingerprint == self._active_patch_fingerprint and self._resident_patched_fingerprint == fingerprint:
            return

        resolved: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        for idx, items in layer_patch_fns.items():
            resolved_items = [(self._entry_by_name[name], fn) for name, fn in items if name in self._entry_by_name]
            if resolved_items:
                resolved[idx] = resolved_items

        self._layer_patch_fns = resolved
        self._active_patch_fingerprint = fingerprint
        # Invalidate any already-prefetched streamed slot so it gets freshly patched
        self._slot_loaded_idx = [-1] * len(self._slot_loaded_idx)
        self._slot_patched = [False] * len(self._slot_patched)
        if self._gpu_ready:
            self._sync_resident_patches()

    def _sync_resident_patches(self) -> None:
        """Bring GPU-resident blocks to base weights + active patches, reloading only blocks a patch changed."""
        todo = [i for i in sorted(self._resident_slabs) if i in self._resident_dirty or i in self._layer_patch_fns]
        if any(i in self._disk_plans and i in self._resident_dirty for i in todo):
            self._stop_reader()  # disk residents reload through its staging buffer; it restarts on the next read
        for idx in todo:
            if idx in self._resident_dirty:
                self._load_resident_base(idx)
            self._patch_resident(idx)
        self._resident_patched_fingerprint = self._active_patch_fingerprint

    def _load_resident_base(self, idx: int) -> None:
        """Copy block `idx`'s base weights into its resident slab; a disk block is read through staging buffer 0,
        so the reader must be stopped."""
        r_slab = self._resident_slabs[idx]
        plan = self._disk_plans.get(idx)
        if plan is None:
            r_slab.copy_(self._host_slabs[idx], non_blocking=False)
        else:
            self._read_block_runs(self._disk_handle, idx, plan.runs, self._staging[0])
            self._copy_staged(r_slab, plan, self._staging[0])
            torch.cuda.current_stream(self._device).synchronize()  # before the next read reuses staging 0
        self._resident_dirty.discard(idx)

    def _patch_resident(self, idx: int) -> None:
        patch_list = self._layer_patch_fns.get(idx)
        if not patch_list:
            return
        r_slab = self._resident_slabs[idx]
        with torch.inference_mode():
            for entry, fn in patch_list:
                fn(_materialize_entry_view(r_slab, entry))
        self._resident_dirty.add(idx)

    def reset_stats(self) -> None:
        self._step_count = 0
        self._comp_events.clear()
        self._dma_events.clear()
        self._disk_read_ms.clear()

    @property
    def pinned_host_bytes(self) -> int:
        """Pinned host RAM held by this ring: RAM-tier slabs, disk staging and side buffers."""
        return (
            sum(s.numel() for s in self._host_slabs if s is not None)
            + sum(s.numel() for s in self._staging)
            + sum(p.side.numel() for p in self._disk_plans.values() if p.side is not None)
        )

    def auto_timings(self) -> Optional[tuple[float, float]]:
        """Median compute and disk-read ms per block over the last run; None before a full step ran."""
        if len(self._comp_events) < self._n_layers:
            return None
        torch.cuda.synchronize(self._device)
        compute_ms = statistics.median(s.elapsed_time(e) for s, e in self._comp_events)
        read_ms = statistics.median(self._disk_read_ms) if self._disk_read_ms else self.probe_disk_read_ms()
        return None if read_ms is None else (compute_ms, read_ms)

    def probe_disk_read_ms(self) -> Optional[float]:
        """Time one unbuffered read of a file-backed block. Cached: a fully pinned ring never reads from disk."""
        if self._probe_read_ms is None and self._src:
            i = next(iter(self._src))
            built = _build_disk_plan([(self._src[i][e.name], e) for e in self._entries])
            if built is None:
                return None
            runs = built[0].runs
            # Unbuffered reads need a page-aligned buffer, not a pinned one; fault it in first or the read
            # measures page faults (~50% slower than into the reader's warm staging buffers)
            nbytes = sum(r[1] for r in runs)
            buf = mmap.mmap(-1, nbytes) if os.name == "nt" else mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE)
            buf = torch.frombuffer(buf, dtype=torch.uint8).zero_()
            try:
                handle = _open_unbuffered(built[1])
            except OSError:
                return None  # e.g. no O_DIRECT on this filesystem: disk streaming can't work here either
            try:
                t0 = time.perf_counter()
                self._read_block_runs(handle, i, runs, buf)
                self._probe_read_ms = (time.perf_counter() - t0) * 1000.0
            except OSError:
                return None
            finally:
                _close_unbuffered(handle)
        return self._probe_read_ms

    def _enqueue_prefetch(self, slot: int, layer_idx: int) -> None:
        assert self._dma_stream is not None
        self._slot_loaded_idx[slot] = -1
        self._slot_patched[slot] = False
        with torch.cuda.stream(self._dma_stream):
            self._dma_stream.wait_event(self._comp_done[slot])
            if self._enable_timing:
                ds = torch.cuda.Event(enable_timing=True)
                de = torch.cuda.Event(enable_timing=True)
                ds.record(self._dma_stream)
                self._copy_block_to(self._dev_slabs[slot], layer_idx)
                de.record(self._dma_stream)
                self._dma_events.append((ds, de))
            else:
                self._copy_block_to(self._dev_slabs[slot], layer_idx)
            self._dma_done[slot].record(self._dma_stream)
        self._slot_loaded_idx[slot] = layer_idx
        self._slot_patched[slot] = False

    def _copy_block_to(self, dst: torch.Tensor, layer_idx: int) -> None:
        """Enqueue block `layer_idx` -> `dst` on the current (DMA) stream."""
        host = self._host_slabs[layer_idx]
        if host is not None:
            dst.copy_(host, non_blocking=True)
            return
        plan = self._disk_plans[layer_idx]
        k = self._take_staged(layer_idx)
        self._copy_staged(dst, plan, self._staging[k])
        # The reader may refill staging k only after these copies have run
        freed = torch.cuda.Event()
        freed.record()
        self._free[k].put(freed)

    @staticmethod
    def _copy_staged(dst: torch.Tensor, plan: _DiskPlan, staging: torch.Tensor) -> None:
        for s_off, d_off, n in plan.parts:
            dst[d_off : d_off + n].copy_(staging[s_off : s_off + n], non_blocking=True)
        for s_off, d_off, n in plan.side_parts:
            dst[d_off : d_off + n].copy_(plan.side[s_off : s_off + n], non_blocking=True)

    @staticmethod
    def _read_block_runs(handle: int, idx: int, runs: list[tuple[int, int, int]], staging: torch.Tensor) -> None:
        base = staging.data_ptr()
        for f_off, nbytes, s_off in runs:
            got = _pread(handle, base + s_off, f_off, nbytes)
            # Only the sector-rounded tail of the last run may lie past EOF
            if got <= nbytes - _IO_ALIGN:
                raise OSError(f"short read of block {idx}: {got} of {nbytes} bytes at offset {f_off}")

    @staticmethod
    def _reader_loop(
        ring_ref: "weakref.ReferenceType[StrataRingModuleList]",
        pos: int,
        free: list[queue.SimpleQueue],
        staged: queue.SimpleQueue,
        stop: threading.Event,
    ) -> None:
        k = 0
        try:
            while True:
                ev = free[k].get()
                if ev is None or stop.is_set():
                    return
                ev.synchronize()
                ring = ring_ref()
                if ring is None or stop.is_set():
                    return
                idx = ring._disk_order[pos]
                staging = ring._staging[k]
                handle = ring._handle_box[0]
                runs = ring._disk_plans[idx].runs
                n_disk = len(ring._disk_order)
                del ring
                if handle is None:
                    return
                t0 = time.perf_counter()
                StrataRingModuleList._read_block_runs(handle, idx, runs, staging)
                read_ms = (time.perf_counter() - t0) * 1000.0
                del staging
                staged.put((k, idx, read_ms))
                k ^= 1
                pos = (pos + 1) % n_disk
        except BaseException as exc:
            staged.put((k, exc, 0.0))

    def _start_reader(self, pos: int) -> None:
        """Read disk-tier blocks in stream order, from `_disk_order[pos]`, two blocks ahead of their H2D copies."""
        if not self._disk_order:
            return
        self._free = [queue.SimpleQueue() for _ in self._staging]
        for q in self._free:
            q.put(torch.cuda.Event())
        self._staged: queue.SimpleQueue = queue.SimpleQueue()
        self._reader_stop = threading.Event()
        self._reader = threading.Thread(
            target=StrataRingModuleList._reader_loop,
            args=(weakref.ref(self), pos, self._free, self._staged, self._reader_stop),
            daemon=True,
        )
        self._reader_ctl[0] = self._reader_stop
        self._reader_ctl[1] = self._free
        self._reader_ctl[2] = self._reader
        self._reader.start()

    def _stop_reader(self) -> None:
        self._reader_ctl[0] = None
        self._reader_ctl[1] = None
        self._reader_ctl[2] = None
        if self._reader is None:
            return
        self._reader_stop.set()
        for q in self._free:
            q.put(None)
        self._reader.join()
        self._reader = None
        if self._dma_stream is not None:
            self._dma_stream.synchronize()

    def _take_staged(self, idx: int) -> int:
        if self._reader is None:
            self._start_reader(self._disk_order.index(idx))
        k, got, read_ms = self._staged.get()
        if got != idx:
            if isinstance(got, BaseException):
                self._stop_reader()
                raise got
            # Out-of-order request (e.g. new patches invalidated a prefetched slot): restart reads at idx
            self._stop_reader()
            self._start_reader(self._disk_order.index(idx))
            k, got, read_ms = self._staged.get()
            if isinstance(got, BaseException):
                self._stop_reader()
                raise got
        self._disk_read_ms.append(read_ms)
        return k

    def _apply_slot_patches(self, slot: int, layer_idx: int) -> None:
        if self._slot_patched[slot]:
            return
        patch_list = self._layer_patch_fns.get(layer_idx)
        self._slot_patched[slot] = True
        if not patch_list:
            return
        slab = self._dev_slabs[slot]
        with torch.inference_mode():
            for entry, fn in patch_list:
                fn(_materialize_entry_view(slab, entry))

    def __getitem__(self, idx: int | slice) -> _RingBlockCallable | list[_RingBlockCallable]:
        """Return lazy block proxy (or slice of proxies) with zero premature DMA."""
        return self._proxies[idx]

    def __iter__(self) -> Iterator[_RingBlockCallable]:
        """Yield lazy block proxies with zero premature DMA (safe for `list(self.blocks)`)."""
        return iter(self._proxies)

    def _exec_block(self, idx: int, args: tuple, kwargs: dict) -> Any:
        """Schedule async lookahead DMA and execute block `idx` on GPU."""
        if not self._gpu_ready:
            self.ensure_gpu_ready()

        compute_stream = torch.cuda.current_stream(self._device)
        if not self._initialized_events:
            for ev in self._comp_done:
                ev.record(compute_stream)
            self._initialized_events = True

        if idx == 0:
            self._step_count += 1

        m = len(self._stream_order)

        if idx in self._resident_indices:
            # Opportunistically prime the first streamed block while resident block 0 computes
            if idx == 0 and m > 0:
                first_idx = self._stream_order[0]
                slot0 = 0 if m == 1 else self._start_slot
                if self._slot_loaded_idx[slot0] != first_idx:
                    self._enqueue_prefetch(slot0, first_idx)
            return self._exec_resident(idx, args, kwargs)

        k = self._stream_pos[idx]

        if m == 1:
            if self._slot_loaded_idx[0] != idx:
                self._enqueue_prefetch(0, idx)
            compute_stream.wait_event(self._dma_done[0])
            return self._exec_streamed(0, idx, args, kwargs)

        # General 2-slot ping-pong ring (supports BOTH even and odd M!)
        cur = (self._start_slot + k) & 1
        nxt = (cur + 1) & 1

        if self._slot_loaded_idx[cur] != idx:
            self._enqueue_prefetch(cur, idx)

        # Wait for current block DMA to finish before patching/computing
        compute_stream.wait_event(self._dma_done[cur])

        out = self._exec_streamed(cur, idx, args, kwargs)

        # Cross-step lookahead prefetch into the OTHER slot (`nxt != cur` always holds!). Enqueued after
        # launching this block's compute so a host-side wait for a disk read overlaps the GPU work.
        next_idx = self._stream_order[(k + 1) % m]
        self._enqueue_prefetch(nxt, next_idx)

        # Advance start slot after last streamed block so odd M finds stream_order[0] already prefetched!
        if k == m - 1:
            self._start_slot = (self._start_slot + m) & 1

        return out

    def _exec_resident(self, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        blk = self._layers[idx]
        if self._enable_timing:
            cs = torch.cuda.Event(enable_timing=True)
            ce = torch.cuda.Event(enable_timing=True)
            cs.record(compute_stream)
            out = blk(*args, **kwargs)
            ce.record(compute_stream)
            self._comp_events.append((cs, ce))
            return out
        return blk(*args, **kwargs)

    def _exec_streamed(self, slot: int, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        blk = self._layers[idx]
        self._bind_layer(idx, self._slot_bindings[slot])
        if self._enable_timing:
            cs = torch.cuda.Event(enable_timing=True)
            ce = torch.cuda.Event(enable_timing=True)
            cs.record(compute_stream)
            if self._layer_patch_fns:
                self._apply_slot_patches(slot, idx)
            out = blk(*args, **kwargs)
            ce.record(compute_stream)
            self._comp_events.append((cs, ce))
        else:
            if self._layer_patch_fns:
                self._apply_slot_patches(slot, idx)
            out = blk(*args, **kwargs)
        self._comp_done[slot].record(compute_stream)
        return out

    def get_stats(self, wall_sampling_s: float) -> dict[str, Any]:
        if not self._gpu_ready and not self._comp_events:
            return {
                "num_layers": self._n_layers,
                "resident_blocks": len(self._resident_indices),
                "streamed_blocks": len(self._stream_order),
                "steps_executed": self._step_count,
                "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
                "total_model_gb": round(self.total_gb, 2),
                "pack_s": round(self.pack_s, 2),
            }
        torch.cuda.synchronize(self._device)
        comp_ms = [s.elapsed_time(e) for s, e in self._comp_events]
        dma_ms = [s.elapsed_time(e) for s, e in self._dma_events]
        avg_comp = sum(comp_ms) / max(len(comp_ms), 1)
        avg_dma = sum(dma_ms) / max(len(dma_ms), 1)
        total_blocks = max(len(comp_ms), 1)
        ms_per_block_wall = (wall_sampling_s * 1000.0) / total_blocks
        exposed = max(0.0, ms_per_block_wall - avg_comp)
        hidden_pct = (
            100.0
            if not dma_ms
            else max(0.0, min(100.0, (1.0 - exposed / max(avg_dma, 1e-6)) * 100.0))
        )
        return {
            "num_layers": self._n_layers,
            "resident_blocks": len(self._resident_indices),
            "streamed_blocks": len(self._stream_order),
            "steps_executed": self._step_count,
            "total_block_calls": len(comp_ms),
            "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
            "total_model_gb": round(self.total_gb, 2),
            "ring_vram_mb": round(self.active_vram_bytes / (1024 ** 2), 1),
            "pack_s": round(self.pack_s, 2),
            "avg_dma_ms": round(avg_dma, 3),
            "avg_compute_ms": round(avg_comp, 3),
            "ms_per_block_wall": round(ms_per_block_wall, 3),
            "exposed_dma_ms": round(exposed, 3),
            "hidden_dma_pct": round(hidden_pct, 1),
        }
