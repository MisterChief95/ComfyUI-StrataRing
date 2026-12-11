"""Unit & real-ComfyUI E2E tests for ComfyUI-StrataRing."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))
sys.path.insert(0, str(REPO_ROOT.parent.parent))  # ComfyUI root, for comfy.lora

from importlib import import_module

ring_mod = import_module(f"{REPO_ROOT.name}.ring_streamer")
StrataRingModuleList = ring_mod.StrataRingModuleList


class _ToyBlock(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=True)
        self.fc2 = nn.Linear(dim * 2, dim, bias=True)
        self.register_buffer("scale", torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h) * self.scale


def _run_reference(blocks: nn.ModuleList, x: torch.Tensor, steps: int = 4) -> torch.Tensor:
    h = x
    for _ in range(steps):
        for blk in blocks:
            h = blk(h)
    return h


def test_pure_and_hybrid_parity_even_and_odd() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)

    for n_layers in (7, 8):  # both odd and even!
        ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
        ref_gpu = copy.deepcopy(ref_blocks).to(device)
        with torch.inference_mode():
            y_ref = _run_reference(ref_gpu, x, steps=4)

        ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=True)

        # Test pure ring (0 resident), interleaved hybrid (2, 3, n-1 resident), and full resident (n)
        for num_res in (0, 2, 3, n_layers - 1, n_layers):
            cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
            actual_res = ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
            assert actual_res == num_res, f"Expected {num_res} resident, got {actual_res}"
            ring.reset_stats()
            with torch.inference_mode():
                h = x
                for _ in range(4):
                    for blk in ring:
                        h = blk(h)
            max_diff = (h - y_ref).abs().max().item()
            assert max_diff == 0.0, f"Parity mismatch (N={n_layers}, res={num_res}): max_diff={max_diff}"

        # Test indexed access __getitem__
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            h = x
            for _ in range(4):
                for i in range(len(ring)):
                    h = ring[i](h)
        max_diff = (h - y_ref).abs().max().item()
        assert max_diff == 0.0, f"Indexed parity mismatch (N={n_layers}): max_diff={max_diff}"

        # Test release_gpu() + re-acquire
        ring.release_gpu()
        assert ring.active_vram_bytes == 0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            h = x
            for _ in range(4):
                for blk in ring:
                    h = blk(h)
        assert (h - y_ref).abs().max().item() == 0.0
        ring.release_all()

    print("PASS: test_pure_and_hybrid_parity_even_and_odd (even & odd N, 0..N resident, __getitem__, release/reacquire)")


def test_immutable_base_and_lora_switching() -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    n_layers = 6

    ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_base_gpu = copy.deepcopy(ref_blocks).to(device)
    with torch.inference_mode():
        y_base = _run_reference(ref_base_gpu, x, steps=3)

    # Create deterministic low-rank LoRA deltas on fc1.weight for every block
    deltas = {}
    ref_lora_gpu = copy.deepcopy(ref_blocks).to(device)
    for i in range(n_layers):
        up = torch.randn(512, 8, device=device, dtype=torch.float32) * 0.05
        down = torch.randn(8, 256, device=device, dtype=torch.float32) * 0.05
        deltas[i] = (up, down)
        with torch.inference_mode():
            w = ref_lora_gpu[i].fc1.weight.data
            w.copy_((w.float() + up @ down).to(w.dtype))
    with torch.inference_mode():
        y_lora = _run_reference(ref_lora_gpu, x, steps=3)

    assert (y_lora - y_base).abs().max().item() > 0.01

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=False)
    for num_res in (0, 2, n_layers - 1, n_layers):
        cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)

        # 1. Bind LoRA patches
        patch_fns = {}
        for i, (up, down) in deltas.items():
            def _mk(u, d):
                def _fn(w_view):
                    w_view.copy_((w_view.float() + u @ d).to(w_view.dtype))
                return _fn
            patch_fns[i] = [("fc1.weight", _mk(up, down))]

        ring.set_layer_patches("lora_v1", patch_fns)
        with torch.inference_mode():
            h = x
            for _ in range(3):
                for blk in ring:
                    h = blk(h)
        diff_lora = (h - y_lora).abs().max().item()
        assert diff_lora == 0.0, f"LoRA parity mismatch (res={num_res}): {diff_lora}"

        # 2. Remove LoRA -> must return bit-exact base weights!
        ring.set_layer_patches("base_clean", {})
        with torch.inference_mode():
            h = x
            for _ in range(3):
                for blk in ring:
                    h = blk(h)
        diff_base = (h - y_base).abs().max().item()
        assert diff_base == 0.0, f"Post-unpatch base parity mismatch (res={num_res}): {diff_base}"

    # Verify state_dict() exposes all N block parameters for ComfyUI LoraLoader discovery
    sd = ring.state_dict()
    assert f"{n_layers - 1}.fc1.weight" in sd, "state_dict missing last block key!"
    assert (sd["0.fc1.weight"] - ref_blocks[0].fc1.weight.data).abs().max().item() == 0.0

    ring.release_all()
    print("PASS: test_immutable_base_and_lora_switching (exact 0.0 diff with & without LoRA across all cache modes + state_dict)")


def test_minimax_h3_ltx2_prefetch_queue_pattern():
    """Verify ComfyUI MiniMax H3 / LTX-2 `make_prefetch_queue(list(self.blocks))` triggers ZERO premature DMA."""
    torch.manual_seed(99)
    n_layers, dim = 7, 128
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
        y_ref = x
        for _ in range(2):
            for blk in ref_gpu:
                y_ref = blk(y_ref)
        del ref_gpu

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=True)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)
    ring.reset_stats()

    # Exact MiniMax H3 / LTX-2 pattern: list(self.blocks) + root.modules() BEFORE loop!
    with torch.inference_mode():
        h = x
        for _ in range(2):
            queue = list(ring)
            assert len(queue) == n_layers
            for root in queue:
                assert list(root.modules()) == []
            assert len(ring._dma_events) == 0 or ring._step_count == 1
            for i, blk in enumerate(ring):
                assert blk is queue[i]
                h = blk(h)

    diff = (h - y_ref).abs().max().item()
    assert diff == 0.0, f"MiniMax/LTX-2 pattern parity mismatch: {diff}"
    assert ring._step_count == 2, f"Expected 2 steps, got {ring._step_count}"
    ring.release_all()
    print("PASS: test_minimax_h3_ltx2_prefetch_queue_pattern (0 premature DMA, exact 0.0 diff)")


def test_quantized_tensor_int8_convrot_parity_and_lora():
    """Verify QuantizedTensor (int8_convrot / fp8 / nvfp4) zero-copy slab packing, streaming, and LoRA baked in by
    requantizing the slot in place (quantized kernels keep receiving a quantized weight)."""
    from dataclasses import dataclass, replace

    @dataclass
    class _FakeInt8Params:
        scale: torch.Tensor
        orig_dtype: torch.dtype
        orig_shape: tuple[int, ...]
        convrot: bool = True
        convrot_groupsize: int = 256

    class _FakeQuantizedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, qdata: torch.Tensor, layout_cls: str, params: _FakeInt8Params):
            return torch.Tensor._make_wrapper_subclass(
                cls, params.orig_shape, device=qdata.device, dtype=params.orig_dtype, requires_grad=False
            )

        def __init__(self, qdata: torch.Tensor, layout_cls: str, params: _FakeInt8Params):
            self._qdata = qdata
            self._layout_cls = layout_cls
            self._params = params

        def dequantize(self) -> torch.Tensor:
            return self._qdata.to(self._params.orig_dtype) * self._params.scale.to(self._params.orig_dtype)

        def requantize_from_float(self, w: torch.Tensor, scale: str, stochastic_rounding: int) -> "_FakeQuantizedTensor":
            s = w.float().abs().amax(dim=1, keepdim=True) / 127
            q = (w.float() / s).round().clamp(-127, 127).to(torch.int8)
            return type(self)(q, self._layout_cls, replace(self._params, scale=s))

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                # Like comfy_kitchen: detach shares qdata but clones the params tensors
                t = args[0]
                return cls(t._qdata, t._layout_cls, replace(t._params, scale=t._params.scale.clone()))
            if func is torch.ops.aten.copy_.default:
                dst, src = args[0], args[1]
                dst._qdata.copy_(src._qdata)
                dst._params.scale.copy_(src._params.scale)
                return dst
            raise NotImplementedError(func)

    class _QuantLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            q = torch.randint(-100, 100, (out_f, in_f), dtype=torch.int8)
            s = (torch.rand(out_f, 1, dtype=torch.float32) * 0.02 + 0.001)
            params = _FakeInt8Params(scale=s, orig_dtype=torch.bfloat16, orig_shape=(out_f, in_f))
            self.weight = nn.Parameter(_FakeQuantizedTensor(q, "TensorWiseINT8Layout", params), requires_grad=False)
            self.weight_function: list = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert not self.weight_function
            return torch.nn.functional.linear(x, self.weight.dequantize())

    class _QuantBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim, dtype=torch.bfloat16)
            self.fc1 = _QuantLinear(dim, dim * 2)
            self.fc2 = _QuantLinear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    torch.manual_seed(123)
    n_layers, dim = 5, 128
    ref_blocks = nn.ModuleList([_QuantBlock(dim) for _ in range(n_layers)])
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)

    # Compute GPU reference without LoRA
    with torch.inference_mode():
        y_ref = x
        for _ in range(2):
            for blk in ref_blocks:
                # Move block tensors manually to GPU for ref
                blk_gpu = _QuantBlock(dim)
                blk_gpu.norm.weight.data.copy_(blk.norm.weight.data)
                blk_gpu.norm.bias.data.copy_(blk.norm.bias.data)
                blk_gpu.norm.to("cuda")
                for attr in ("fc1", "fc2"):
                    src_w = getattr(blk, attr).weight.data
                    p = _FakeInt8Params(
                        scale=src_w._params.scale.cuda(),
                        orig_dtype=torch.bfloat16,
                        orig_shape=src_w._params.orig_shape,
                    )
                    getattr(blk_gpu, attr).weight = nn.Parameter(
                        _FakeQuantizedTensor(src_w._qdata.cuda(), "TensorWiseINT8Layout", p),
                        requires_grad=False,
                    )
                y_ref = blk_gpu(y_ref)

    ring = StrataRingModuleList(ref_blocks, device="cuda", enable_timing=True)
    assert ring.has_quantized_weights is True
    for num_res in (0, 2, n_layers):
        cache_gb = 0.0 if num_res == 0 else (num_res * ring.slab_bytes + 4096) / (1024 ** 3)
        ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for blk in ring:
                    h = blk(h)
        diff = (h - y_ref).abs().max().item()
        assert diff == 0.0, f"QuantizedTensor parity mismatch (res={num_res}): {diff}"

    # LoRA is applied to the dequantized weight and requantized into the slot in place, in every cache mode
    delta = torch.full((dim * 2, dim), 0.005, device="cuda", dtype=torch.bfloat16)

    def requant_lora(qt):
        w = qt.dequantize()
        w.add_(delta)
        qt.copy_(qt.requantize_from_float(w, scale="recalculate", stochastic_rounding=0))

    lora_outs = []
    for num_res in (0, n_layers):
        cache_gb = 0.0 if num_res == 0 else (num_res * ring.slab_bytes + 4096) / (1024 ** 3)
        ring.release_gpu()
        ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
        ring.set_layer_patches(("q_lora", num_res), {0: [("fc1.weight", requant_lora)]})
        with torch.inference_mode():
            h_lora = x
            for _ in range(2):
                for blk in ring:
                    h_lora = blk(h_lora)
        lora_outs.append(h_lora)
    assert (lora_outs[0] - y_ref).abs().max().item() > 0.0, "Quantized LoRA had no effect!"
    assert torch.equal(lora_outs[0], lora_outs[1]), "Quantized LoRA differs between streamed and resident blocks"

    ring.set_layer_patches("q_clean", {})
    with torch.inference_mode():
        h_restored = x
        for _ in range(2):
            for blk in ring:
                h_restored = blk(h_restored)
    assert (h_restored - y_ref).abs().max().item() == 0.0, "Quantized unpatch did not restore exact base!"
    ring.release_all()
    print("PASS: test_quantized_tensor_int8_convrot_parity_and_lora (exact 0.0 diff + requantized LoRA, streamed == resident)")


def test_streamed_large_lora_zero_vram_parity() -> None:
    """Streamed (CPU-resident) and GPU-staged LoRA patches both match ComfyUI's `calculate_weight` exactly."""
    import comfy.lora
    from comfy.weight_adapter.lora import LoRAAdapter

    nodes_mod = import_module(f"{REPO_ROOT.name}.nodes")
    torch.manual_seed(777)
    device = torch.device("cuda")
    ring = StrataRingModuleList(nn.ModuleList([_ToyBlock(256).to(torch.bfloat16) for _ in range(4)]), device=device, enable_timing=False)
    w_base = torch.randn(512, 256, device=device, dtype=torch.bfloat16)
    up = torch.randn(512, 32, dtype=torch.bfloat16) * 0.05
    down = torch.randn(32, 256, dtype=torch.bfloat16) * 0.05
    plist = [(0.8, LoRAAdapter(set(), (up, down, 16.0, None, None, None)), 1.0, None, None)]
    key = "diffusion_model.blocks.0.fc1.weight"

    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    streamed = nodes_mod._compile_layer_patch_fns("blocks", ring, {key: plist}, device, max_gpu_lora_mb=0.0)[0][0][1]
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == mem_before, "streamed LoRA must not stay resident in VRAM"
    staged = nodes_mod._compile_layer_patch_fns("blocks", ring, {key: plist}, device, max_gpu_lora_mb=1024.0)[0][0][1]

    ref = comfy.lora.calculate_weight(plist, w_base.clone(), key, intermediate_dtype=torch.bfloat16)
    w1, w2 = w_base.clone(), w_base.clone()
    with torch.inference_mode():
        streamed(w1)
        staged(w2)
    assert not torch.equal(ref, w_base), "LoRA patch had no effect"
    assert torch.equal(w1, ref) and torch.equal(w2, ref), "LoRA patch differs from ComfyUI's calculate_weight"
    ring.release_all()
    print("PASS: test_streamed_large_lora_zero_vram_parity (0 B resident VRAM, streamed == staged == calculate_weight)")


def test_aimdo_c_pointer_not_duplicated() -> None:
    """Verify DynamicVRAM/aimdo transient handles (_v, _pin_state) are stripped before deepcopy (no double-free)."""
    freed_ptrs: set[int] = set()
    double_frees: list[int] = []

    class _FakeAimdoVBAR:
        def __init__(self, ptr: int):
            self._ptr = ptr

        def __del__(self):
            ptr = getattr(self, "_ptr", 0)
            if ptr:
                if ptr in freed_ptrs:
                    double_frees.append(ptr)
                freed_ptrs.add(ptr)
                self._ptr = 0

    blocks = nn.ModuleList([_ToyBlock(64).to(torch.bfloat16) for _ in range(4)])
    for i, blk in enumerate(blocks):
        blk.fc1._v = (_FakeAimdoVBAR(1000 + i), 0, 1024)
        blk.fc1._pin_state = {"fake": _FakeAimdoVBAR(2000 + i)}
        blk.fc1.comfy_cast_weights = False

    ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
    assert ring.is_pinned_dma is True
    assert list(ring.modules()) == [ring], f"Layer modules leaked into _modules: {list(ring._modules.keys())}"
    assert list(ring.parameters()) == [], "Parameters leaked into ring.parameters()!"
    for blk in ring._layers:
        assert not hasattr(blk.fc1, "_v") and not hasattr(blk.fc1, "_pin_state")
        assert blk.fc1.comfy_cast_weights is True

    ring.release_all()
    del ring, blocks
    import gc
    gc.collect()
    assert not double_frees, f"Detected double-free of aimdo C pointers: {double_frees}"
    print("PASS: test_aimdo_c_pointer_not_duplicated (0 double-frees, comfy_cast_weights=True, PINNED_DMA verified)")


def test_disk_tier_parity() -> None:
    """Blocks streamed from a file with unbuffered reads must match the reference bit-for-bit."""
    import os
    import tempfile
    import types

    torch.manual_seed(7)
    device = torch.device("cuda")
    dim = 1024  # fc1/fc2 weights are 4 MB, above the disk-streaming threshold
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    for n_layers in (5, 6):
        ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
        with torch.inference_mode():
            y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=3)

        for max_pinned in (0, 2):
            # Write every tensor in reverse order at sector-misaligned offsets, like a real checkpoint
            blocks = copy.deepcopy(ref_blocks)
            tensors = [t for blk in blocks for t in list(blk.parameters()) + list(blk.buffers())]
            fd, path = tempfile.mkstemp(suffix=".bin")
            offsets = []
            with os.fdopen(fd, "wb") as f:
                for t in reversed(tensors):
                    f.write(b"\0" * 112)
                    offsets.append(f.tell())
                    f.write(t.detach().contiguous().view(torch.uint8).numpy().tobytes())
                f.write(b"\0" * 4096)
            f = open(path, "rb")
            if os.name == "nt":
                import msvcrt
                file_ref = msvcrt.get_osfhandle(f.fileno())
            else:
                file_ref = f.fileno()
            for t, off in zip(reversed(tensors), offsets):
                t.data.untyped_storage()._comfy_tensor_file_slice = types.SimpleNamespace(
                    file_ref=file_ref, offset=off, size=t.numel() * t.element_size()
                )

            ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=max_pinned)
            assert len(ring._disk_plans) == n_layers - max_pinned
            assert f"{n_layers - 1}.fc1.weight" in ring.state_dict()
            for num_res in (0, 2):
                cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res else 0.0
                assert ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb) == min(num_res, max_pinned)
                for _ in range(2):  # second pass reuses the reader's cross-generation lookahead
                    with torch.inference_mode():
                        h = x
                        for _ in range(3):
                            for blk in ring:
                                h = blk(h)
                    diff = (h - y_ref).abs().max().item()
                    assert diff == 0.0, f"Disk-tier mismatch (N={n_layers}, pinned={max_pinned}, res={num_res}): {diff}"
                # New patches invalidate prefetched slots -> out-of-order request restarts the reader
                ring.set_layer_patches("noop", {})
                with torch.inference_mode():
                    h = x
                    for _ in range(3):
                        for blk in ring:
                            h = blk(h)
                assert (h - y_ref).abs().max().item() == 0.0
                ring.set_layer_patches(None, {})
                ring.release_gpu()
            # Re-tier the packed ring: all pinned, then back to mostly disk
            for retier, n_disk in ((None, 0), (1, n_layers - 1)):
                ring.set_pinned_budget(retier)
                assert len(ring._disk_plans) == n_disk
                assert sum(s is None for s in ring._host_slabs) == n_disk
                ring.ensure_gpu_ready(device=device)
                with torch.inference_mode():
                    h = x
                    for _ in range(3):
                        for blk in ring:
                            h = blk(h)
                assert (h - y_ref).abs().max().item() == 0.0, f"Re-tier mismatch (N={n_layers}, budget={retier})"
                ring.release_gpu()
            ring.release_all()
            f.close()
            os.remove(path)
    print("PASS: test_disk_tier_parity (all-disk & mixed tiers, re-tiering, VRAM residents, reader restart, exact 0.0 diff)")


def test_per_layer_object_patches() -> None:
    """ComfyUI-style object patches on `blocks.N.*`, built from module references taken before or after
    packing (like H3 Optimizations), must run on layer N's own weights in every cache mode."""
    import torch.nn.functional as F

    torch.manual_seed(5)
    device = torch.device("cuda")
    x = torch.randn(4, 256, device=device)
    ref_blocks = nn.ModuleList([_ToyBlock() for _ in range(5)])

    def make_patches(blk, idx):
        # Patched forwards read the block's weights at call time, like H3's memory and attention patches
        fc1 = blk.fc1
        return {
            f"{idx}.forward": lambda h: h + blk.fc2(F.gelu(blk.fc1(blk.norm(h)))) * blk.scale + idx,
            f"{idx}.fc1.forward": lambda h: F.linear(h, fc1.weight, fc1.bias) + 0.5 * idx,
        }

    def set_attr(obj, key, value):  # comfy.utils.set_attr
        *path, leaf = key.split(".")
        for name in path:
            obj = getattr(obj, name)
        setattr(obj, leaf, value)

    gpu_ref = copy.deepcopy(ref_blocks).to(device)
    for i, blk in enumerate(gpu_ref):
        for key, fn in make_patches(blk, i).items():
            set_attr(gpu_ref, key, fn)
    with torch.inference_mode():
        y_ref = _run_reference(gpu_ref, x, steps=2)

    for order in ("before_pack", "after_pack"):
        blocks = copy.deepcopy(ref_blocks)
        patches = {} if order == "after_pack" else {k: v for i, b in enumerate(blocks) for k, v in make_patches(b, i).items()}
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False)
        if order == "after_pack":
            patches = {k: v for i, b in enumerate(ring) for k, v in make_patches(b, i).items()}
        for key, fn in patches.items():
            set_attr(ring, key, fn)
        for num_res in (0, 2, 5):
            cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res else 0.0
            ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
            with torch.inference_mode():
                h = x
                for _ in range(2):
                    for blk in ring:
                        h = blk(h)
            diff = (h - y_ref).abs().max().item()
            assert diff == 0.0, f"Object patch mismatch ({order}, resident={num_res}): {diff}"
            ring.release_gpu()
        # At rest each layer shows its own real weights (H3 inspects formats before sampling)
        assert torch.equal(ring._layers[3].fc1.weight, ref_blocks[3].fc1.weight)
        assert ring[3].fc1 is ring._layers[3].fc1
        ring.release_all()
    print("PASS: test_per_layer_object_patches (blocks.N patches from pre/post-pack refs, 0/2/all resident, exact 0.0 diff)")


def test_packs_in_model_dtype() -> None:
    """Tensors stored in another dtype than the model's (e.g. an fp16 bias in a fp32/bf16 model) are packed in the
    `{name}_comfy_model_dtype` ComfyUI archives on the module, matching ComfyUI's own weight cast."""
    torch.manual_seed(9)
    device = torch.device("cuda")
    x = torch.randn(4, 256, device=device)
    ref_blocks = nn.ModuleList([_ToyBlock() for _ in range(5)])
    for blk in ref_blocks:
        blk.fc1.bias.data = blk.fc1.bias.data.half().float()
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    blocks = copy.deepcopy(ref_blocks)
    for blk in blocks:
        blk.fc1.bias = nn.Parameter(blk.fc1.bias.data.half(), requires_grad=False)
        blk.fc1.bias_comfy_model_dtype = torch.float32
    ring = StrataRingModuleList(blocks, device=device, enable_timing=False)
    ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
    with torch.inference_mode():
        y = _run_reference(ring, x, steps=2)
    assert torch.equal(y, y_ref), f"model dtype mismatch: {(y - y_ref).abs().max().item()}"
    ring.release_all()
    print("PASS: test_packs_in_model_dtype (fp16-stored bias packed as model fp32, exact 0.0 diff)")


def _make_file_backed_blocks(ref_blocks: nn.ModuleList):
    """Write every tensor in `ref_blocks` to a temp file and attach `_comfy_tensor_file_slice` tags."""
    import os
    import tempfile
    import types

    blocks = copy.deepcopy(ref_blocks)
    tensors = [t for blk in blocks for t in list(blk.parameters()) + list(blk.buffers())]
    fd, path = tempfile.mkstemp(suffix=".bin")
    offsets = []
    with os.fdopen(fd, "wb") as f:
        for t in reversed(tensors):
            f.write(b"\0" * 112)
            offsets.append(f.tell())
            f.write(t.detach().contiguous().view(torch.uint8).numpy().tobytes())
        f.write(b"\0" * 4096)
    f = open(path, "rb")
    if os.name == "nt":
        import msvcrt

        file_ref = msvcrt.get_osfhandle(f.fileno())
    else:
        file_ref = f.fileno()
    for t, off in zip(reversed(tensors), offsets):
        t.data.untyped_storage()._comfy_tensor_file_slice = types.SimpleNamespace(
            file_ref=file_ref, offset=off, size=t.numel() * t.element_size()
        )
    return blocks, f, path


def test_finalizer_cleans_handle_reader_and_layers() -> None:
    """Dropping a disk-streaming ring without calling release_gpu/release_all must GC cleanly,
    stop its reader thread, close the unbuffered file handle, unbind layer views, and fail dead proxies clearly."""
    import gc
    import os
    import weakref

    torch.manual_seed(11)
    device = torch.device("cuda")
    ref_blocks = nn.ModuleList([_ToyBlock(1024).to(torch.bfloat16) for _ in range(4)])
    blocks, f, path = _make_file_backed_blocks(ref_blocks)
    try:
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=0)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        ring_ref = weakref.ref(ring)
        blk0 = ring._layers[0]
        proxy0 = ring[0]
        reader = ring._reader
        handle = ring._disk_handle
        assert reader is not None and reader.is_alive()
        assert handle is not None

        del ring, blocks
        gc.collect()
        assert ring_ref() is None, "StrataRingModuleList was kept alive (reader thread or proxy cycle)!"
        assert not reader.is_alive(), "Finalizer did not stop the disk reader thread!"
        assert blk0.fc1.weight.numel() == 0, "Finalizer did not unbind layer weight views!"

        # Dead proxy must raise a clear RuntimeError instead of AttributeError on NoneType
        for op in (lambda: proxy0(torch.empty(0)), lambda: proxy0.fc1):
            try:
                op()
                raise AssertionError("Dead proxy should have raised RuntimeError")
            except RuntimeError as exc:
                assert "StrataRing" in str(exc), f"Unexpected error message: {exc}"

        # Unbuffered handle must be closed
        probe = torch.empty(4096, dtype=torch.uint8)
        try:
            ring_mod._pread(handle, probe.data_ptr(), 0, 4096)
            raise AssertionError("Expected OSError on closed unbuffered handle")
        except OSError:
            pass
    finally:
        f.close()
        os.remove(path)
    print("PASS: test_finalizer_cleans_handle_reader_and_layers (GC stops reader, closes handle, unbinds layers, dead proxy error)")


def test_disk_reader_error_recovery() -> None:
    """After a transient disk read error with GPU still ready, the next run must restart the reader instead of hanging."""
    import os

    torch.manual_seed(13)
    device = torch.device("cuda")
    dim = 1024
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(4)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    blocks, f, path = _make_file_backed_blocks(ref_blocks)
    try:
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=0)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        ring._stop_reader()  # restart under patched _pread so the first read deterministically fails

        orig_pread = ring_mod._pread
        failed = [False]

        def flaky_pread(h, ptr, off, nbytes):
            if not failed[0]:
                failed[0] = True
                raise OSError("simulated transient read failure")
            return orig_pread(h, ptr, off, nbytes)

        ring_mod._pread = flaky_pread
        try:
            ring._start_reader(0)
            try:
                with torch.inference_mode():
                    ring[0](x)
                raise AssertionError("Expected simulated OSError from disk reader")
            except OSError as exc:
                assert "simulated" in str(exc)
        finally:
            ring_mod._pread = orig_pread

        assert ring._gpu_ready is True
        assert ring._reader is None, "Reader should be reset after error"

        # Immediately run without calling release_gpu() or ensure_gpu_ready(): reader must auto-restart
        with torch.inference_mode():
            y = _run_reference(ring, x, steps=2)
        assert (y - y_ref).abs().max().item() == 0.0, "Post-error recovery parity mismatch!"
        assert ring._reader is not None and ring._reader.is_alive()
        ring.release_all()
    finally:
        f.close()
        os.remove(path)
    print("PASS: test_disk_reader_error_recovery (recovers & restarts reader cleanly without hang, exact 0.0 diff)")


def test_rebind_and_release_disk_buffers() -> None:
    """Verify `rebind_streamed_to_host()` and `release_disk_buffers()` with lazy rebuilding."""
    import os

    torch.manual_seed(17)
    device = torch.device("cuda")
    dim = 1024
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(5)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    # 1. Hybrid run with rebind_streamed_to_host() (simulating free_vram_after_sampling=False)
    blocks, f, path = _make_file_backed_blocks(ref_blocks)
    try:
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=None)
        cache_gb = (2 * ring.slab_bytes + 4096) / (1024 ** 3)
        assert ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb) == 2
        with torch.inference_mode():
            y1 = _run_reference(ring, x, steps=2)
        assert (y1 - y_ref).abs().max().item() == 0.0
        ring.rebind_streamed_to_host()
        for idx in ring._stream_order:
            assert ring._layers[idx].fc1.weight.device.type == "cpu"
            assert torch.equal(ring._layers[idx].fc1.weight, ref_blocks[idx].fc1.weight)
        for idx in ring._resident_indices:
            assert ring._layers[idx].fc1.weight.device.type == "cuda"
        # Next run still works bit-exact with residents still on GPU
        with torch.inference_mode():
            y2 = _run_reference(ring, x, steps=2)
        assert (y2 - y_ref).abs().max().item() == 0.0

        # 2. release_disk_buffers() on disk-tier ring drops staging/plans/handle and rebuilds lazily
        ring.set_pinned_budget(0)
        assert len(ring._disk_plans) == 5 and ring._disk_handle is not None and len(ring._staging) == 2
        ring.release_disk_buffers()
        assert ring._host_ready is False
        assert ring._disk_handle is None and not ring._staging and not ring._disk_plans
        assert ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0) == 0
        assert ring._host_ready is True and ring._disk_handle is not None and len(ring._disk_plans) == 5
        with torch.inference_mode():
            y4 = _run_reference(ring, x, steps=2)
        assert (y4 - y_ref).abs().max().item() == 0.0
        ring.release_all()
    finally:
        f.close()
        os.remove(path)
    print("PASS: test_rebind_and_release_disk_buffers (rebind_streamed_to_host, release_disk_buffers, exact 0.0 diff)")


def test_hardening() -> None:
    """Verify __getattr__ bounds/ASCII, negative max_pinned_blocks clamp, mixed model_dtype rejection,
    and zero-byte side buffer guard."""
    import types

    torch.manual_seed(19)
    device = torch.device("cuda")
    ref_blocks = nn.ModuleList([_ToyBlock(128).to(torch.bfloat16) for _ in range(4)])

    # Mixed target model_dtype across blocks must be rejected by inspect_homogeneous_module_list
    mixed = copy.deepcopy(ref_blocks)
    mixed[0].fc1.bias_comfy_model_dtype = torch.float32
    mixed[1].fc1.bias_comfy_model_dtype = torch.bfloat16
    assert ring_mod.inspect_homogeneous_module_list(mixed, min_blocks=2, min_total_bytes=0) is None

    # Negative max_pinned_blocks clamps to 0 without skipping initialization
    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=False, max_pinned_blocks=-1)
    assert ring.max_pinned_blocks == 0
    assert ring._host_ready is True

    # __getattr__ raises AttributeError (not IndexError/ValueError) on out-of-range or non-ASCII digits
    assert getattr(ring, "0") is ring._layers[0]
    assert not hasattr(ring, "999")
    assert not hasattr(ring, "²")

    # Zero-byte side buffer guard in _build_disk_plan
    big = torch.zeros(1024, 1024, dtype=torch.bfloat16)
    big.untyped_storage()._comfy_tensor_file_slice = types.SimpleNamespace(
        file_ref=1, offset=4096, size=big.numel() * big.element_size()
    )
    empty_t = torch.empty(0, dtype=torch.bfloat16)
    e_big = ring_mod._SlabEntry("w", big.shape, big.dtype, 0, big.numel() * big.element_size(), True)
    e_empty = ring_mod._SlabEntry("b", empty_t.shape, empty_t.dtype, e_big.nbytes, 0, False)
    plan, fref = ring_mod._build_disk_plan([(big, e_big), (empty_t, e_empty)])
    assert fref == 1 and plan.side is None and plan.side_parts == []

    ring.release_all()
    print("PASS: test_hardening (bounds/ASCII, clamp, dtype check, 0B side)")


def test_auto_pinned_blocks_rule() -> None:
    """The auto_pinned_ram decision: rule, ceiling and RAM caps, resident floor, hysteresis and 0/N edges."""
    f = import_module(f"{REPO_ROOT.name}.nodes")._auto_pinned_blocks
    # n, cur, compute_ms, read_ms, min_blocks, ceiling_blocks, ram_cap_blocks
    assert f(50, 50, 55, 100, 0, 50, 100) == 28  # 22 disk blocks: 22 * 100 <= 0.8 * 50 * 55
    assert f(50, 50, 200, 100, 0, 50, 100) == 0  # compute hides every read
    assert f(50, 0, 1, 1000, 0, 50, 100) == 50  # 0 disk blocks hide: all pinned
    assert f(50, 50, 98, 100, 0, 50, 100) == 11  # 39 disk blocks
    assert f(50, 50, 50, 100, 0, 50, 100) == 30
    assert f(50, 30, 50, 1000, 0, 50, 100) == 50  # only 2 disk blocks: snap to all pinned
    assert f(50, 50, 55, 100, 0, 20, 100) == 20  # ceiling
    assert f(50, 50, 55, 100, 0, 50, 12) == 10  # RAM cap minus 2 staging slabs
    assert f(50, 50, 1, 1000, 0, 50, 49) == 47  # all pinned does not fit: RAM cap minus staging
    assert f(50, 50, 55, 100, 33, 50, 100) == 33  # VRAM residents stay pinned
    assert f(50, 50, 55, 100, 33, 50, 12) == 10  # the RAM cap wins over residents
    assert f(50, 26, 55, 100, 0, 50, 100) == 26  # within max(2, 10% of 50) = 5: keep
    assert f(50, 33, 55, 100, 0, 50, 100) == 28  # 5 away: move
    assert f(50, 30, 55, 100, 0, 20, 100) == 20  # cur breaks the ceiling: move even when close
    assert f(50, 3, 200, 100, 0, 50, 100) == 0  # close, but 0 is always taken
    assert f(50, 0, 50, 1000, 0, 49, 100) == 48  # 2 disk blocks, but the ceiling stops all pinned: no snap
    assert f(4, 4, 55, 100, 0, 4, 100) == 4  # tiny ring: 1 disk block snaps to all pinned
    assert f(4, 4, 55, 0, 0, 4, 100) == 0  # zero read time
    assert f(50, 50, 55, 100, 50, 50, 100, disk_residents=True) == 0  # every block in VRAM: no pins needed
    assert f(50, 50, 55, 100, 20, 50, 100, disk_residents=True) == 8  # 30 streamed, 22 of them from disk
    assert f(50, 50, 1, 1000, 20, 50, 100, disk_residents=True) == 30  # nothing hides: pin every streamed block
    print("PASS: test_auto_pinned_blocks_rule")


def test_auto_pin_retier() -> None:
    """An auto target set after a run is applied before the next load (as `_prepare_rings` does), for a
    disk-tier ring and for a fully pinned one (probe read), and kept across a detach."""
    import os

    torch.manual_seed(23)
    device = torch.device("cuda")
    dim = 1024
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(6)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    def load_and_run(ring) -> None:
        ring.set_pinned_budget(ring._target_pinned_blocks)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0, enable_timing=True)
        ring.reset_stats()
        with torch.inference_mode():
            y = _run_reference(ring, x, steps=2)
        assert torch.equal(y, y_ref), f"auto re-tier mismatch: {(y - y_ref).abs().max().item()}"

    # Disk-tier, fully pinned (probe read), and partial -> partial with disjoint pinned sets ([1, 3, 5] -> [2, 4])
    for start, target in ((0, 3), (None, 2), (3, 2)):
        blocks, f, path = _make_file_backed_blocks(ref_blocks)
        try:
            ring = StrataRingModuleList(blocks, device=device, enable_timing=True, max_pinned_blocks=start)
            load_and_run(ring)
            compute_ms, read_ms = ring.auto_timings()
            assert compute_ms > 0 and read_ms > 0
            if start is None:
                assert ring._probe_read_ms == read_ms and not ring._disk_read_ms
            else:
                assert len(ring._disk_read_ms) >= 2 * (6 - start)  # plus the cross-step lookahead read
            ring._target_pinned_blocks = target
            ring.release_gpu()  # cleanup
            assert ring.max_pinned_blocks == (6 if start is None else start), "the target must not apply mid-cleanup"
            load_and_run(ring)
            assert ring.max_pinned_blocks == target and len(ring._disk_plans) == 6 - target
            ring.release_disk_buffers()  # detach
            load_and_run(ring)
            assert ring.max_pinned_blocks == target and len(ring._disk_plans) == 6 - target
            ring.release_all()
        finally:
            f.close()
            os.remove(path)
    print("PASS: test_auto_pin_retier (disk-tier and all-pinned rings, kept across detach, exact 0.0 diff)")


def test_disk_residents() -> None:
    """VRAM residents filled from the checkpoint (no pinned RAM): bit-exact, read once per fill, patched without
    a reload, and reloaded only when a patch is removed; clearing patches after release reads nothing."""
    import os

    torch.manual_seed(29)
    device = torch.device("cuda")
    dim, n = 1024, 6
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n)])
    ref_lora = copy.deepcopy(ref_blocks).to(device)
    deltas = {}
    for i in range(n):
        d = torch.randn(2 * dim, dim, device=device) * 0.01
        deltas[i] = d
        with torch.inference_mode():
            w = ref_lora[i].fc1.weight.data
            w.copy_((w.float() + d).to(w.dtype))
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)
        y_lora = _run_reference(ref_lora, x, steps=2)

    def mk(d):
        return lambda w: w.copy_((w.float() + d).to(w.dtype))

    lora = {i: [("fc1.weight", mk(d))] for i, d in deltas.items()}
    reads: list[int] = []
    orig_read = StrataRingModuleList._read_block_runs

    def counting_read(handle, idx, runs, staging):
        reads.append(idx)
        return orig_read(handle, idx, runs, staging)

    def resident_reads() -> int:
        n_reads = sum(i in ring._resident_indices for i in reads)
        reads.clear()
        return n_reads

    def check(y_want) -> None:
        with torch.inference_mode():
            y = _run_reference(ring, x, steps=2)
        assert torch.equal(y, y_want), f"disk resident mismatch: {(y - y_want).abs().max().item()}"

    blocks, f, path = _make_file_backed_blocks(ref_blocks)
    StrataRingModuleList._read_block_runs = staticmethod(counting_read)
    try:
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=0)
        cache_gb = (3 * ring.slab_bytes + 4096) / (1024 ** 3)
        assert ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb, disk_residents=True) == 3
        assert all(i in ring._disk_plans for i in ring._resident_indices) and all(s is None for s in ring._host_slabs)
        assert resident_reads() == 3
        check(y_ref)
        ring.set_layer_patches("lora", lora)  # clean residents: patch in place
        assert resident_reads() == 0
        check(y_lora)
        ring.set_layer_patches("base", {})  # patched residents: reload base
        assert resident_reads() == 3
        check(y_ref)
        ring.set_layer_patches("lora", lora)
        ring.release_gpu()  # cleanup: release, then clear patches
        ring.set_layer_patches(None, {})
        assert resident_reads() == 0
        ring.set_layer_patches("lora", lora)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb, disk_residents=True)  # fill patches in one pass
        assert resident_reads() == 3
        check(y_lora)

        # Same resident count from the other tier must swap the resident set, not take the fast path
        ring.set_pinned_budget(3)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb, disk_residents=True)
        disk_res = set(ring._resident_indices)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb, disk_residents=False)
        assert disk_res <= set(ring._disk_plans) and not ring._resident_indices & set(ring._disk_plans)
        check(y_lora)

        # A dying node model frees the VRAM it kept only while it still owns the ring
        nodes_mod = import_module(f"{REPO_ROOT.name}.nodes")
        owner: dict = {}
        nodes_mod._RING_OWNERS[ring] = {}
        nodes_mod._release_owned_rings({"blocks": ring}, owner)
        assert ring._gpu_ready
        nodes_mod._RING_OWNERS[ring] = owner
        nodes_mod._release_owned_rings({"blocks": ring}, owner)
        assert not ring._gpu_ready and ring._active_patch_fingerprint is None
        ring.release_all()
    finally:
        StrataRingModuleList._read_block_runs = orig_read
        f.close()
        os.remove(path)
    print("PASS: test_disk_residents (read once per fill, patch without reload, tier swap, owner release, exact 0.0 diff)")


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_pure_and_hybrid_parity_even_and_odd()
    test_immutable_base_and_lora_switching()
    test_minimax_h3_ltx2_prefetch_queue_pattern()
    test_quantized_tensor_int8_convrot_parity_and_lora()
    test_streamed_large_lora_zero_vram_parity()
    test_aimdo_c_pointer_not_duplicated()
    test_disk_tier_parity()
    test_per_layer_object_patches()
    test_packs_in_model_dtype()
    test_finalizer_cleans_handle_reader_and_layers()
    test_disk_reader_error_recovery()
    test_rebind_and_release_disk_buffers()
    test_hardening()
    test_auto_pinned_blocks_rule()
    test_auto_pin_retier()
    test_disk_residents()
    print(f"ALL UNIT TESTS PASSED in {time.perf_counter() - t0:.2f}s")
