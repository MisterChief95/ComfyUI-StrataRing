"""Unit & real-ComfyUI E2E tests for ComfyUI-StrataRing."""
from __future__ import annotations

import copy
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))
sys.path.insert(0, str(REPO_ROOT.parent.parent))  # ComfyUI root, for comfy.lora

from importlib import import_module

import comfy_aimdo.control

if torch.cuda.is_available():  # aimdo host buffers need a CUDA context and initialized devices, as in ComfyUI
    torch.zeros(1, device="cuda")
    assert comfy_aimdo.control.init() and comfy_aimdo.control.init_devices([(torch.cuda.current_device(), 0)])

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


def test_auto_hybrid_sizing() -> None:
    """auto_hybrid takes all N blocks once they fit, since N-1 and N-2 residents cost the same N slabs."""
    device = torch.device("cuda")
    n = 6
    ring = StrataRingModuleList(nn.ModuleList([_ToyBlock(256).to(torch.bfloat16) for _ in range(n)]), device=device)
    slab = ring.slab_bytes
    for free, expected in ((n * slab, n), ((n + 1) * slab - 1, n), (n * slab - 1, n - 3), (3 * slab, 1), (2 * slab - 1, 0)):
        ring.release_gpu()
        got = ring.ensure_gpu_ready(device=device, cache_vram_gb=-1.0, vram_headroom_gb=0.0, free_vram_bytes=free)
        assert got == expected == len(ring._resident_indices), f"free={free / slab:.3f} slabs: {got} resident, expected {expected}"
    ring.release_all()
    print("PASS: test_auto_hybrid_sizing (all-resident boundary, partial, none)")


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


def test_plain_fp8_lora_matches_comfy_patch_weight() -> None:
    """Plain float8 weights get LoRA math in ComfyUI's LoRA compute dtype plus its per-key seeded
    stochastic rounding, i.e. the same result `ModelPatcher.patch_weight_to_device` produces."""
    from types import SimpleNamespace

    import comfy.float
    import comfy.lora
    import comfy.model_management
    import comfy.utils
    from comfy.weight_adapter.lora import LoRAAdapter

    nodes_mod = import_module(f"{REPO_ROOT.name}.nodes")
    torch.manual_seed(2024)
    device = torch.device("cuda")
    key = "diffusion_model.blocks.0.fc1.weight"
    compute_dtype = comfy.model_management.lora_compute_dtype(device)

    for fp8 in (torch.float8_e4m3fn, torch.float8_e5m2):
        w_base = (torch.randn(512, 256, device=device) * 0.05).to(fp8)
        up = torch.randn(512, 16, dtype=torch.bfloat16) * 0.05
        down = torch.randn(16, 256, dtype=torch.bfloat16) * 0.05
        patch_item = (0.8, LoRAAdapter(set(), (up, down, 16.0, None, None, None)), 1.0, None, None)

        ring = SimpleNamespace(_entry_by_name={"fc1.weight": SimpleNamespace(quant=None, dtype=fp8)})
        compiled = nodes_mod._compile_layer_patch_fns("blocks", ring, {key: [patch_item]}, device)
        [(param_name, fn)] = compiled[0]
        assert param_name == "fc1.weight"

        w = w_base.clone()
        fn(w)
        ref = comfy.lora.calculate_weight([patch_item], w_base.to(compute_dtype), key)
        ref = comfy.float.stochastic_rounding(ref, fp8, seed=comfy.utils.string_to_seed(key))
        assert w.dtype == fp8
        changed = (w.float() != w_base.float()).float().mean().item()
        assert changed > 0.3, f"LoRA barely touched the fp8 weight ({fp8}): {changed:.3f} of elements changed"
        # The LoRA delta is computed in the compute dtype rather than float32, so a few elements may land on
        # the neighbouring fp8 value under the same random draw
        mismatch = (w.float() != ref.float()).float().mean().item()
        assert mismatch < 0.01, f"fp8 LoRA result diverges from ComfyUI ({fp8}): {mismatch:.4f} mismatched"
    print("PASS: test_plain_fp8_lora_matches_comfy_patch_weight (e4m3fn + e5m2)")


def test_aimdo_c_pointer_not_duplicated() -> None:
    """ComfyUI's aimdo handles (_v, _pin_state) stay on the blocks (no copies, no double-free), and the ComfyUI cast
    attrs are overridden only while the ring is GPU-ready, then restored at rest."""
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
        blk.fc1.weight_function = ["stock-load-leftover"]

    ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
    assert ring.is_pinned_dma is True
    assert list(ring.modules()) == [ring], f"Layer modules leaked into _modules: {list(ring._modules.keys())}"
    assert list(ring.parameters()) == [], "Parameters leaked into ring.parameters()!"
    for blk in ring._layers:
        assert hasattr(blk.fc1, "_v") and hasattr(blk.fc1, "_pin_state")
        assert blk.fc1.comfy_cast_weights is False
    ring.ensure_gpu_ready(device="cuda", cache_vram_gb=0.0)
    ring.ensure_gpu_ready(device="cuda", cache_vram_gb=0.0)  # idempotent: saved values must stay the originals
    for blk in ring._layers:
        assert blk.fc1.comfy_cast_weights is True and blk.fc1.weight_function == []
    ring.release_gpu()
    for blk in ring._layers:
        assert blk.fc1.comfy_cast_weights is False and blk.fc1.weight_function == ["stock-load-leftover"]

    ring.release_all()
    del ring, blocks
    import gc
    gc.collect()
    assert not double_frees, f"Detected double-free of aimdo C pointers: {double_frees}"
    print("PASS: test_aimdo_c_pointer_not_duplicated (aimdo attrs kept, 0 double-frees, run attrs restored at rest)")


def test_vsa_block_patch_both_orderings() -> None:
    """ComfyUI's Model Sparse Attention block patch (`make_h3_block_patch`) captures a block and reads
    `block.attn` from inside `original_block`. That must hit live GPU weights whether the patch was made
    from the original blocks (node before StrataRing) or from the ring's proxies (after)."""

    class _Attn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.qkv = nn.Linear(dim, dim, bias=False)
            self.gate = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.qkv(x)

    class _Block(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn = _Attn(dim)
            self.mlp = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor, attention=None) -> torch.Tensor:
            return x + self.mlp((attention or self.attn)(x))

    def make_patch(block):  # mirrors comfy_extras/nodes_sparse_attention.py:make_h3_block_patch
        def attention(h):
            return block.attn.qkv(h) + 0.25 * block.attn.gate(h)

        def block_patch(x, original_block):
            assert block.attn.qkv.out_features == x.shape[-1]
            return original_block(x, attention=attention)

        return block_patch

    def run(blocks, patches):  # the model's block loop: patch(args, original_block=the block it iterates)
        h = x
        for _ in range(2):
            for blk, p in zip(blocks, patches):
                h = p(h, blk)
        return h

    torch.manual_seed(314)
    dim = 1024
    x = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_Block(dim).to(torch.bfloat16) for _ in range(7)])
    ref_gpu = copy.deepcopy(ref_blocks).cuda()
    with torch.inference_mode():
        y_ref = run(ref_gpu, [make_patch(b) for b in ref_gpu])

    for before in (True, False):
        blocks = copy.deepcopy(ref_blocks)
        patches = [make_patch(b) for b in blocks] if before else None
        ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
        patches = patches or [make_patch(b) for b in ring]
        for cache_gb in (0.0, (2 * ring.slab_bytes + 4096) / (1024 ** 3)):
            ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
            with torch.inference_mode():
                diff = (run(ring, patches) - y_ref).abs().max().item()
            assert diff == 0.0, f"Sparse attention patch mismatch (before={before}, cache={cache_gb}): {diff}"
        ring.release_all()
    print("PASS: test_vsa_block_patch_both_orderings (patch before & after StrataRing, exact 0.0 diff)")


def test_mid_step_interrupt_and_recovery() -> None:
    """ComfyUI's Cancel stops a step within a block, and the next run is bit-exact, disk tier included."""
    import os

    mm = ring_mod.mm
    torch.manual_seed(271)
    dim = 1024
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(7)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).cuda(), x, steps=2)

    check = mm.throw_exception_if_processing_interrupted
    files = []
    try:
        for max_pinned in (None, 3):
            blocks, f, path = _make_file_backed_blocks(ref_blocks)
            files.append((f, path))
            ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False, max_pinned_blocks=max_pinned)
            assert bool(ring._disk_plans) == (max_pinned is not None)
            ring.ensure_gpu_ready(cache_vram_gb=0.0)
            mm.interrupt_current_processing(True)
            calls = [0]

            def late_check():  # let three checks pass, then deliver the pending Cancel
                calls[0] += 1
                if calls[0] > 3:
                    check()

            mm.throw_exception_if_processing_interrupted = late_check
            try:
                with torch.inference_mode():
                    _run_reference(ring, x, steps=1)
                raise AssertionError("Cancel was not raised")
            except mm.InterruptProcessingException:
                pass
            finally:
                mm.throw_exception_if_processing_interrupted = check
            with torch.inference_mode():
                diff = (_run_reference(ring, x, steps=2) - y_ref).abs().max().item()
            assert diff == 0.0, f"Post-interrupt mismatch (max_pinned={max_pinned}): {diff}"
            ring.release_all()
    finally:
        mm.throw_exception_if_processing_interrupted = check
        mm.interrupt_current_processing(False)
        for f, path in files:
            f.close()
            os.remove(path)
    print("PASS: test_mid_step_interrupt_and_recovery (pinned & disk tiers, mid-step Cancel, exact 0.0 diff)")


def test_pinned_host_ram_released_on_model_eviction() -> None:
    """Dropping a ring frees it by refcount alone (no cycles) and returns every pin to ComfyUI."""
    import gc
    import weakref

    mm = ring_mod.mm
    gc.collect()
    base = mm.TOTAL_PINNED_MEMORY
    gc.disable()
    try:
        for dim in (1024, 1280, 1536):
            ring = StrataRingModuleList(
                nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(4)]), device="cuda", enable_timing=False
            )
            ring.ensure_gpu_ready(cache_vram_gb=0.0)
            ref = weakref.ref(ring)
            del ring
            assert ref() is None, f"A reference cycle kept the ring alive (dim={dim})"
            assert mm.TOTAL_PINNED_MEMORY == base, f"Pinned RAM not returned (dim={dim})"
    finally:
        gc.enable()
    print("PASS: test_pinned_host_ram_released_on_model_eviction (3 model switches, 0 cycles, all pins returned)")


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
            file_ref=file_ref, lock=threading.Lock(), offset=off, size=t.numel() * t.element_size()
        )
    return blocks, f, path


def test_disk_tier_parity() -> None:
    """Blocks streamed from a file must match the reference bit-for-bit."""
    import os

    torch.manual_seed(7)
    device = torch.device("cuda")
    dim = 1024  # fc1/fc2 weights are 4 MB, above the disk-streaming threshold
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    for n_layers in (5, 6):
        ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
        with torch.inference_mode():
            y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=3)

        for max_pinned in (0, 2):
            blocks, f, path = _make_file_backed_blocks(ref_blocks)
            ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=max_pinned)
            assert len(ring._disk_plans) == n_layers - max_pinned
            assert f"{n_layers - 1}.fc1.weight" in ring.state_dict()
            for num_res in (0, 2, n_layers - 1):  # n_layers - 1 spills residents into the RAM tier when pinned
                cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res else 0.0
                # Residents come from the disk tier first, so they are not capped by the pinned count
                assert ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb) == num_res
                assert sum(i in ring._disk_plans for i in ring._resident_indices) == min(num_res, len(ring._disk_plans))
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


def test_finalizer_cleans_handle_reader_and_layers() -> None:
    """Dropping a disk-streaming ring without calling release_gpu/release_all must GC cleanly,
    stop its reader thread, unbind layer views, and fail dead proxies clearly."""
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
        assert reader is not None and reader.is_alive()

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
    finally:
        f.close()
        os.remove(path)
    print("PASS: test_finalizer_cleans_handle_reader_and_layers (GC stops reader, unbinds layers, dead proxy error)")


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
        ring._stop_reader()  # restart under a patched reader so the first read deterministically fails

        orig_read = StrataRingModuleList._read_block_runs
        failed = [False]

        def flaky_read(file, runs, staging):
            if not failed[0]:
                failed[0] = True
                raise OSError("simulated transient read failure")
            return orig_read(file, runs, staging)

        StrataRingModuleList._read_block_runs = staticmethod(flaky_read)
        try:
            ring._start_reader(0)
            try:
                with torch.inference_mode():
                    ring[0](x)
                raise AssertionError("Expected simulated OSError from disk reader")
            except OSError as exc:
                assert "simulated" in str(exc)
        finally:
            StrataRingModuleList._read_block_runs = staticmethod(orig_read)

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
    """Verify the at-rest host binding with GPU slabs kept, and `release_disk_buffers()` with lazy rebuilding."""
    import os

    torch.manual_seed(17)
    device = torch.device("cuda")
    dim = 1024
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(5)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    # 1. Hybrid run, then at-rest host binding with VRAM kept (free_vram_after_sampling=False)
    blocks, f, path = _make_file_backed_blocks(ref_blocks)
    try:
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=None)
        cache_gb = (2 * ring.slab_bytes + 4096) / (1024 ** 3)
        assert ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb) == 2
        with torch.inference_mode():
            y1 = _run_reference(ring, x, steps=2)
        assert (y1 - y_ref).abs().max().item() == 0.0
        ring._bind_host()
        for idx in range(len(ring)):
            assert ring._layers[idx].fc1.weight.device.type == "cpu"
            assert torch.equal(ring._layers[idx].fc1.weight, ref_blocks[idx].fc1.weight)
        assert len(ring._resident_slabs) == 2
        # The next run rebinds the kept residents without copying, and stays bit-exact
        assert ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb) == 2
        for idx in ring._resident_indices:
            assert ring._layers[idx].fc1.weight.device.type == "cuda"
        with torch.inference_mode():
            y2 = _run_reference(ring, x, steps=2)
        assert (y2 - y_ref).abs().max().item() == 0.0

        # 2. release_disk_buffers() on disk-tier ring drops staging/plans and rebuilds lazily
        ring.set_pinned_budget(0)
        assert len(ring._disk_plans) == 5 and len(ring._staging) == 2
        ring.release_disk_buffers()
        assert ring._host_ready is False
        assert not ring._staging and not ring._disk_plans
        assert ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0) == 0
        assert ring._host_ready is True and len(ring._staging) == 2 and len(ring._disk_plans) == 5
        with torch.inference_mode():
            y4 = _run_reference(ring, x, steps=2)
        assert (y4 - y_ref).abs().max().item() == 0.0
        ring.release_all()
    finally:
        f.close()
        os.remove(path)
    print("PASS: test_rebind_and_release_disk_buffers (at-rest host binding, release_disk_buffers, exact 0.0 diff)")


def test_comfy_pin_budget() -> None:
    """Pins go through ComfyUI's accounting: without a disk tier refused pins stay in pageable RAM, with one
    refused pins and the pinned-RAM cap demote blocks to disk, `release_host_buffers()` returns every pin, and
    output stays bit-exact."""
    import gc
    import os

    mm = ring_mod.mm
    torch.manual_seed(19)
    device = torch.device("cuda")
    dim = 1024
    x = torch.randn(2, 16, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(5)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    def check(ring):
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            y = _run_reference(ring, x, steps=2)
        assert (y - y_ref).abs().max().item() == 0.0

    base = mm.TOTAL_PINNED_MEMORY
    pin_memory, max_pinned = mm.pin_memory, mm.MAX_PINNED_MEMORY
    blocks, f, path = _make_file_backed_blocks(ref_blocks)
    try:
        ring = StrataRingModuleList(blocks, device=device, enable_timing=False, max_pinned_blocks=None)
        assert mm.TOTAL_PINNED_MEMORY - base == 5 * ring.slab_bytes and not ring._disk_plans
        check(ring)

        ring.release_host_buffers()
        gc.collect()
        assert all(s is None for s in ring._host_slabs) and mm.TOTAL_PINNED_MEMORY == base

        # ComfyUI refuses pins after the first two: without a disk tier the other blocks stay in pageable RAM,
        # with one they stream from disk and staging stays pageable
        granted = [2]
        def refuse_after(t, evict_active=True):
            granted[0] -= 1
            return granted[0] >= 0 and pin_memory(t, evict_active)
        mm.pin_memory = refuse_after
        check(ring)
        assert not ring._disk_plans and sum(s.is_pinned() for s in ring._host_slabs) == 2 and not ring.is_pinned_dma
        ring.release_host_buffers()
        gc.collect()
        granted[0] = 2
        ring.set_pinned_budget(5)
        check(ring)
        assert len(ring._disk_plans) == 3 and mm.TOTAL_PINNED_MEMORY - base == 2 * ring.slab_bytes
        mm.pin_memory = pin_memory

        # The cap keeps room for two staging buffers: 3.5 slabs of budget pin 1 block
        ring.release_host_buffers()
        gc.collect()
        assert mm.TOTAL_PINNED_MEMORY == base
        mm.MAX_PINNED_MEMORY = base + 3.5 * ring.slab_bytes  # staging and small side buffers take just over 2
        check(ring)
        assert ring.max_pinned_blocks == 1 and len(ring._disk_plans) == 4
        ring.release_all()
        del ring
        gc.collect()
        assert mm.TOTAL_PINNED_MEMORY == base
    finally:
        mm.pin_memory, mm.MAX_PINNED_MEMORY = pin_memory, max_pinned
        f.close()
        os.remove(path)
    print("PASS: test_comfy_pin_budget (refused pins, pinned-RAM cap, release_host_buffers, exact 0.0 diff)")


def test_staging_buffers_return_memory() -> None:
    """Freed disk-staging buffers give their RAM back to the OS (comfy-aimdo keeps unregistered extents otherwise)."""
    import gc

    import psutil

    proc = psutil.Process()
    used = lambda: getattr(proc.memory_info(), "private", 0) or proc.memory_info().rss  # noqa: E731
    n = 256 * 2 ** 20
    t = ring_mod._alloc_staging(n)
    del t
    gc.collect()
    before = used()
    for _ in range(3):
        t = ring_mod._alloc_staging(n)
        t.fill_(1)
        del t
        gc.collect()
    grown = (used() - before) / 2 ** 20
    assert grown < 64, f"Staging buffers kept {grown:.0f} MB after 3 x {n >> 20} MB alloc/free"
    print(f"PASS: test_staging_buffers_return_memory ({grown:+.0f} MB after 3 alloc/free cycles)")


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
    assert fref.file_ref == 1 and plan.side is None and plan.side_parts == []

    ring.release_all()
    print("PASS: test_hardening (bounds/ASCII, clamp, dtype check, 0B side)")


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_pure_and_hybrid_parity_even_and_odd()
    test_auto_hybrid_sizing()
    test_immutable_base_and_lora_switching()
    test_minimax_h3_ltx2_prefetch_queue_pattern()
    test_quantized_tensor_int8_convrot_parity_and_lora()
    test_streamed_large_lora_zero_vram_parity()
    test_plain_fp8_lora_matches_comfy_patch_weight()
    test_aimdo_c_pointer_not_duplicated()
    test_vsa_block_patch_both_orderings()
    test_mid_step_interrupt_and_recovery()
    test_pinned_host_ram_released_on_model_eviction()
    test_disk_tier_parity()
    test_per_layer_object_patches()
    test_packs_in_model_dtype()
    test_finalizer_cleans_handle_reader_and_layers()
    test_disk_reader_error_recovery()
    test_rebind_and_release_disk_buffers()
    test_comfy_pin_budget()
    test_staging_buffers_return_memory()
    test_hardening()
    print(f"ALL UNIT TESTS PASSED in {time.perf_counter() - t0:.2f}s")
