"""ComfyUI node & ModelPatcher lifecycle integration for StrataRing.

Place `StrataRing Offload` AFTER any `LoraLoader` nodes (right before `KSampler`).
"""
from __future__ import annotations

import logging
import time
import weakref
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from .ring_streamer import StrataRingModuleList, inspect_homogeneous_module_list

logger = logging.getLogger("ComfyUI-StrataRing")

# Candidate DiT ModuleList attribute names across ComfyUI model families:
# - Krea 2 / Wan 2.1 & 2.2 / Anima / Cosmos / CogVideoX / PixArt -> blocks
# - Z-Image / Lumina 2 / Ideogram 4 / MiniMax                    -> layers
# - Flux / Chroma / HunyuanVideo / Hunyuan3D                     -> double_blocks, single_blocks
# - Qwen-Image                                                   -> transformer_blocks
# - SD3 / SD3.5                                                  -> joint_blocks
_CANDIDATE_BLOCK_ATTRS: tuple[str, ...] = (
    "blocks",
    "layers",
    "double_blocks",
    "single_blocks",
    "transformer_blocks",
    "joint_blocks",
)

# Weak cache keyed by diffusion_model -> {attr_name: StrataRingModuleList}
# Automatically releases pinned host slabs if ComfyUI unloads/GCs the model.
_DM_RING_CACHE: "weakref.WeakKeyDictionary[nn.Module, dict[str, StrataRingModuleList]]" = (
    weakref.WeakKeyDictionary()
)

# Ring -> state of the node clone whose patches and VRAM it holds
_RING_OWNERS: "weakref.WeakKeyDictionary[StrataRingModuleList, dict[str, Any]]" = weakref.WeakKeyDictionary()


def _release_owned_rings(rings: dict[str, StrataRingModuleList], owner: dict[str, Any]) -> None:
    # The node's model is gone (bypassed, deleted or replaced) while it kept VRAM between prompts
    for ring in rings.values():
        if _RING_OWNERS.get(ring) is owner:
            ring.release_disk_buffers()
            ring.set_layer_patches(None, {})


# System RAM left free when auto_pinned_ram sizes the pinned tier
_AUTO_PIN_RAM_HEADROOM = 4 * 1024 ** 3


def _ram_cap_blocks(available_bytes: int, slab_bytes: int) -> int:
    return max(0, (available_bytes - _AUTO_PIN_RAM_HEADROOM) // slab_bytes)


def _cap_pinned_blocks(k: int, n: int, ceiling_blocks: int, ram_cap_blocks: int) -> int:
    if k >= n and min(ceiling_blocks, ram_cap_blocks) >= n:
        return n
    # Streaming from disk also pins two staging buffers of about one block each
    return max(0, min(k, ceiling_blocks, ram_cap_blocks - 2))


def _auto_pinned_blocks(
    n: int,
    cur: int,
    compute_ms: float,
    read_ms: float,
    residents: int,
    ceiling_blocks: int,
    ram_cap_blocks: int,
    *,
    disk_residents: bool = False,
) -> int:
    """Pin the fewest blocks whose disk reads still hide behind compute: streamed_disk_blocks * read <= 0.8 * n * compute.

    VRAM residents are filled from pinned RAM, so they stay pinned, unless `disk_residents` lets them be read from
    disk (then they need no pins at all). The RAM caps win over both.
    Moves less than max(2, 10% of n) are skipped unless they reach 0 or n, or `cur` breaks a cap.
    """
    n_disk = int(n * min(1.0, 0.8 * compute_ms / max(read_ms, 1e-6)))
    want = max(0, n - residents - n_disk) if disk_residents else max(n - n_disk, residents)
    # Two disk blocks cost as much RAM as their staging buffers
    if want >= n - 2 and min(ceiling_blocks, ram_cap_blocks) >= n:
        want = n
    want = _cap_pinned_blocks(want, n, ceiling_blocks, ram_cap_blocks)
    if want in (0, n) or _cap_pinned_blocks(cur, n, ceiling_blocks, ram_cap_blocks) != cur:
        return want
    return want if abs(want - cur) >= max(2, round(0.1 * n)) else cur


def _discover_or_attach_rings(
    dm: nn.Module,
    device: torch.device,
    max_pinned_ram_gb: Optional[float] = None,
    free_ram: Optional[int] = None,
) -> dict[str, StrataRingModuleList]:
    """Find or pack all qualifying homogeneous DiT ModuleLists on `diffusion_model`.

    With `max_pinned_ram_gb` set, blocks beyond that pinned-RAM budget stream from the checkpoint file.
    With `free_ram` set (auto_pinned_ram), the budget is a ceiling (None: no ceiling), also capped by free
    RAM, and an already packed ring keeps the target picked after its last run.
    Already packed rings are re-tiered when the budget changes.
    """
    rings: dict[str, StrataRingModuleList] = {}
    budget = None if max_pinned_ram_gb is None else int(max_pinned_ram_gb * (1024 ** 3))

    def pinned_blocks(n: int, slab_bytes: int, held: int, target: Optional[int]) -> Optional[int]:
        if free_ram is None:
            return None if budget is None else budget // slab_bytes
        ceiling = n if budget is None else budget // slab_bytes
        k = ceiling if target is None else min(ceiling, target)
        return _cap_pinned_blocks(k, n, ceiling, _ram_cap_blocks(free_ram + held, slab_bytes))

    for attr in _CANDIDATE_BLOCK_ATTRS:
        obj = getattr(dm, attr, None)
        held = 0
        if isinstance(obj, StrataRingModuleList):
            ring = obj
            held = ring.pinned_host_bytes
            max_pinned = pinned_blocks(len(ring), ring.slab_bytes, held, ring._target_pinned_blocks)
            # The tier layout follows from max_pinned_blocks alone; a detach drops disk buffers but keeps it
            prev = ring.max_pinned_blocks
            ring.set_pinned_budget(max_pinned)
            verb = "Re-tiered" if ring.max_pinned_blocks != prev else None
        elif isinstance(obj, nn.ModuleList):
            spec = inspect_homogeneous_module_list(obj, min_blocks=4, min_total_bytes=128 * 1024 * 1024)
            if spec is None:
                continue
            max_pinned = pinned_blocks(len(obj), spec[1], 0, None)
            ring = StrataRingModuleList(obj, device=device, enable_timing=True, max_pinned_blocks=max_pinned)
            setattr(dm, attr, ring)
            verb = "Packed"
        else:
            continue
        rings[attr] = ring
        n_disk = len(ring._disk_plans)
        if budget is not None:
            budget = max(0, budget - (len(ring) - n_disk) * ring.slab_bytes)
        if free_ram is not None:
            free_ram -= ring.pinned_host_bytes - held
        if verb is None:
            continue
        if n_disk < len(ring) - ring.max_pinned_blocks:
            reasons = []
            if ring._unbacked_over_budget:
                reasons.append(
                    f"{ring._unbacked_over_budget} not file-backed (disk streaming needs ComfyUI DynamicVRAM loading)"
                )
            if ring._other_shard_over_budget:
                reasons.append(
                    f"{ring._other_shard_over_budget} in another checkpoint shard (disk streaming supports single-file checkpoints)"
                )
            reason_str = "; ".join(reasons) or "their weights could not be streamed from disk"
            print(
                f"[StrataRing] {len(ring) - ring.max_pinned_blocks - n_disk} blocks over max_pinned_ram_gb were pinned anyway: "
                f"{reason_str}",
                flush=True,
            )
        q_tag = " [quantized]" if ring.has_quantized_weights else ""
        disk_tag = f", {n_disk} streamed from disk" if n_disk else ""
        dma_tag = "PINNED_DMA" if ring.is_pinned_dma else "UNPINNED"
        align_tag = ", 4KB-aligned" if ring.is_page_aligned else ""
        time_tag = f", packed in {ring.pack_s:.2f}s" if verb == "Packed" else ""
        print(
            f"[StrataRing] {verb} {type(dm).__name__}.{attr}{q_tag}: "
            f"{len(ring)} x {ring.slab_bytes / (1024 ** 2):.1f} MB = {ring.total_gb:.2f} GB "
            f"({(len(ring) - n_disk) * ring.slab_bytes / 1e9:.2f} GB pinned RAM{disk_tag}) "
            f"[{dma_tag}{align_tag}] "
            f"(2-slot ring = {2 * ring.slab_bytes / (1024 ** 2):.1f} MB VRAM{time_tag})",
            flush=True,
        )

    if not rings:
        raise RuntimeError(
            f"[StrataRing] No compatible homogeneous DiT ModuleList found on {type(dm).__name__}."
        )

    _DM_RING_CACHE[dm] = rings
    return rings


def _stage_patch_item_to_device(patch_item: tuple, device: torch.device) -> tuple:
    """Shallow-copy a ComfyUI patch tuple with small LoRA adapter tensors pre-staged on GPU.

    Eliminates per-block CPU->GPU LoRA transfers during sampling while using only
    ~20-100 MB VRAM total (freed on cleanup/detach).
    """
    strength, v, strength_model, offset, function = patch_item
    try:
        import comfy.weight_adapter as wa

        if isinstance(v, wa.WeightAdapterBase) and hasattr(v, "weights") and isinstance(v.weights, tuple):
            # Shallow clone adapter with GPU-resident weights tuple
            gpu_weights = tuple(
                t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t
                for t in v.weights
            )
            adapter_copy = v.__class__.__new__(v.__class__)
            adapter_copy.__dict__.update(v.__dict__)
            adapter_copy.weights = gpu_weights
            return (strength, adapter_copy, strength_model, offset, function)
    except Exception:
        pass
    if isinstance(v, tuple) and len(v) >= 2 and isinstance(v[0], str) and isinstance(v[1], tuple):
        gpu_sub = tuple(
            t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t
            for t in v[1]
        )
        return (strength, (v[0], gpu_sub) + v[2:], strength_model, offset, function)
    return patch_item


def _estimate_patch_bytes(raw_patches: dict[str, list], prefix: str) -> int:
    """Estimate total tensor bytes across all patches targeting `prefix`."""
    total = 0
    for key, patch_list in raw_patches.items():
        if not key.startswith(prefix) or not patch_list:
            continue
        for item in patch_list:
            v = item[1] if isinstance(item, tuple) and len(item) > 1 else None
            weights = getattr(v, "weights", None)
            if weights is None and isinstance(v, tuple) and len(v) >= 2 and isinstance(v[1], tuple):
                weights = v[1]
            if isinstance(weights, tuple):
                for t in weights:
                    if isinstance(t, torch.Tensor):
                        total += t.numel() * t.element_size()
            elif isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def _compile_layer_patch_fns(
    attr: str,
    ring: StrataRingModuleList,
    raw_patches: dict[str, list],
    device: torch.device,
    max_gpu_lora_mb: float = 256.0,
) -> dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]]:
    """Convert ComfyUI `patches` dict entries for `diffusion_model.<attr>.<i>.<param>`
    into per-layer GPU-slot patch callables using ComfyUI's own LoRA math, so patched blocks match stock exactly.

    Small LoRAs (<= `max_gpu_lora_mb`) are pre-staged on GPU. Larger ones (e.g. 1.8 GB video Turbo LoRAs)
    stay in CPU RAM and are copied per layer, for 0 MB resident LoRA VRAM.
    """
    import comfy.lora
    import comfy.utils

    prefix = f"diffusion_model.{attr}."
    patch_bytes = _estimate_patch_bytes(raw_patches, prefix)
    stream_from_cpu = patch_bytes > int(max_gpu_lora_mb * 1024 * 1024)
    if stream_from_cpu:
        print(
            f"[StrataRing] Streaming large LoRA per-layer from CPU RAM "
            f"({patch_bytes / (1024 ** 2):.0f} MB > {max_gpu_lora_mb:.0f} MB threshold -> 0 MB resident LoRA VRAM)",
            flush=True,
        )

    compiled: dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]] = {}
    for key, patch_list in raw_patches.items():
        if not key.startswith(prefix) or not patch_list:
            continue
        rest = key[len(prefix) :]
        dot = rest.find(".")
        if dot <= 0:
            continue
        try:
            layer_idx = int(rest[:dot])
        except ValueError:
            continue
        param_name = rest[dot + 1 :]
        entry = ring._entry_by_name.get(param_name)
        if entry is None:
            continue
        staged = list(patch_list) if stream_from_cpu else [_stage_patch_item_to_device(p, device) for p in patch_list]

        def _make_patch(k: str, plist: list) -> Callable[[torch.Tensor], None]:
            def _apply(weight_view: torch.Tensor) -> None:
                patched = comfy.lora.calculate_weight(plist, weight_view, k, intermediate_dtype=weight_view.dtype)
                if patched is not weight_view:
                    weight_view.copy_(patched)

            return _apply

        fn = _make_patch(key, staged)
        if entry.quant is not None:
            # Like ComfyUI's dynamic LoRA cast: patch the dequantized weight, then requantize it in place with
            # recalculated scales and stochastic rounding seeded by the module name, so quantized kernels
            # (e.g. H3 Optimizations' ConvRot INT8) keep receiving a quantized weight
            seed = comfy.utils.string_to_seed(key.rsplit(".", 1)[0])

            def _make_requant(patch: Callable[[torch.Tensor], None], seed: int) -> Callable[[torch.Tensor], None]:
                def _apply_requant(qt: torch.Tensor) -> None:
                    w = qt.dequantize()
                    patch(w)
                    qt.copy_(qt.requantize_from_float(w, scale="recalculate", stochastic_rounding=seed))

                return _apply_requant

            fn = _make_requant(fn, seed)
        compiled.setdefault(layer_idx, []).append((param_name, fn))

    return compiled


def _install_long_context_activation_savers(dm: nn.Module, chunk_size: int = 16384) -> None:
    """Install bit-exact long-context activation VRAM savers for large video DiTs (MiniMax H3).

    Only activates when `seq_len > chunk_size` (0 overhead for images and short clips):
    - Chunks token-wise SwiGLU MLP along the sequence dimension (saves 5-7 GB peak VRAM at 768p 15s).
    - Frees QKV buffer right after SDPA before `out_proj` (saves ~3.3 GB peak overlap at 768p 15s).
    """
    if type(dm).__name__ != "MiniMaxH3Model":
        return
    try:
        from comfy.ldm.minimax import model as h3_model
        import comfy.model_management as mm
        from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    except Exception:
        return

    if getattr(h3_model, "_strata_long_ctx_installed", False):
        return

    orig_mlp_fwd = h3_model.MLP.forward
    orig_attn_fwd = h3_model.Attention.forward

    def _chunked_mlp_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= chunk_size:
            return orig_mlp_fwd(self, x)
        out = torch.empty_like(x)
        for i in range(0, x.shape[0], chunk_size):
            j = min(i + chunk_size, x.shape[0])
            out[i:j] = orig_mlp_fwd(self, x[i:j])
        return out

    def _lowmem_attn_forward(
        self: Any,
        x: torch.Tensor,
        rope_freqs: Optional[torch.Tensor] = None,
        transformer_options: dict = {},
    ) -> torch.Tensor:
        if x.shape[0] <= chunk_size:
            return orig_attn_fwd(self, x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        s = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        del qkv
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = mm.cast_to(self.q_norm.weight, device=x.device)
            kw = mm.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if mm.in_training:
                q, k = h3_model.comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot
                )
            else:
                h3_model.comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot
                )
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        qt = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        kt = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        vt = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        del q, k, v
        out = optimized_attention(
            qt, kt, vt, self.heads, mask=None, skip_reshape=True, transformer_options=transformer_options
        )
        del qt, kt, vt
        out = out.squeeze(0)
        res = self.out_proj(out)
        del out
        return res

    h3_model.MLP.forward = _chunked_mlp_forward
    h3_model.Attention.forward = _lowmem_attn_forward
    h3_model._strata_long_ctx_installed = True
    print(
        f"[StrataRing] Enabled bit-exact long-context activation savers for MiniMaxH3Model "
        f"(chunked SwiGLU MLP + early QKV free when seq_len > {chunk_size})",
        flush=True,
    )


def _install_post_text_refiner_offload(dm: nn.Module, patcher_ref: "weakref.ReferenceType[Any]") -> None:
    """In pure_ring_min_vram mode, ask ComfyUI's ModelPatcher to release auxiliary GPU weights
    (e.g. MiniMax H3's 1.54 GB token_refiner) cleanly right after `preprocess_text_embeds()`."""
    if not hasattr(dm, "token_refiner") or not hasattr(dm, "preprocess_text_embeds"):
        return
    if getattr(dm, "_strata_refiner_offload_installed", False):
        dm._strata_active_patcher_ref = patcher_ref
        return

    orig_pte = dm.preprocess_text_embeds
    dm._strata_active_patcher_ref = patcher_ref

    def _pte_and_partially_unload(*args: Any, **kwargs: Any) -> Any:
        out = orig_pte(*args, **kwargs)
        p_ref = getattr(dm, "_strata_active_patcher_ref", None)
        patcher = p_ref() if p_ref is not None else None
        if patcher is not None and getattr(patcher, "model_options", {}).get("_strata_min_vram_mode"):
            try:
                freed = patcher.partially_unload(patcher.offload_device, 2 * (1024 ** 3))
                if freed and freed > 0:
                    torch.cuda.empty_cache()
                    print(
                        f"[StrataRing] Released auxiliary pre-loop weights ({freed / (1024 ** 2):.0f} MB VRAM) "
                        f"after preprocess_text_embeds",
                        flush=True,
                    )
            except Exception:
                pass
        return out

    dm.preprocess_text_embeds = _pte_and_partially_unload
    dm._strata_refiner_offload_installed = True


def _extract_ring_patches(
    model_patcher: Any,
    ring_attrs: tuple[str, ...],
) -> dict[str, list]:
    """Pop any weight patches targeting streamed blocks from `model_patcher.patches`.

    Preserves patches targeting non-streamed head/tail layers in `model_patcher.patches`
    so ComfyUI patches them normally onto GPU.
    """
    extracted: dict[str, list] = {}
    patches = getattr(model_patcher, "patches", None)
    if not patches:
        return extracted
    prefixes = tuple(f"diffusion_model.{a}." for a in ring_attrs)
    for key in list(patches.keys()):
        if key.startswith(prefixes):
            extracted[key] = patches.pop(key)
    return extracted


class StrataRingOffload:
    """ComfyUI node that replaces heavy DiT block lists with a zero-stall 2-slot pinned ring buffer."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "vram_cache_mode": (
                    ["auto_hybrid", "pure_ring_min_vram", "manual_gb"],
                    {
                        "default": "auto_hybrid",
                        "tooltip": (
                            "auto_hybrid: pins interleaved blocks in spare VRAM above headroom for maximum speed; "
                            "pure_ring_min_vram: strictly 2 GPU slabs (minimum VRAM, ~3.6 GB on Krea 2 / ~1.8 GB on Z-Image); "
                            "manual_gb: pin up to manual_cache_gb of interleaved blocks."
                        ),
                    },
                ),
                "manual_cache_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 64.0,
                        "step": 0.5,
                        "tooltip": "Extra VRAM (GB) used to pin interleaved DiT blocks when vram_cache_mode = manual_gb.",
                    },
                ),
                "vram_headroom_gb": (
                    "FLOAT",
                    {
                        "default": 3.5,
                        "min": 1.0,
                        "max": 16.0,
                        "step": 0.5,
                        "tooltip": "VRAM headroom (GB) reserved for activations, attention, and VAE in auto_hybrid mode.",
                    },
                ),
                "free_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Release GPU ring slabs right after KSampler finishes so VAE decode has maximum free VRAM. "
                            "Pinned host slabs stay warm in CPU RAM (0.00s repack on next prompt). Off: VRAM blocks "
                            "stay between prompts, and with disk_streaming they can be read from disk instead of pinned."
                        ),
                    },
                ),
                "log_stats": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Log per-generation DMA hiding percentage, compute vs transfer time, and VRAM usage.",
                    },
                ),
                "disk_streaming": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Read blocks beyond max_pinned_ram_gb from the checkpoint file each step (unbuffered NVMe "
                            "reads) instead of pinning the whole model in host RAM. Only hides behind compute when a "
                            "block computes slower than it reads, e.g. long or high-res video."
                        ),
                    },
                ),
                "max_pinned_ram_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1024.0,
                        "step": 0.5,
                        "tooltip": (
                            "With disk_streaming on: pin at most this many GB of blocks in host RAM and stream the "
                            "rest from disk. 0 streams every block from disk. With auto_pinned_ram on, a ceiling "
                            "(0: none)."
                        ),
                    },
                ),
                "auto_pinned_ram": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "With disk_streaming on: after each run, pin only as many blocks as needed to hide disk "
                            "reads behind compute, within max_pinned_ram_gb and free RAM. Applied from the next run."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/memory"
    DESCRIPTION = (
        "Streams large DiT weights (BF16/FP16 and ComfyUI QuantizedTensor int8_convrot/fp8/nvfp4) "
        "through a zero-allocation 2-slot contiguous pinned ring buffer with cross-step PCIe lookahead. "
        "Place AFTER LoraLoader nodes and right before KSampler."
    )

    def apply(
        self,
        model: Any,
        vram_cache_mode: str = "auto_hybrid",
        manual_cache_gb: float = 0.0,
        vram_headroom_gb: float = 3.5,
        free_vram_after_sampling: bool = True,
        log_stats: bool = True,
        disk_streaming: bool = False,
        max_pinned_ram_gb: float = 0.0,
        auto_pinned_ram: bool = False,
    ) -> tuple[Any]:
        import comfy.model_management as mm
        from comfy.patcher_extension import CallbacksMP

        m = model.clone()
        dm = m.model.diffusion_model
        load_device = m.load_device if getattr(m.load_device, "type", "") == "cuda" else mm.get_torch_device()

        if m.is_dynamic():
            # Packing hides the block layers from ComfyUI and strips their pin records: release ComfyUI's RAM pins
            # first, or a model that already ran without StrataRing crashes on its next unload
            m.partially_unload_ram(1e32)
        auto_pin = disk_streaming and auto_pinned_ram
        ceiling_gb = max_pinned_ram_gb if disk_streaming and not (auto_pin and max_pinned_ram_gb <= 0.0) else None
        cpu = torch.device("cpu")
        rings = _discover_or_attach_rings(
            dm, device=load_device, max_pinned_ram_gb=ceiling_gb, free_ram=mm.get_free_memory(cpu) if auto_pin else None
        )
        ring_attrs = tuple(rings.keys())

        # Bit-exact long-context activation VRAM savers (activates only for >16k tokens, 0 overhead otherwise)
        _install_long_context_activation_savers(dm)
        m.model_options["_strata_min_vram_mode"] = (vram_cache_mode == "pure_ring_min_vram")
        _install_post_text_refiner_offload(dm, weakref.ref(m))

        # Extract any LoRA / weight patches targeting streamed blocks from this clone
        saved_patches = dict(m.model_options.get("_strata_ring_patches") or {})
        newly_extracted = _extract_ring_patches(m, ring_attrs)
        for k, plist in newly_extracted.items():
            saved_patches[k] = list(saved_patches.get(k, [])) + list(plist)
        m.model_options["_strata_ring_patches"] = saved_patches

        # Tell ComfyUI's VRAM manager the true compact GPU size (head/tail + 2 ring slabs per ring)
        ring_min_vram = sum(2 * r.slab_bytes for r in rings.values())
        m.size = mm.module_size(m.model) + ring_min_vram
        # Ensure mixed-precision head/tail layers (e.g. FP32 `self.first` in Krea 2 BF16 under aimdo/DynamicVRAM)
        # always auto-cast to the activation dtype cleanly when full-loaded on GPU.
        m.force_cast_weights = True

        # Per-clone runtime state stored in closure
        state: dict[str, Any] = {
            "t_start": 0.0,
            "patch_uuid": (m.patches_uuid, len(saved_patches)),
        }
        for ring in rings.values():
            _RING_OWNERS[ring] = state
        if not free_vram_after_sampling:
            # ComfyUI detaches a dying patcher with unpatch_all=False, which _on_detach ignores to keep VRAM
            weakref.finalize(m, _release_owned_rings, rings, state).atexit = False

        def _prepare_rings(patcher: Any, device: Optional[torch.device] = None) -> None:
            dev = device if (device is not None and device.type == "cuda") else load_device
            # Also catch any LoRA attached downstream of StrataRingOffload
            late_patches = _extract_ring_patches(patcher, ring_attrs)
            if late_patches:
                for k, plist in late_patches.items():
                    saved_patches[k] = list(saved_patches.get(k, [])) + list(plist)
                state["patch_uuid"] = (patcher.patches_uuid, len(saved_patches))

            # Split VRAM budget across rings if a dual-stream model has >1 ModuleList
            n_rings = len(rings)
            if vram_cache_mode == "pure_ring_min_vram":
                per_ring_cache = 0.0
            elif vram_cache_mode == "manual_gb":
                per_ring_cache = max(0.0, float(manual_cache_gb)) / n_rings
            else:
                per_ring_cache = -1.0  # auto_hybrid

            if auto_pin:
                # Apply the target picked at cleanup before any ensure_gpu_ready, shrinking rings first so growing
                # ones can use the RAM they free; RAM may have filled up since, so cap by it again
                free_ram = mm.get_free_memory(cpu)
                pending = [(r, len(r) if r._target_pinned_blocks is None else r._target_pinned_blocks) for r in rings.values()]
                for ring, target in sorted(pending, key=lambda p: p[1] > p[0].max_pinned_blocks):
                    if target == ring.max_pinned_blocks:
                        continue
                    n, held = len(ring), ring.pinned_host_bytes
                    ring.set_pinned_budget(_cap_pinned_blocks(target, n, n, _ram_cap_blocks(free_ram + held, ring.slab_bytes)))
                    free_ram -= ring.pinned_host_bytes - held

            for attr, ring in rings.items():
                _RING_OWNERS[ring] = state
                # Patches first, so a ring that is not GPU-ready fills its residents with them in one pass
                if ring._active_patch_fingerprint != state["patch_uuid"] or ring._resident_patched_fingerprint != state["patch_uuid"]:
                    max_lora_mb = 512.0
                    compiled = (
                        _compile_layer_patch_fns(attr, ring, saved_patches, dev, max_gpu_lora_mb=max_lora_mb)
                        if saved_patches
                        else {}
                    )
                    ring.set_layer_patches(state["patch_uuid"], compiled)
                # In auto_hybrid with >1 ring, reserve space for the other rings' 2 slabs too
                extra_other_rings_gb = sum(
                    2 * other.slab_bytes for a2, other in rings.items() if a2 != attr and not other._gpu_ready
                ) / (1024 ** 3)
                ring.ensure_gpu_ready(
                    device=dev,
                    cache_vram_gb=per_ring_cache,
                    vram_headroom_gb=float(vram_headroom_gb) + extra_other_rings_gb,
                    enable_timing=bool(log_stats or auto_pin),
                    # VRAM kept between prompts: residents can come from disk, read once instead of pinned
                    disk_residents=not free_vram_after_sampling,
                )

        def _on_load(patcher: Any, device_to: Any, *args: Any, **kwargs: Any) -> None:
            dev = device_to if isinstance(device_to, torch.device) and device_to.type == "cuda" else load_device
            _prepare_rings(patcher, device=dev)

        def _on_pre_run(patcher: Any) -> None:
            if hasattr(dm, "_strata_refiner_offload_installed"):
                dm._strata_active_patcher_ref = weakref.ref(patcher)
            _prepare_rings(patcher)
            for ring in rings.values():
                ring.reset_stats()
            state["t_start"] = time.perf_counter()

        def _on_cleanup(patcher: Any) -> None:
            wall_s = time.perf_counter() - state["t_start"] if state["t_start"] > 0 else 0.0
            if log_stats and wall_s > 0.0:
                for attr, ring in rings.items():
                    if ring._step_count > 0:
                        st = ring.get_stats(wall_s)
                        print(
                            f"[StrataRing] {type(dm).__name__}.{attr}: "
                            f"{st['steps_executed']} steps in {wall_s:.2f}s | "
                            f"resident={st['resident_blocks']}/{st['num_layers']} | "
                            f"ring_VRAM={st.get('ring_vram_mb', 0):.0f} MB | "
                            f"DMA={st.get('avg_dma_ms', 0):.1f}ms vs compute={st.get('avg_compute_ms', 0):.1f}ms | "
                            f"hidden={st.get('hidden_dma_pct', 100.0):.1f}%",
                            flush=True,
                        )
            if auto_pin and state["t_start"] > 0:
                _retarget_pinned_blocks()
            state["t_start"] = 0.0
            if free_vram_after_sampling:
                for ring in rings.values():
                    # Release first: clearing patches on a live ring would reload every patched resident
                    ring.release_gpu()
                    ring.set_layer_patches(None, {})
            else:
                for ring in rings.values():
                    ring.rebind_streamed_to_host()

        def _retarget_pinned_blocks() -> None:
            # Runs before release_gpu, which drops the timing events and VRAM residents
            free_ram = mm.get_free_memory(cpu)
            ceiling = None if ceiling_gb is None else int(ceiling_gb * (1024 ** 3))
            for attr, ring in rings.items():
                n, slab = len(ring), ring.slab_bytes
                held = ring.pinned_host_bytes
                target = ring.max_pinned_blocks
                timings = ring.auto_timings() if ring._src else None
                if timings is not None:
                    target = _auto_pinned_blocks(
                        n,
                        ring.max_pinned_blocks,
                        *timings,
                        len(ring._resident_indices),
                        n if ceiling is None else ceiling // slab,
                        _ram_cap_blocks(free_ram + held, slab),
                        disk_residents=not free_vram_after_sampling,
                    )
                    if target != ring.max_pinned_blocks:
                        ring._target_pinned_blocks = target
                        print(
                            f"[StrataRing] auto pin {attr}: compute {timings[0]:.0f} ms, disk read {timings[1]:.0f} ms "
                            f"per block -> {target}/{n} blocks pinned ({target * slab / 1e9:.1f} GB) from next run",
                            flush=True,
                        )
                    free_ram += held - (target + (2 if target < n else 0)) * slab
                if ceiling is not None:
                    ceiling = max(0, ceiling - target * slab)

        def _on_detach(patcher: Any, unpatch_all: bool = True) -> None:
            logger.debug(
                "[StrataRing] _on_detach(unpatch_all=%s) on %s (%d rings)",
                unpatch_all,
                type(dm).__name__,
                len(rings),
            )
            # load_models_gpu re-attaches an already loaded model with unpatch_all=False on every prompt; real unloads
            # pass True. Keep VRAM (and patches) through a re-attach when asked to, or every prompt re-reads disk residents
            if not unpatch_all and not free_vram_after_sampling:
                return
            for ring in rings.values():
                ring.release_disk_buffers()
                ring.set_layer_patches(None, {})

        # Replace any prior StrataRing callbacks cleanly on this clone
        for cb_type in (
            CallbacksMP.ON_LOAD,
            CallbacksMP.ON_PRE_RUN,
            CallbacksMP.ON_CLEANUP,
            CallbacksMP.ON_DETACH,
        ):
            m.remove_callbacks_with_key(cb_type, "strata_ring")

        m.add_callback_with_key(CallbacksMP.ON_LOAD, "strata_ring", _on_load)
        m.add_callback_with_key(CallbacksMP.ON_PRE_RUN, "strata_ring", _on_pre_run)
        m.add_callback_with_key(CallbacksMP.ON_CLEANUP, "strata_ring", _on_cleanup)
        m.add_callback_with_key(CallbacksMP.ON_DETACH, "strata_ring", _on_detach)

        return (m,)


NODE_CLASS_MAPPINGS = {
    "StrataRingOffload": StrataRingOffload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StrataRingOffload": "StrataRing Offload (Zero-Stall BF16)",
}
