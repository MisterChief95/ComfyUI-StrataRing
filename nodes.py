"""ComfyUI node & ModelPatcher lifecycle integration for StrataRing.

Place `StrataRing Offload` AFTER any `LoraLoader` nodes (right before `KSampler`).
"""
from __future__ import annotations

import logging
import time
import uuid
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
# auto_hybrid keeps at least 8 GB VRAM headroom for these video DiTs
_VIDEO_MODEL_HINTS = ("minimax", "wan", "ltx", "hunyuanvideo", "cogvideo", "cosmos")

# Weak cache keyed by diffusion_model -> {attr_name: StrataRingModuleList}
# Automatically releases pinned host slabs if ComfyUI unloads/GCs the model.
_DM_RING_CACHE: "weakref.WeakKeyDictionary[nn.Module, dict[str, StrataRingModuleList]]" = (
    weakref.WeakKeyDictionary()
)
# Ring -> weakref to the patcher that last prepared it. Clones share a ring, so only that patcher may tear it down.
_RING_OWNERS: "weakref.WeakKeyDictionary[StrataRingModuleList, weakref.ReferenceType]" = weakref.WeakKeyDictionary()


def _owns(ring: StrataRingModuleList, patcher: Any) -> bool:
    ref = _RING_OWNERS.get(ring)
    if ref is None:
        return False
    owner = ref()
    return owner is None or owner is patcher


def _discover_or_attach_rings(
    dm: nn.Module,
    device: torch.device,
    max_pinned_ram_gb: Optional[float] = None,
) -> dict[str, StrataRingModuleList]:
    """Find or pack all qualifying homogeneous DiT ModuleLists on `diffusion_model`.

    With `max_pinned_ram_gb` set, blocks beyond that pinned-RAM budget stream from the checkpoint file.
    Already packed rings are re-tiered when the budget changes.
    """
    rings: dict[str, StrataRingModuleList] = {}
    cached = _DM_RING_CACHE.setdefault(dm, {})
    budget = None if max_pinned_ram_gb is None else int(max_pinned_ram_gb * (1024 ** 3))
    for attr in _CANDIDATE_BLOCK_ATTRS:
        obj = getattr(dm, attr, None)
        if attr in cached:
            ring = cached[attr]
            max_pinned = None if budget is None else budget // ring.slab_bytes
            # The tier layout follows from max_pinned_blocks alone; a detach drops disk buffers but keeps it
            prev = ring.max_pinned_blocks
            ring.set_pinned_budget(max_pinned)
            verb = "Re-tiered" if ring.max_pinned_blocks != prev else None
        elif isinstance(obj, nn.ModuleList):
            spec = inspect_homogeneous_module_list(obj, min_blocks=4, min_total_bytes=128 * 1024 * 1024)
            if spec is None:
                continue
            max_pinned = None if budget is None else budget // spec[1]
            ring = StrataRingModuleList(obj, device=device, enable_timing=True, max_pinned_blocks=max_pinned)
            cached[attr] = ring
            verb = "Packed"
        else:
            continue
        rings[attr] = ring
        n_disk = len(ring._disk_plans)
        if budget is not None:
            budget = max(0, budget - (len(ring) - n_disk) * ring.slab_bytes)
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
            logger.info(
                f"[StrataRing] {len(ring) - ring.max_pinned_blocks - n_disk} blocks over max_pinned_ram_gb were pinned anyway: "
                f"{reason_str}",
            )
        q_tag = " [quantized]" if ring.has_quantized_weights else ""
        disk_tag = f", {n_disk} streamed from disk" if n_disk else ""
        dma_tag = "PINNED_DMA" if ring.is_pinned_dma else "UNPINNED"
        align_tag = ", 4KB-aligned" if ring.is_page_aligned else ""
        time_tag = f", packed in {ring.pack_s:.2f}s" if verb == "Packed" else ""
        logger.info(
            f"[StrataRing] {verb} {type(dm).__name__}.{attr}{q_tag}: "
            f"{len(ring)} x {ring.slab_bytes / (1024 ** 2):.1f} MB = {ring.total_gb:.2f} GB "
            f"({(len(ring) - n_disk) * ring.slab_bytes / 1e9:.2f} GB pinned RAM{disk_tag}) "
            f"[{dma_tag}{align_tag}] "
            f"(2-slot ring = {2 * ring.slab_bytes / (1024 ** 2):.1f} MB VRAM{time_tag})",
        )

    if not rings:
        raise RuntimeError(
            f"[StrataRing] No compatible homogeneous DiT ModuleList found on {type(dm).__name__}."
        )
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
    import comfy.float
    import comfy.lora
    import comfy.model_management
    import comfy.utils

    prefix = f"diffusion_model.{attr}."
    patch_bytes = _estimate_patch_bytes(raw_patches, prefix)
    stream_from_cpu = patch_bytes > int(max_gpu_lora_mb * 1024 * 1024)
    if stream_from_cpu:
        logger.info(
            f"[StrataRing] Streaming large LoRA per-layer from CPU RAM "
            f"({patch_bytes / (1024 ** 2):.0f} MB > {max_gpu_lora_mb:.0f} MB threshold -> 0 MB resident LoRA VRAM)",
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
        elif entry.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # Like ComfyUI's patch_weight_to_device: LoRA math in its LoRA compute dtype, then per-key seeded
            # stochastic rounding back to fp8 (one transient compute-dtype copy of the weight)
            def _make_fp8(patch: Callable[[torch.Tensor], None], seed: int, dtype: torch.dtype) -> Callable[[torch.Tensor], None]:
                def _apply_fp8(weight_view: torch.Tensor) -> None:
                    w = weight_view.to(dtype)
                    patch(w)
                    weight_view.copy_(comfy.float.stochastic_rounding(w, weight_view.dtype, seed=seed))

                return _apply_fp8

            fn = _make_fp8(fn, comfy.utils.string_to_seed(key), comfy.model_management.lora_compute_dtype(device))
        compiled.setdefault(layer_idx, []).append((param_name, fn))

    return compiled


def _add_refiner_offload_patch(m: Any) -> None:
    """In pure_ring_min_vram mode, free MiniMax H3's token_refiner VRAM (~1.5 GB) right after
    `preprocess_text_embeds()`, through an object patch on this patcher only."""
    import comfy.model_management as mm

    dm = m.model.diffusion_model
    if not hasattr(dm, "token_refiner") or not hasattr(dm, "preprocess_text_embeds"):
        return
    orig_pte = m.get_model_object("diffusion_model.preprocess_text_embeds")
    model_ref = weakref.ref(m.model)
    refiner_bytes = mm.module_size(dm.token_refiner)

    def _pte_and_partially_unload(*args: Any, **kwargs: Any) -> Any:
        out = orig_pte(*args, **kwargs)
        model = model_ref()
        patcher = model.current_patcher if model is not None else None
        if patcher is not None:
            freed = patcher.partially_unload(patcher.offload_device, refiner_bytes)
            if freed > 0:
                mm.soft_empty_cache()
                logger.info(
                    f"[StrataRing] Released auxiliary pre-loop weights ({freed / (1024 ** 2):.0f} MB VRAM) "
                    f"after preprocess_text_embeds",
                )
        return out

    m.add_object_patch("diffusion_model.preprocess_text_embeds", _pte_and_partially_unload)


def _take_ring_patches(patcher: Any, ring_attrs: tuple[str, ...]) -> None:
    """Move weight patches targeting streamed blocks from `patcher.patches` into its model_options.

    Patches on non-streamed head/tail layers stay in `patcher.patches`, so ComfyUI applies them normally.
    The patcher's weights then differ from its parent's, so both patch ids change.
    """
    prefixes = tuple(f"diffusion_model.{a}." for a in ring_attrs)
    saved = dict(patcher.model_options.get("_strata_ring_patches") or {})
    taken = [k for k in patcher.patches if k.startswith(prefixes)]
    for k in taken:
        saved[k] = saved.get(k, []) + patcher.patches.pop(k)
    if taken or "_strata_ring_fingerprint" not in patcher.model_options:
        patcher.model_options["_strata_ring_patches"] = saved
        patcher.model_options["_strata_ring_fingerprint"] = uuid.uuid4()
        patcher.patches_uuid = uuid.uuid4()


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
                        "tooltip": (
                            "VRAM headroom (GB) reserved for activations, attention, and VAE in auto_hybrid mode. "
                            "Video models (MiniMax, Wan, LTX, HunyuanVideo, CogVideo, Cosmos) use at least 8.0 GB; "
                            "pick pure_ring_min_vram for less."
                        ),
                    },
                ),
                "free_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Release GPU ring slabs right after KSampler finishes so VAE decode has maximum free VRAM. "
                            "Pinned host slabs stay warm in CPU RAM (0.00s repack on next prompt)."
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
                        "default": True,
                        "tooltip": (
                            "Read blocks beyond max_pinned_ram_gb from the checkpoint file each step (through ComfyUI's "
                            "comfy-aimdo reader) instead of pinning the whole model in host RAM. Hides behind compute "
                            "when a block computes slower than it reads, e.g. long or high-res video. Needs DynamicVRAM. "
                            "Off pins blocks up to ComfyUI's pinned-memory limit and streams the rest from disk."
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
                            "rest from disk. 0 streams every block from disk."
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
        disk_streaming: bool = True,
        max_pinned_ram_gb: float = 0.0,
    ) -> tuple[Any]:
        import comfy.model_management as mm
        from comfy.patcher_extension import CallbacksMP

        m = model.clone()
        dm = m.model.diffusion_model
        load_device = m.load_device if getattr(m.load_device, "type", "") == "cuda" else mm.get_torch_device()

        if dm not in _DM_RING_CACHE:
            # Pack from unpatched weights: unload any clone that holds block weights on the GPU or patched in place
            mm.unload_model_and_clones(m)
        if m.is_dynamic():
            # The ring streams the blocks itself: release RAM pins a stock run left on them
            m.partially_unload_ram(1e32)
        rings = _discover_or_attach_rings(dm, device=load_device, max_pinned_ram_gb=max_pinned_ram_gb if disk_streaming else None)
        ring_attrs = tuple(rings.keys())
        # Swap the block lists for this patcher only; ComfyUI restores the originals for other clones
        for attr, ring in rings.items():
            m.add_object_patch(f"diffusion_model.{attr}", ring)

        if vram_cache_mode == "pure_ring_min_vram":
            _add_refiner_offload_patch(m)

        # Block patches (LoRAs) move from ComfyUI's weight patches to the ring, per patcher
        _take_ring_patches(m, ring_attrs)

        if not m.is_dynamic():
            # Tell ComfyUI's VRAM manager the true compact GPU size (head/tail + 2 ring slabs per ring). DynamicVRAM
            # sizes its per-model buffers from this, and doesn't need it for free-memory decisions.
            m.size = mm.module_size(m.model) - sum(r.total_bytes - 2 * r.slab_bytes for r in rings.values())
        # Ensure mixed-precision head/tail layers (e.g. FP32 `self.first` in Krea 2 BF16)
        # always auto-cast to the activation dtype cleanly when full-loaded on GPU.
        m.force_cast_weights = True

        t_start = [0.0]

        def _prepare_rings(patcher: Any, device: Optional[torch.device] = None) -> None:
            dev = device if (device is not None and device.type == "cuda") else load_device
            # Also catch any LoRA attached downstream of StrataRingOffload
            _take_ring_patches(patcher, ring_attrs)
            saved_patches = patcher.model_options["_strata_ring_patches"]
            fingerprint = patcher.model_options["_strata_ring_fingerprint"]

            # Split VRAM budget across rings if a dual-stream model has >1 ModuleList
            n_rings = len(rings)
            headroom_gb = float(vram_headroom_gb)
            if vram_cache_mode == "pure_ring_min_vram":
                per_ring_cache = 0.0
            elif vram_cache_mode == "manual_gb":
                per_ring_cache = max(0.0, float(manual_cache_gb)) / n_rings
            else:
                per_ring_cache = -1.0  # auto_hybrid
                if any(h in type(dm).__name__.lower() for h in _VIDEO_MODEL_HINTS):
                    headroom_gb = max(headroom_gb, 8.0)  # video activations

            for attr, ring in rings.items():
                _RING_OWNERS[ring] = weakref.ref(patcher)
                # In auto_hybrid with >1 ring, reserve space for the other rings' 2 slabs too
                extra_other_rings_gb = sum(
                    2 * other.slab_bytes for a2, other in rings.items() if a2 != attr and not other._gpu_ready
                ) / (1024 ** 3)
                ring.ensure_gpu_ready(
                    device=dev,
                    cache_vram_gb=per_ring_cache,
                    vram_headroom_gb=headroom_gb + extra_other_rings_gb,
                    enable_timing=bool(log_stats),
                    # Counts VRAM that DynamicVRAM can evict from idle models, but not this model's own weights
                    free_vram_bytes=max(0, patcher.get_free_memory(dev) - (patcher.loaded_size() - patcher.model.model_loaded_weight_memory)),
                )
                if ring._active_patch_fingerprint != fingerprint or ring._resident_patched_fingerprint != fingerprint:
                    max_lora_mb = 512.0
                    compiled = (
                        _compile_layer_patch_fns(attr, ring, saved_patches, dev, max_gpu_lora_mb=max_lora_mb)
                        if saved_patches
                        else {}
                    )
                    ring.set_layer_patches(fingerprint, compiled)

        def _on_load(patcher: Any, device_to: Any, *args: Any, **kwargs: Any) -> None:
            dev = device_to if isinstance(device_to, torch.device) and device_to.type == "cuda" else load_device
            _prepare_rings(patcher, device=dev)

        def _on_pre_run(patcher: Any) -> None:
            _prepare_rings(patcher)
            for ring in rings.values():
                ring.reset_stats()
            t_start[0] = time.perf_counter()

        def _on_cleanup(patcher: Any) -> None:
            if not any(_owns(ring, patcher) for ring in rings.values()):
                return
            wall_s = time.perf_counter() - t_start[0] if t_start[0] > 0 else 0.0
            if log_stats and wall_s > 0.0:
                for attr, ring in rings.items():
                    if ring._step_count > 0:
                        st = ring.get_stats(wall_s)
                        logger.info(
                            f"[StrataRing] {type(dm).__name__}.{attr}: "
                            f"{st['steps_executed']} steps in {wall_s:.2f}s | "
                            f"resident={st['resident_blocks']}/{st['num_layers']} | "
                            f"ring_VRAM={st.get('ring_vram_mb', 0):.0f} MB | "
                            f"DMA={st.get('avg_dma_ms', 0):.1f}ms vs compute={st.get('avg_compute_ms', 0):.1f}ms | "
                            f"hidden={st.get('hidden_dma_pct', 100.0):.1f}%",
                        )
            t_start[0] = 0.0
            for ring in rings.values():
                if free_vram_after_sampling:
                    ring.set_layer_patches(None, {})
                    ring.release_gpu()
                else:
                    # Keep the VRAM slabs, but leave the blocks on their unpatched host weights for anything else
                    ring._bind_host()

        def _on_detach(patcher: Any, unpatch_all: bool = True) -> None:
            for ring in rings.values():
                if not _owns(ring, patcher):
                    continue
                ring.set_layer_patches(None, {})
                # A full unload also returns pinned RAM; switching clones keeps it warm
                ring.release_host_buffers() if unpatch_all else ring.release_disk_buffers()
                del _RING_OWNERS[ring]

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
