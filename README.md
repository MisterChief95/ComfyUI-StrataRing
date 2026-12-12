# ComfyUI-StrataRing

**Run full-precision 26 GB BF16 DiT models (Krea 2, Z-Image, Flux, Wan, Qwen-Image) on 8–12 GB GPUs at near-native speed — without 4-bit quantization artifacts.**

Drop a single node (`StrataRing Offload`) right before `KSampler` to replace per-tensor offloading with a **zero-allocation 2-slot contiguous 4 KB page-aligned pinned ring buffer**, **cross-step PCIe lookahead prefetch**, and **LoRA patching on the transient GPU slots**.

*Inspired by [Strata](https://github.com/Niko1221/Strata) — applying tiered memory streaming and async lookahead to full-precision Diffusion Transformers in ComfyUI.*

![Krea 2 + Kate (0.8) — 1024×1280: NVFP4 (Left) vs Original 26.28 GB BF16 via Strata Ring-Buffer (Right)](assets/krea2_kate_1024x1280_nvfp4_vs_bf16.png)
*Krea 2 Turbo + Kate LoRA (0.8), `1024×1280`, identical prompt, seed (`77`), CLIP (`Qwen3-VL-4B`), sampler (`euler / simple`, 8 steps), and VAE, with unscaled `376×376` 1:1 native pixel crops. Left: 4-bit NVFP4 (`7.67 GB`, `12.54 s` warm on clean 12 GB GPU). Right: Original full-precision BF16 (`26.28 GB`) via StrataRing (`21.14 s` warm, `3.05 GB` peak VRAM, **96.7% DMA hidden**, vs `30.33 s` / `10.71 GB` on stock `--async-offload 2`).*

---

## Why This Exists

When a full-precision BF16 DiT model (12–26+ GB) doesn't fit in an 8–12 GB GPU, users normally face two bad choices:

1. **4-bit quantization (NVFP4 / GGUF Q4)** — fits in VRAM, but degrades micro-textures, faces, and LoRA fidelity ("the Temu version").
2. **Per-tensor or synchronous block offloading** — issues dozens of fragmented PCIe transfers, FP32 scratch allocations, or per-block `cuda.synchronize()` stalls, leaving the GPU starved waiting on the bus.

Nothing magical here — **StrataRing** applies classic GPU systems engineering cleanly to ComfyUI DiT models:

- **1 coalesced `cudaMemcpyAsync` per DiT block:** Packs every block's parameters and buffers into a single 4 KB page-aligned, 256-byte-stride contiguous pinned host slab (`cudaMemoryTypeHost` / true hardware DMA).
- **2-slot ping-pong GPU arena (zero runtime `cudaMalloc`):** Pre-allocates only 2 GPU block slabs; compute runs on slot `i & 1` while the dedicated DMA stream prefetches block `(i + 1) % N` into slot `(i + 1) & 1`.
- **Cross-step lookahead prefetch:** While the last block of step `t` computes, block `0` of step `t + 1` is already arriving over PCIe (supports both even and odd block counts) — hiding **92–99.5% of PCIe transfer time** behind compute.
- **LoRA patching on immutable base slabs:** Base weights stay 1× in pinned RAM (works on 32 GB RAM machines). LoRA patches are applied in place on the transient GPU slots with ComfyUI's own `comfy.lora.calculate_weight`, so results match stock ComfyUI exactly (LoRA swaps need no repacking).
- **Auto-hybrid interleaved VRAM cache + ComfyUI DynamicVRAM compatibility:** Pins evenly interleaved blocks in spare VRAM above headroom when available, exposes zero-copy `_save_to_state_dict()` so ComfyUI `LoraLoader` works on cached models, and runs cleanly alongside ComfyUI's default `DynamicVRAM (comfy-aimdo)` without requiring `--disable-dynamic-vram`.

---

## Measured Results (Clean 12 GB RTX 5070, 0 MB background models)

**Hardware & disclosure:** Tested on an **RTX 5070 12 GB** attached via a **Beelink mini-PC eGPU dock (PCIe x8 link, ~9.7 GB/s sustained pinned H2D)**, `96 GB` system RAM, Ubuntu 24.04, PyTorch 2.13 + CUDA 13.0, ComfyUI `DynamicVRAM (comfy-aimdo)` enabled unless noted. On a standard desktop PCIe 4.0/5.0 x16 slot (25–50+ GB/s), DMA transfer latency is 3–5× shorter.

### 1. Krea 2 Turbo (`1024×1280`, 8 steps, `euler / simple`, clean `10.91 GB` free VRAM)

| Contender | Precision | LoRA | Cold / Warm Sampling | Peak VRAM (PyTorch alloc / res) | PCIe DMA Hidden | Notes |
|---|---|---|---:|---:|---:|---|
| **Stock ComfyUI (`DynamicVRAM / aimdo`)** | 4-bit NVFP4 (`7.67 GB`) | None | 15.18 s / **12.71 s** | ~7.7 GB* (aimdo VBAR) | — | Native Blackwell FP4 fast-path (fastest raw speed, 4-bit quant quality) |
| **Stock ComfyUI (`DynamicVRAM / aimdo`)** | 4-bit NVFP4 (`7.67 GB`) | Kate (`0.8`) | 16.65 s / **12.54 s** | ~7.9 GB* (aimdo VBAR) | — | Native FP4 fast-path on clean 12 GB GPU |
| **Stock ComfyUI (`--async-offload 2`)** | Full BF16 (`26.28 GB`) | None | 26.95 s / **24.39 s** | 10.20 / 10.65 GB | — | Per-tensor offload |
| **Stock ComfyUI (`--async-offload 2`)** | Full BF16 (`26.28 GB`) | Kate (`0.8`) | 33.26 s / **30.33 s** | 10.19 / 10.71 GB | — | Per-tensor offload + FP32 `LowVramPatch` |
| **`ComfyUI-StrataRing` (`pure_ring_min_vram`)** | **Full BF16 (`26.28 GB`)** | None | 21.95 s / **20.18 s** | **2.30 / 2.75 GB** | **97.1%** | **1.21× faster than stock BF16 offload at ~1/4 VRAM** |
| **`ComfyUI-StrataRing` (`pure_ring_min_vram`)** | **Full BF16 (`26.28 GB`)** | Kate (`0.8`) | 22.88 s / **21.14 s** | **2.50 / 3.05 GB** | **96.7%** | **1.43× faster than stock BF16 offload at ~1/3.5 VRAM, 0.003 s LoRA swap** |
| **`ComfyUI-StrataRing` (`auto_hybrid`, 4 GB headroom)** | **Full BF16 (`26.28 GB`)** | Kate (`0.8`) | 23.82 s / **21.61 s** | 7.35 / 7.90 GB | **98.5%** | `20.54 s` inner loop (`+1.0 s` slab re-alloc when `free_vram_after_sampling=True`) |

*\*Note: Under ComfyUI `DynamicVRAM (aimdo)`, model weights reside in aimdo's VBAR outside PyTorch's `max_memory_allocated()`. Note also that native 4-bit NVFP4 is naturally faster than BF16 (~12.5 s vs ~20.2 s) when the entire FP4 model fits cleanly in VRAM — StrataRing's goal is running full unquantized BF16 (or huge 40 GB video models) at near-native BF16 compute speed and minimal VRAM (`2.75–3.05 GB`), not beating native Blackwell FP4 Tensor Core throughput.*

### 2. Z-Image-Turbo BF16 (`12.31 GB`, `1024×1024`, 8 steps, NO LoRA) vs Working Stock `DynamicVRAM`

| Contender | Cold / Warm Wall (`comfy.sample`) | Inner 8-Step Loop | Peak VRAM (PyTorch) | DMA Hidden |
|---|---:|---:|---:|---:|
| **Stock ComfyUI (`DynamicVRAM / aimdo`)** | 11.75 s / **7.84 s** | — | ~10 GB* (aimdo VBAR) | — |
| **`ComfyUI-StrataRing` (`auto_hybrid`, 4 GB headroom)** | 10.57 s / **9.05 s** | **6.49 s** (`+2.5 s` slab re-alloc if `free_vram_after_sampling=True`) | 7.27 / 7.58 GB | **100.0%** |
| **`ComfyUI-StrataRing` (`pure_ring_min_vram`)** | 10.34 s / **9.69 s** | **8.39 s** | **1.19 / 1.50 GB** | **81.5%** |

### Additional Live ComfyUI Verification
- **MiniMax H3 Video + Stereo Audio BF16 (`minimax_h3_fl2va_pruned_bf16`, `40.2 GB` + `1.82 GB` 4-step BF16 Turbo LoRA) on RTX 5070 12 GB (`pure_ring_min_vram`):**
  - `640×800`, 73 frames (`3.04 s` @ 24 fps + 32 kHz stereo AAC audio), 4 steps: **`45.55 s` sampling (`11.35 s/step`)**, **`1477 MB` ring VRAM (`6.43 GB` peak VRAM)**, **`91.7%` PCIe DMA hidden** (`78.5 ms` DMA vs `221.2 ms` compute), `+16.14 s` Video+Audio VAE decode.
  - `640×800`, 192 frames (`8.00 s` synchronized speech + audio), 4 steps: **`159.37 s` sampling (`39.78 s/step`)**, **`1477 MB` ring VRAM (`8.74 GB` peak VRAM)**, **`90.8%` PCIe DMA hidden** (`79.0 ms` DMA vs `789.6 ms` compute), `+33.49 s` VAE decode.
  - `768×960`, 362 frames (`15.08 s` native 768p synchronized speech + audio, ~77k tokens), 4 steps: **`794.9 s` sampling (`198.6 s/step`, stock node)**, **`1477 MB` ring VRAM (`9.12 GB` peak allocated / `9.90 GB` reserved VRAM)**, `79.4 ms` DMA vs `3884.0 ms` compute per layer, `+89.9 s` VAE decode. Enabled by per-layer large-LoRA streaming (`0 MB` resident LoRA VRAM) and long-context activation savers (chunked SwiGLU MLP + early QKV free), which StrataRing no longer installs: use the KJNodes MiniMax low-memory nodes for them. Sample clip (with 0.95s local `ChatterboxVC` voice cleanup): [minimax_h3_bf16_kate_768x960_15s_chatterboxvc.mp4](assets/minimax_h3_bf16_kate_768x960_15s_chatterboxvc.mp4).
  - ![MiniMax H3 BF16 (40.2 GB) Video+Audio on RTX 5070 12 GB — 4-frame strip](assets/minimax_h3_bf16_kate_640x800_73f_strip.png)
- **Native `QuantizedTensor` streaming (`int8_convrot`, `fp8`, `mxfp8`, `nvfp4`, `w4a8`) on RTX 5070 12 GB:**
  - Live ComfyUI 8-step `1024×1024` on a `13.5 GB` INT8 (`TensorWiseINT8Layout`) model: **`10.24 s`** (`829 MB` ring VRAM, `2.66 GB` peak VRAM, native INT8 Tensor Core kernel) and **`17.04 s`** with a 224-key LoRA (`3.04 GB` peak VRAM, **98.8% DMA hidden**, `0.00 s` repack).
- **Live `comfyui.service` E2E (`DynamicVRAM` enabled, `1024×1280`, Krea 2 BF16 + Kate LoRA `0.8`, including VAE decode):**
  - Warm prompt end-to-end: **`21.70 s`** (`21.00 s` sampling, `ring_VRAM = 1656 MB`, **92.9% DMA hidden**).
- **Z-Image-Turbo BF16 (`12.31 GB`, `1536×1536`):** `~11.6 s`, `~2.0 GB` peak VRAM, **99.5% DMA hidden**.
- **Bit-exact parity:** `max_abs_diff = 0.000000` (Base BF16 vs restored Base BF16 after attaching & removing 224-key LoRA; verified across plain BF16, lazy `list(self.blocks)` prefetch-queue models, and `QuantizedTensor`).
- **Verified hardware DMA:** `cudaPointerGetAttributes` confirms `type=1 (cudaMemoryTypeHost / PINNED_DMA)`, 4 KB page-aligned slabs (`data_ptr() % 4096 == 0`), `0.23 ms` CPU launch overhead for an `828 MB` async copy (`89.3 ms` GPU Copy Engine transfer at `9.72 GB/s`).

---

## Installation

### Option 1: Comfy Registry / ComfyUI-Manager (Recommended)

```bash
comfy node install strataring
```

Or search for **StrataRing** in ComfyUI-Manager ([Comfy Registry page](https://registry.comfy.org/publishers/shinylark98/nodes/strataring)).

### Option 2: Manual `git clone`

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/MisterChief95/ComfyUI-StrataRing.git
```

No extra Python dependencies required — pure PyTorch + CUDA.

---

## Usage in ComfyUI

Insert **`StrataRing Offload (Zero-Stall BF16)`** (`model_patches/memory`) **after** any `LoraLoader` nodes and right before `KSampler`:

```
[UNETLoader / CheckpointLoader (BF16)] ──▶ [LoraLoader (optional)] ──▶ [StrataRing Offload] ──▶ [KSampler] ──▶ [VAEDecode]
```

StrataRing swaps the block list through a ModelPatcher object patch, so only the MODEL it outputs streams. Bypassing the node, or a branch from the same loader that skips it, runs stock ComfyUI with its own LoRAs.

### Node Parameters

| Parameter | Default | Description |
|---|---|---|
| `vram_cache_mode` | `auto_hybrid` | `auto_hybrid` pins interleaved blocks in spare VRAM above headroom; `pure_ring_min_vram` strictly uses 2 GPU slabs (lowest VRAM, ideal for 6–8 GB cards); `manual_gb` pins up to `manual_cache_gb`. |
| `manual_cache_gb` | `0.0` | Extra VRAM budget (GB) for interleaved resident blocks when `vram_cache_mode = manual_gb`. |
| `vram_headroom_gb` | `3.5` | VRAM kept free for activations, attention, and VAE in `auto_hybrid` mode. Video models (MiniMax, Wan, LTX, HunyuanVideo, CogVideo, Cosmos) are raised to at least `8.0`; use `pure_ring_min_vram` to go lower. |
| `free_vram_after_sampling` | `True` | Frees GPU ring slabs immediately after `KSampler` finishes so VAE decode gets maximum VRAM. Pinned host slabs remain warm in CPU RAM (`0.00 s` repack on the next prompt). |
| `disk_streaming` | `True` | Reads blocks beyond `max_pinned_ram_gb` from the checkpoint file each step through ComfyUI's `comfy-aimdo` reader instead of pinning the whole model in RAM. Needs DynamicVRAM (ComfyUI's default); without it every block is pinned. |
| `max_pinned_ram_gb` | `0.0` | With `disk_streaming` on, pins up to this many GB of interleaved blocks in RAM and streams the rest. Raise it for short or low-res jobs where a block computes faster than it reads. |
| `log_stats` | `True` | Prints a 1-line summary (`hidden_dma_pct`, compute vs DMA ms, resident blocks, ring VRAM) after sampling. |

### Supported Model Families

Automatically discovers any homogeneous DiT `ModuleList` using **plain BF16/FP16/FP32/FP8 tensors** OR **ComfyUI `QuantizedTensor` containers** (`int8_convrot`, `fp8`, `mxfp8`, `nvfp4`, `w4a8`, `w4a4_convrot`), including models that use ComfyUI's `make_prefetch_queue(list(self.blocks))` pattern:
- **MiniMax H3 Video + Audio** (`blocks`) — verified live E2E on `40.2 GB` BF16
- **Krea 2 / Krea 2 Turbo** (`blocks`) — verified live E2E on `26.28 GB` BF16, `13.5 GB` INT8, and `7.67 GB` NVFP4
- **Z-Image / Lumina 2** (`layers`) — verified live E2E on `12.31 GB` BF16
- **LTX-2** (`transformer_blocks`, lazy prefetch-queue compatible)
- **Flux / Chroma / HunyuanVideo** (`double_blocks` + `single_blocks`)
- **Wan 2.1 / Wan 2.2 / Anima / Cosmos / CogVideoX** (`blocks`)
- **Qwen-Image** (`transformer_blocks`)

*(Note: On plain `float8_e4m3fn` / `float8_e5m2` checkpoints, LoRAs are computed in ComfyUI's LoRA compute dtype on a temporary copy of each patched weight and written back with ComfyUI's seeded stochastic rounding, so they cost one transient weight-sized buffer per layer instead of zero.)*

*(Note: Blocks are freed incrementally during slab packing to keep peak host RAM close to ~1× model size. External GGUF/bitsandbytes custom wrappers outside ComfyUI's `QuantizedTensor` are skipped.)*

---

## Requirements & Notes

- **System RAM:** With `disk_streaming` (default) pinned RAM is `max_pinned_ram_gb` plus two staging blocks; the OS file cache may also hold the checkpoint, which Windows frees under pressure. With `disk_streaming` off, blocks are pinned up to ComfyUI's pinned-memory limit (40% of RAM on Windows) and the rest stream from disk. All pins go through ComfyUI's pin budget, and a full model unload returns them.
- **Core:** [`ring_streamer.py`](ring_streamer.py) pins host RAM through `comfy.model_management`; its disk tier uses `comfy-aimdo` and ComfyUI's checkpoint file tags.

## Credits & Inspiration

- Inspired by [**Niko1221/Strata**](https://github.com/Niko1221/Strata) and its tiered streaming / lookahead memory philosophy.
- Built and verified as part of the [**Direct**](https://github.com/alexeyvolkoff/direct) local AI ecosystem.

## License

Apache-2.0
