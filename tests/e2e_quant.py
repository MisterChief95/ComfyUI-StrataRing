"""Real-model parity/perf check for quantized (int8/fp8/nvfp4) DiTs under ComfyUI DynamicVRAM.

Run stock and strata in separate processes (strata repacks the shared diffusion_model in place), then compare:
    set COMFYUI_ROOT=G:/AI/ComfyUI
    python tests/e2e_quant.py run sickOllie_krea2_full_int8.safetensors stock
    python tests/e2e_quant.py run sickOllie_krea2_full_int8.safetensors strata
    python tests/e2e_quant.py compare <out_dir>/<stem>_stock.pt <out_dir>/<stem>_strata.pt [<base_ref.pt>]
Add `--lora NAME.safetensors` to run both modes with a LoRA on the model.
Expected: Krea2 int8 is bit-exact (0.0). MiniMax H3 int8 drifts slightly because stock DynamicVRAM rounds the F16
adaln_proj bias to bf16 while the ring casts F16 -> fp32 exactly (with the bias rounded, every block matches 0.0).
LoRA on quantized weights is requantized in place on the ring slot to match stock ComfyUI's dynamic LoRA cast;
pass the no-LoRA stock output as <base_ref.pt> to see diff relative to the LoRA effect.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import threading
import time
from importlib import import_module
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COMFY = Path(os.environ.get("COMFYUI_ROOT") or REPO.parents[1])


def _compare(a_path: str, b_path: str, base_path: str | None) -> None:
    import torch

    a, b = torch.load(a_path), torch.load(b_path)
    for k in a["out"]:
        x, y = a["out"][k].float(), b["out"][k].float()
        line = f"{k}: max_abs_diff={(x - y).abs().max().item():.6g} mean_abs_diff={(x - y).abs().mean().item():.6g} ref_absmax={x.abs().max().item():.4g}"
        if base_path:
            # LoRA runs: how far apart the two LoRA'd outputs are, relative to how far the LoRA moved stock output
            base = torch.load(base_path)["out"][k].float()
            effect = (x - base).abs().mean().item()
            line += f" lora_effect_mean={effect:.6g} diff/effect={(x - y).abs().mean().item() / max(effect, 1e-12):.4f}"
        print(line)
    print("A:", json.dumps(a["info"]))
    print("B:", json.dumps(b["info"]))


def _run(args: argparse.Namespace) -> None:
    os.environ["MIMALLOC_PURGE_DELAY"] = "0"
    sys.path.insert(0, str(COMFY))
    import cuda_malloc  # noqa: F401  (same allocator backend as main.py)
    import comfy_aimdo.control

    comfy_aimdo.control.init(simple_vram_headroom=None, nvml_pressure=True)
    import torch
    import psutil
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.model_prefetch
    import comfy.sd
    import comfy.utils
    import folder_paths

    total = torch.cuda.get_device_properties(0).total_memory
    assert comfy_aimdo.control.init_devices((d.index, 0) for d in mm.get_all_torch_devices())
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True

    sys.path.insert(0, str(REPO.parent))
    nodes_mod = import_module(f"{REPO.name}.nodes")
    assert Path(nodes_mod.__file__).resolve().parent == REPO, nodes_mod.__file__

    proc = psutil.Process()
    private = lambda: getattr(proc.memory_info(), "private", None) or proc.memory_info().rss  # noqa: E731  (Windows private bytes; RSS elsewhere)
    rss = lambda: proc.memory_info().rss  # noqa: E731  (includes anonymous mmap slabs on Windows Working Set)
    peak = {"private": 0, "rss": 0, "min_avail": 1 << 62}
    stop = threading.Event()

    def _sample() -> None:
        while not stop.is_set():
            peak["private"] = max(peak["private"], private())
            peak["rss"] = max(peak["rss"], rss())
            peak["min_avail"] = min(peak["min_avail"], psutil.virtual_memory().available)
            time.sleep(0.1)

    threading.Thread(target=_sample, daemon=True).start()
    gb = lambda n: round(n / 1024 ** 3, 2)  # noqa: E731
    info: dict = {"mode": args.mode, "model": args.model, "lora": args.lora}

    t0 = time.perf_counter()
    patcher = comfy.sd.load_diffusion_model(folder_paths.get_full_path_or_raise("diffusion_models", args.model))
    info["load_s"] = round(time.perf_counter() - t0, 2)
    info["patcher"] = type(patcher).__name__
    assert isinstance(patcher, comfy.model_patcher.ModelPatcherDynamic), info["patcher"]
    if args.lora:
        lora_sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", args.lora), safe_load=True)
        patcher, _ = comfy.sd.load_lora_for_models(patcher, None, lora_sd, args.strength, 0)
        info["lora_block_keys"] = sum(1 for k in patcher.patches if k.startswith("diffusion_model.blocks."))
        info["lora_other_keys"] = len(patcher.patches) - info["lora_block_keys"]

    dm = patcher.model.diffusion_model
    device = mm.get_torch_device()
    dtype = patcher.model.get_dtype_inference()
    g = torch.Generator().manual_seed(args.seed)
    t = patcher.model.model_sampling.timestep(torch.tensor([0.6])).to(device)
    name = type(dm).__name__
    if name == "MiniMaxH3Model":
        video = torch.randn(1, dm.latents_dim, args.frames, args.height // 16, args.width // 16, generator=g)
        audio = torch.randn(1, dm.audio_latents_dim, 2, args.frames * 4, generator=g)
        ctx = torch.randn(1, 64, dm.condition_proj.in_features, generator=g)
        x_in = [video.to(device, dtype), audio.to(device, dtype)]

        def call():
            v, a = dm(x_in, t, ctx.to(device, dtype), transformer_options={})
            return {"video": v, "audio": a}
    elif name == "SingleStreamDiT":
        lat = torch.randn(1, dm.channels, args.height // 8, args.width // 8, generator=g)
        ctx = torch.randn(1, 64, dm.txtlayers * dm.txtdim, generator=g)

        def call():
            return {"x": dm(lat.to(device, dtype), t, ctx.to(device, dtype), transformer_options={})}
    elif name == "Anima":
        lat = torch.randn(1, dm.in_channels, 1, args.height // 8, args.width // 8, generator=g)
        ctx = torch.randn(1, 512, dm.blocks[0].cross_attn.k_proj.in_features, generator=g)

        def call():
            return {"x": dm(lat.to(device, dtype), t, ctx.to(device, dtype), transformer_options={})}
    else:
        raise SystemExit(f"no input recipe for {name}")
    info["malloc_graph"] = comfy.model_prefetch.malloc_graph_enabled(device)

    rings = {}
    m = patcher
    if args.mode == "strata":
        t0 = time.perf_counter()
        m = nodes_mod.StrataRingOffload().apply(
            patcher, vram_cache_mode=args.vram_mode, log_stats=True, disk_streaming=args.disk_gb is not None,
            max_pinned_ram_gb=args.disk_gb or 0.0, auto_pinned_ram=args.auto_pin,
            free_vram_after_sampling=not args.keep_vram,
        )[0]
        info["apply_s"] = round(time.perf_counter() - t0, 2)
        rings = nodes_mod._DM_RING_CACHE[dm]
        r = next(iter(rings.values()))
        info.update(wrapped=list(rings), quantized=r.has_quantized_weights, pinned=r.is_pinned_dma,
                    slabs=f"{len(r)} x {r.slab_bytes / 2 ** 20:.1f} MB", pack_s=round(r.pack_s, 2),
                    slab_total_gb=gb(r.total_bytes), private_after_pack_gb=gb(private()),
                    rss_after_pack_gb=gb(rss()))
        dm = m.model.diffusion_model

    # Several runs let auto_pinned_ram decide after run 1 and apply from run 2; output and stats are the last run's
    for _ in range(args.runs):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        mm.load_models_gpu([m])
        m.pre_run()
        torch.cuda.synchronize()
        info.setdefault("prepare_s", []).append(round(time.perf_counter() - t0, 2))
        with torch.inference_mode():
            out = {k: v.float().cpu() for k, v in call().items()}  # warm-up (also first-call pack/compile)
            for ring in rings.values():
                info["quant_patch_fns"] = sum(e.quant is not None for v in ring._layer_patch_fns.values() for e, _ in v)
                info["plain_patch_fns"] = sum(e.quant is None for v in ring._layer_patch_fns.values() for e, _ in v)
                assert info["quant_patch_fns"] + info["plain_patch_fns"] == info.get("lora_block_keys", 0), \
                    "LoRA patches did not all reach the streamed blocks"
                ring.reset_stats()
            torch.cuda.synchronize()
            times = []
            for _ in range(args.steps):
                t0 = time.perf_counter()
                again = call()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            info["deterministic"] = all(torch.equal(out[k], again[k].float().cpu()) for k in out)
        info["step_s"] = [round(x, 3) for x in times]
        info["vram_peak_alloc_gb"] = gb(torch.cuda.max_memory_allocated())
        info["device_used_gb"] = gb(total - torch.cuda.mem_get_info()[0])  # whole card, includes other processes
        for attr, ring in rings.items():
            st = ring.get_stats(sum(times))
            info[f"stats.{attr}"] = {k: st[k] for k in ("ring_vram_mb", "avg_dma_ms", "avg_compute_ms", "hidden_dma_pct", "resident_blocks")}
        m.cleanup()
        info.setdefault("run_step_s", []).append(info["step_s"])
        info["pinned_blocks"] = [r.max_pinned_blocks for r in rings.values()]
        info.setdefault("rss_after_run_gb", []).append(gb(rss()))
    if rings:
        before_priv = private()
        before_rss = rss()
        for ring in rings.values():
            ring.release_all()
        gc.collect()
        info["private_freed_by_release_all_gb"] = gb(before_priv - private())
        info["rss_freed_by_release_all_gb"] = gb(before_rss - rss())
    stop.set()
    time.sleep(0.2)
    info["peak_private_gb"] = gb(peak["private"])
    info["peak_rss_gb"] = gb(peak["rss"])
    info["min_avail_ram_gb"] = gb(peak["min_avail"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.model).stem + (f"__{Path(args.lora).stem}" if args.lora else "")
    path = out_dir / f"{stem}_{args.mode}.pt"
    torch.save({"out": out, "info": info}, path)
    print(json.dumps(info, indent=1))
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("mode", choices=("stock", "strata"))
    r.add_argument("--lora")
    r.add_argument("--strength", type=float, default=1.0)
    r.add_argument("--height", type=int, default=512)
    r.add_argument("--width", type=int, default=512)
    r.add_argument("--frames", type=int, default=1, help="latent frames (video models)")
    r.add_argument("--steps", type=int, default=1, help="timed forwards after one warm-up")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--vram-mode", default="pure_ring_min_vram", choices=("auto_hybrid", "pure_ring_min_vram"))
    r.add_argument("--disk-gb", type=float, help="disk_streaming with this max_pinned_ram_gb")
    r.add_argument("--auto-pin", action="store_true", help="auto_pinned_ram (needs --disk-gb; 0 = no ceiling)")
    r.add_argument("--runs", type=int, default=1, help="load/sample/cleanup cycles")
    r.add_argument("--keep-vram", action="store_true", help="free_vram_after_sampling off")
    r.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "strata_e2e"))
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("base", nargs="?")
    a = ap.parse_args()
    _run(a) if a.cmd == "run" else _compare(a.a, a.b, a.base)
