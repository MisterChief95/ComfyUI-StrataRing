"""Load a model the way ComfyUI does (DynamicVRAM/aimdo on), report host RAM through load and
Strata packing, then sample with random conditioning in pure_ring_min_vram and print Strata stats.

Usage: python bench/compute_bench.py krea2 <model> <width> <height> [--steps N]
       python bench/compute_bench.py h3 <model> <width> <height> --frames F [--steps N]
Options: --pinned-gb G (enable disk_streaming with this max_pinned_ram_gb, 0 = all from disk), --save out.pt (final latent, for parity),
         --lora path.safetensors (strength 1.0)
"""
import argparse
import gc
import importlib
import os
import sys
import time

COMFY = "G:/AI/ComfyUI"
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(COMFY)

import psutil  # noqa: E402
import torch  # noqa: E402

proc = psutil.Process()


def ram(tag):
    m = proc.memory_info()
    vm = psutil.virtual_memory()
    print(f"[ram] {tag:28s} wset={m.rss / 2**30:6.2f} GB peak_wset={m.peak_wset / 2**30:6.2f} GB "
          f"private={m.private / 2**30:6.2f} GB peak_private={m.peak_pagefile / 2**30:6.2f} GB "
          f"sys_avail={vm.available / 2**30:6.2f} GB", flush=True)


import comfy_aimdo.control  # noqa: E402
comfy_aimdo.control.init(simple_vram_headroom=None, nvml_pressure=True)
import comfy.model_management as mm  # noqa: E402
import comfy.memory_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
assert comfy_aimdo.control.init_devices((d.index, 0) for d in mm.get_all_torch_devices())
comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
comfy.memory_management.aimdo_enabled = True

import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import nodes as comfy_nodes  # noqa: E402

strata = importlib.import_module(os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + ".nodes")


def file_slice_coverage(blocks):
    total = backed = 0
    for p in blocks[0].parameters():
        ts = [p.data]
        if hasattr(p.data, "_qdata"):
            ts = [p.data._qdata] + [v for v in vars(p.data._params).values() if isinstance(v, torch.Tensor)]
        for t in ts:
            n = t.numel() * t.element_size()
            total += n
            if getattr(t.untyped_storage(), "_comfy_tensor_file_slice", None) is not None:
                backed += n
    return backed, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("krea2", "h3"))
    ap.add_argument("path")
    ap.add_argument("w", type=int)
    ap.add_argument("h", type=int)
    ap.add_argument("--frames", type=int, default=73)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--pinned-gb", type=float)
    ap.add_argument("--save")
    ap.add_argument("--lora")
    a = ap.parse_args()
    kind, path, w, h, frames, steps = a.kind, a.path, a.w, a.h, a.frames, a.steps
    ram("start")
    t0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(path)
    print(f"load_diffusion_model: {time.perf_counter() - t0:.1f}s, patcher={type(model).__name__}")
    ram("after load")
    if a.lora:
        model, _ = comfy.sd.load_lora_for_models(model, None, comfy.utils.load_torch_file(a.lora, safe_load=True), 1.0, 0)
        print(f"lora: {len(model.patches)} patched keys")
    dm = model.model.diffusion_model
    backed, total = file_slice_coverage(dm.blocks)
    print(f"block 0 tensor bytes file-backed (_comfy_tensor_file_slice): {backed / 2**20:.1f} / {total / 2**20:.1f} MB")

    torch.manual_seed(0)
    if kind == "krea2":
        ctx = torch.randn(1, 256, dm.txtlayers * dm.txtdim) * 0.5
        positive = [[ctx, {}]]
        latent = {"samples": torch.zeros(1, 16, h // 8, w // 8)}
    else:
        import comfy_extras.nodes_minimax_h3 as h3n
        ctx = torch.randn(1, 256, dm.condition_proj.weight.shape[1]) * 0.5
        positive = [[ctx, {}]]
        latent, _ = h3n._empty_av_latent(w, h, frames)
    negative = [[torch.zeros_like(ctx), {}]]

    m = strata.StrataRingOffload().apply(model, "pure_ring_min_vram", 0.0, 3.5, False, True,
                                         a.pinned_gb is not None, a.pinned_gb or 0.0)[0]
    ram("after strata pack")
    gc.collect()

    for run in range(2):
        t0 = time.perf_counter()
        out = comfy_nodes.common_ksampler(m, 0, steps, 1.0, "euler", "simple", positive, negative, latent)[0]["samples"]
        torch.cuda.synchronize()
        print(f"run {run}: sampling {steps} steps wall {time.perf_counter() - t0:.2f}s", flush=True)
        ram(f"after run {run}")
    if a.save:
        torch.save(list(out.unbind()) if out.is_nested else [out], a.save)
    for attr, ring in strata._DM_RING_CACHE[dm].items():
        comp = sorted(s.elapsed_time(e) for s, e in ring._comp_events) if ring._comp_events else []
        if comp:
            print(f"{attr}: per-block compute ms (last run, {len(comp)} calls) "
                  f"min={comp[0]:.1f} med={comp[len(comp) // 2]:.1f} max={comp[-1]:.1f}; slab={ring.slab_bytes / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
