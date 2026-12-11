"""Real-model check that StrataRing only changes the patcher it returns (bypass / branches stay stock).

In one process, on one loaded model, alternate stock and StrataRing clones and require each output to be bit-exact
against its stock reference:
    set COMFYUI_ROOT=G:/AI/ComfyUI
    python tests/e2e_bypass.py sickOllie_krea2_full_int8.safetensors
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from importlib import import_module
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COMFY = Path(os.environ.get("COMFYUI_ROOT") or REPO.parents[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    sys.path.insert(0, str(COMFY))
    import cuda_malloc  # noqa: F401  (same allocator backend as main.py)
    import comfy_aimdo.control

    comfy_aimdo.control.init(simple_vram_headroom=None, nvml_pressure=True)
    import torch
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.sd
    import folder_paths

    assert comfy_aimdo.control.init_devices((d.index, 0) for d in mm.get_all_torch_devices())
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True
    sys.path.insert(0, str(REPO.parent))
    nodes_mod = import_module(f"{REPO.name}.nodes")
    node = nodes_mod.StrataRingOffload()

    base = comfy.sd.load_diffusion_model(folder_paths.get_full_path_or_raise("diffusion_models", args.model))
    dm = base.model.diffusion_model
    assert type(dm).__name__ == "SingleStreamDiT", type(dm).__name__
    device = mm.get_torch_device()
    dtype = base.model.get_dtype_inference()
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(1, dm.channels, args.size // 8, args.size // 8, generator=g).to(device, dtype)
    ctx = torch.randn(1, 64, dm.txtlayers * dm.txtdim, generator=g).to(device, dtype)
    t = base.model.model_sampling.timestep(torch.tensor([0.6])).to(device)

    # Synthetic LoRA: weight diffs on a few block weights plus one head/tail weight
    sd = base.model.state_dict()
    keys = [k for k in sd if k.startswith("diffusion_model.blocks.") and k.endswith(".weight") and sd[k].ndim == 2]
    keys = [k for k in keys if k.split(".")[2] in ("0", "3", "7")][:6]
    keys += [next(k for k in sd if not k.startswith("diffusion_model.blocks.") and k.endswith(".weight") and sd[k].ndim == 2)]
    diffs = {}
    for k in keys:
        w = sd[k].dequantize() if hasattr(sd[k], "dequantize") else sd[k]
        diffs[k] = (torch.randn(w.shape, generator=g) * w.float().std() * 0.05).to(torch.bfloat16)
    lora = base.clone()
    assert len(lora.add_patches({k: (d,) for k, d in diffs.items()}, 1.0)) == len(keys)
    del sd

    def run(p: object) -> torch.Tensor:
        mm.load_models_gpu([p])
        p.pre_run()
        with torch.inference_mode():
            out = dm(lat, t, ctx, transformer_options={}).float().cpu()
        p.cleanup()
        return out

    def check(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
        diff = (got - ref).abs().max().item()
        print(f"{name}: max_abs_diff={diff:.6g}", flush=True)
        assert diff == 0.0, name

    stock = run(base)
    stock_lora = run(lora)
    assert not torch.equal(stock, stock_lora), "synthetic LoRA had no effect"

    strata = node.apply(lora)[0]
    check("strata+lora", run(strata), stock_lora)
    check("bypassed (base) after strata", run(base), stock)
    check("branch lora without strata", run(lora), stock_lora)
    check("strata+lora again", run(strata), stock_lora)

    # Kept VRAM with every block resident (pinned): residents hold LoRA-patched weights between runs
    keep = node.apply(lora, vram_cache_mode="auto_hybrid", disk_streaming=False, free_vram_after_sampling=False)[0]
    check("keep-vram strata+lora", run(keep), stock_lora)
    check("keep-vram strata+lora again", run(keep), stock_lora)
    check("base after keep-vram", run(base), stock)
    check("keep-vram after base", run(keep), stock_lora)

    # A per-block object patch bound to the original block (KJNodes style) must run in stock and in the ring
    calls = [0]
    kj = lora.clone()
    blk = kj.get_model_object("diffusion_model.blocks.2")
    orig_forward = type(blk).forward

    def counted_forward(self, *a, **kw):
        calls[0] += 1
        return orig_forward(self, *a, **kw)

    kj.add_object_patch("diffusion_model.blocks.2.forward", types.MethodType(counted_forward, blk))
    check("stock per-block patch", run(kj), stock_lora)
    assert calls[0] == 1
    check("strata over per-block patch", run(node.apply(kj)[0]), stock_lora)
    assert calls[0] == 2, calls
    check("base after per-block patch", run(base), stock)
    assert calls[0] == 2, "per-block object patch leaked into the base model"
    print("PASS: e2e_bypass")


if __name__ == "__main__":
    main()
