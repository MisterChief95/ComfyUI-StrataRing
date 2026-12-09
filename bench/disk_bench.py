"""Measure unbuffered NVMe -> pinned RAM -> GPU throughput on Windows.

Usage: python bench/disk_bench.py <file.safetensors> [block_prefix]
"""
import ctypes
import ctypes.wintypes as wt
import json
import re
import struct
import sys
import threading
import time

import torch

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = wt.HANDLE
k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.CloseHandle.argtypes = [wt.HANDLE]

ALIGN = 4096


class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]


def open_unbuffered(path):
    h = k32.CreateFileW(path, 0x80000000, 1, None, 3, 0x20000000, None)  # GENERIC_READ, SHARE_READ, OPEN_EXISTING, NO_BUFFERING
    if h is None or h == wt.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return h


def pread(h, ptr, off, n):
    ov = OVERLAPPED(0, 0, off & 0xFFFFFFFF, off >> 32, None)
    got = wt.DWORD(0)
    if not k32.ReadFile(h, ptr, n, ctypes.byref(got), ctypes.byref(ov)):
        raise ctypes.WinError(ctypes.get_last_error())
    if got.value <= n - ALIGN:  # only a sector-rounded tail may lie past EOF
        raise OSError(f"short read: {got.value} of {n} bytes at {off}")


def read_range(handles, buf_ptr, off, n, chunk):
    """Read aligned [off, off+n) into buf_ptr using len(handles) threads pulling `chunk`-sized pieces."""
    pieces = [(o, min(chunk, n - o)) for o in range(0, n, chunk)]
    if len(handles) == 1:
        for o, m in pieces:
            pread(handles[0], buf_ptr + o, off + o, m)
        return
    lock = threading.Lock()
    it = iter(pieces)

    def worker(h):
        while True:
            with lock:
                p = next(it, None)
            if p is None:
                return
            pread(h, buf_ptr + p[0], off + p[0], p[1])

    ts = [threading.Thread(target=worker, args=(h,)) for h in handles]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def block_runs(path, prefix):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    pat = re.compile(re.escape(prefix) + r"(\d+)\.")
    blocks = {}
    for k, v in hdr.items():
        m = pat.match(k)
        if m:
            a, b = v["data_offsets"]
            blocks.setdefault(int(m.group(1)), []).append((8 + n + a, 8 + n + b))
    out = []
    for i in sorted(blocks):
        runs = []
        for a, b in sorted(blocks[i]):
            if runs and runs[-1][1] == a:
                runs[-1][1] = b
            else:
                runs.append([a, b])
        out.append(runs)
    return out


def main():
    path = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else "model.diffusion_model.blocks."
    import os
    fsize = os.path.getsize(path)
    blocks = block_runs(path, prefix)
    blk_bytes = [sum(b - a for a, b in r) for r in blocks]
    print(f"{path}: {fsize / 1e9:.2f} GB, {len(blocks)} blocks x {blk_bytes[0] / 2**20:.1f} MB, runs/block={len(blocks[0])}")

    cap = 1 << 30  # 1 GB pinned staging, 1 slab on GPU
    buf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
    assert buf.data_ptr() % ALIGN == 0
    ptr = buf.data_ptr()
    handles = [open_unbuffered(path) for _ in range(16)]

    # Each test reads a different region so nothing is served twice from the SSD's own cache.
    region = [0]

    def next_region(n):
        off = region[0]
        if off + n > fsize - ALIGN:
            off = 0
        region[0] = (off + n + ALIGN - 1) & ~(ALIGN - 1)
        return off

    def bench(name, n, threads, chunk, reps=3):
        n = n & ~(ALIGN - 1)
        best = []
        for _ in range(reps):
            off = next_region(n)
            t0 = time.perf_counter()
            read_range(handles[:threads], ptr, off, n, chunk)
            best.append(n / (time.perf_counter() - t0) / 1e9)
        print(f"  {name:42s} {n / 2**20:7.0f} MB  thr={threads:2d} chunk={chunk >> 20:3d} MB  "
              f"GB/s min/med/max = {min(best):.2f}/{sorted(best)[len(best) // 2]:.2f}/{max(best):.2f}")

    print("sequential single-thread:")
    for chunk in (1 << 20, 8 << 20, 64 << 20):
        bench("seq 1 GB", cap, 1, chunk)
    print("multi-thread (queue depth = threads):")
    for thr in (2, 4, 8, 16):
        for chunk in (1 << 20, 4 << 20):
            bench("seq 1 GB", cap, thr, chunk)
    print("block-sized reads (~400 MB):")
    for thr, chunk in ((1, 64 << 20), (4, 4 << 20), (8, 2 << 20), (8, 4 << 20), (16, 2 << 20)):
        bench("one block-size read", blk_bytes[0], thr, chunk)

    print("per-block gather from real layout (aligned superset of each run):")
    for thr, chunk in ((1, 64 << 20), (8, 4 << 20), (16, 2 << 20)):
        t0 = time.perf_counter()
        read = 0
        times = []
        for runs in blocks:
            tb = time.perf_counter()
            dst = 0
            for a, b in runs:
                a0 = a & ~(ALIGN - 1)
                b0 = (b + ALIGN - 1) & ~(ALIGN - 1)
                read_range(handles[:thr], ptr + dst, a0, b0 - a0, chunk)
                dst += b0 - a0
                read += b0 - a0
            times.append((time.perf_counter() - tb) * 1000)
        dt = time.perf_counter() - t0
        useful = sum(blk_bytes)
        print(f"  gather all {len(blocks)} blocks thr={thr:2d} chunk={chunk >> 20} MB: useful {useful / dt / 1e9:.2f} GB/s "
              f"(raw {read / dt / 1e9:.2f}), per-block ms med={sorted(times)[len(times) // 2]:.1f} max={max(times):.1f}")

    print("pinned -> GPU copy:")
    dev = torch.empty(blk_bytes[0] + ALIGN, dtype=torch.uint8, device="cuda")
    src = buf[: dev.numel()]
    s = torch.cuda.Stream()
    for _ in range(2):
        with torch.cuda.stream(s):
            dev.copy_(src, non_blocking=True)
    s.synchronize()
    evs = []
    for _ in range(10):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s):
            e0.record(s)
            dev.copy_(src, non_blocking=True)
            e1.record(s)
        evs.append((e0, e1))
    s.synchronize()
    ms = [a.elapsed_time(b) for a, b in evs]
    print(f"  H2D {dev.numel() / 2**20:.0f} MB: med {sorted(ms)[5]:.2f} ms = {dev.numel() / (sorted(ms)[5] / 1000) / 1e9:.2f} GB/s")

    print("disk read + concurrent H2D (8 thr, 4 MB chunks) on a different buffer:")
    half = blk_bytes[0] & ~(ALIGN - 1)
    stop = threading.Event()

    def h2d_loop():
        with torch.cuda.stream(s):
            while not stop.is_set():
                dev.copy_(buf[cap - dev.numel():], non_blocking=True)
                s.synchronize()

    t = threading.Thread(target=h2d_loop)
    t.start()
    bench("block read while H2D busy", half, 8, 4 << 20)
    stop.set()
    t.join()

    for h in handles:
        k32.CloseHandle(h)


if __name__ == "__main__":
    main()
