# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

# =============================================================================
# Latency comparison: legacy unguarded SIMD fallback vs guarded per-lane
#
# The kernels below use a pure discrete mask ((lane * 2) < BLOCK) whose
# masked-out lanes still point inside the allocation.  Such kernels are the
# cases that used to run through the full-tile load/RMW + arith.select
# lowering, and now run through the scalar per-lane lowering guarded by scf.if.
#
# Two lowerings are compared:
#   legacy : TRITON_ASCEND_ALLOW_UNSAFE_DISCRETE_MASK_FALLBACK=1
#            (full-tile load + select; store does a full read-modify-write)
#   per-lane: default (only masked-in lanes are touched)
#
# The lowering is selected while the pass pipeline is built from an
# environment variable, so each mode runs in a child process.  The child also
# verifies numerical results before timing, so a mode that silently falls back
# to the wrong path fails the test instead of producing bogus timings.
#
# Run this file directly to print the comparison table:
#   python3 test_discrete_mask_perf_compare.py
# =============================================================================

import json
import os
import subprocess
import sys
import time

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

_ENV_FLAG = "TRITON_ASCEND_ALLOW_UNSAFE_DISCRETE_MASK_FALLBACK"
_BENCH_PREFIX = "PERF_JSON:"

_DEFAULT_BLOCK = 1024
_DEFAULT_NPROG = 256
_ITERS = {"load": 50, "store": 50, "atomic": 10}


@triton.jit
def _disc_load_kernel(src, dst, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    offs = tl.program_id(0) * BLOCK + lane
    mask = (lane * 2) < BLOCK
    x = tl.load(src + offs, mask=mask, other=0.0)
    tl.store(dst + offs, x)


@triton.jit
def _disc_store_kernel(src, dst, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    offs = tl.program_id(0) * BLOCK + lane
    mask = (lane * 2) < BLOCK
    x = tl.load(src + offs)
    tl.store(dst + offs, x, mask=mask)


@triton.jit
def _disc_atomic_kernel(src, dst, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    offs = tl.program_id(0) * BLOCK + lane
    mask = (lane * 2) < BLOCK
    x = tl.load(src + offs)
    tl.atomic_add(dst + offs, x, mask=mask)


def _time_kernel(launch, iters):
    for _ in range(3):
        launch()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        launch()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / iters


def _bench_mode(mode, block, nprog):
    dtype = torch.float16
    device = "npu"
    n = block * nprog

    src = torch.randn(n, dtype=dtype, device=device)
    dst = torch.zeros(n, dtype=dtype, device=device)
    lane = torch.arange(block, device=device)
    valid = ((lane * 2) < block).repeat(nprog)
    expected = torch.where(valid, src, torch.zeros_like(src))

    compile_start = time.perf_counter()
    _disc_load_kernel[(nprog, )](src, dst, BLOCK=block)
    torch.npu.synchronize()
    compile_s = time.perf_counter() - compile_start
    assert torch.equal(dst, expected), f"[{mode}] discrete load result mismatch"

    dst.zero_()
    _disc_store_kernel[(nprog, )](src, dst, BLOCK=block)
    torch.npu.synchronize()
    assert torch.equal(dst, expected), f"[{mode}] discrete store result mismatch"

    dst.zero_()
    _disc_atomic_kernel[(nprog, )](src, dst, BLOCK=block)
    torch.npu.synchronize()
    assert torch.equal(dst, expected), f"[{mode}] discrete atomic result mismatch"

    load_ms = _time_kernel(lambda: _disc_load_kernel[(nprog, )](src, dst, BLOCK=block), _ITERS["load"])
    store_ms = _time_kernel(lambda: _disc_store_kernel[(nprog, )](src, dst, BLOCK=block), _ITERS["store"])
    dst.zero_()
    atomic_ms = _time_kernel(lambda: _disc_atomic_kernel[(nprog, )](src, dst, BLOCK=block), _ITERS["atomic"])

    result = {
        "mode": mode,
        "block": block,
        "nprog": nprog,
        "compile_s": round(compile_s, 3),
        "load_ms": load_ms,
        "store_ms": store_ms,
        "atomic_ms": atomic_ms,
    }
    print(_BENCH_PREFIX + json.dumps(result))


def _run_mode(mode, block=_DEFAULT_BLOCK, nprog=_DEFAULT_NPROG):
    env = os.environ.copy()
    env.pop(_ENV_FLAG, None)
    # The legacy/per-lane choice is not part of Triton's cache key, so force a
    # recompile in the child to make sure each mode builds its own pipeline.
    env["TRITON_ALWAYS_COMPILE"] = "1"
    if mode == "legacy":
        env[_ENV_FLAG] = "1"

    cmd = [sys.executable, os.path.abspath(__file__), "--bench", mode, str(block), str(nprog)]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(f"[{mode}] benchmark subprocess failed:\n"
                             f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_BENCH_PREFIX):
            return json.loads(line[len(_BENCH_PREFIX):])
    raise AssertionError(f"[{mode}] benchmark produced no result:\n{proc.stdout}\n{proc.stderr}")


def _print_comparison(legacy, per_lane):
    print("\nPure discrete mask latency: legacy full-load+select vs per-lane")
    print(f"  kernel shape: BLOCK={legacy['block']}, grid=({legacy['nprog']},), dtype=float16")
    print(f"  {'operation':<10} {'legacy(ms)':>12} {'per-lane(ms)':>14} {'per-lane/legacy':>18}")
    for op in ("load", "store", "atomic"):
        old = legacy[f"{op}_ms"]
        new = per_lane[f"{op}_ms"]
        print(f"  {op:<10} {old:>12.4f} {new:>14.4f} {new / old:>17.2f}x")
    print()


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--bench":
        mode = sys.argv[2]
        block = int(sys.argv[3])
        nprog = int(sys.argv[4])
        _bench_mode(mode, block, nprog)
        return

    legacy = _run_mode("legacy")
    per_lane = _run_mode("per-lane")
    _print_comparison(legacy, per_lane)


def test_pure_discrete_mask_perf_vs_legacy():
    """Compare the legacy full-load+select lowering with the new per-lane one.

    Both child processes assert numerical correctness before timing.  Timings
    are reported, not asserted, because absolute latency depends on the device.
    """
    legacy = _run_mode("legacy")
    per_lane = _run_mode("per-lane")

    for result in (legacy, per_lane):
        for op in ("load", "store", "atomic"):
            assert result[f"{op}_ms"] > 0, f"[{result['mode']}] {op} timing is not positive"

    _print_comparison(legacy, per_lane)


if __name__ == "__main__":
    main()
