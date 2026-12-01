"""PyTorch version of the two PVCNN kernels of the decoder's point encoder.

SuperFlex compiles its PVCNN voxelization kernels at import time (torch.utils.cpp_extension, needs nvcc and
ninja). `select_backend()` keeps that path by default and falls back to the PyTorch functions below when the
build is not possible, or when ASAP_PVCNN_BACKEND=torch is set. The fallback computes the same average-pool
voxelization and trilinear devoxelization (same index and weight formulas as the kernels; floating-point
summation order may differ in the last bits).
"""
import os
import sys
import types

import torch


def avg_voxelize(features, coords, resolution):
    """features (B,C,N), integer voxel coords (B,3,N) -> mean feature per voxel (B,C,R,R,R)."""
    B, C, N = features.shape
    r = int(resolution)
    coords = coords.long()
    ind = coords[:, 0] * r * r + coords[:, 1] * r + coords[:, 2]                       # (B,N)
    cnt = torch.zeros(B, r ** 3, device=features.device, dtype=features.dtype)
    cnt.scatter_add_(1, ind, torch.ones_like(ind, dtype=features.dtype))
    w = 1.0 / cnt.gather(1, ind)                                                        # (B,N)
    out = torch.zeros(B, C, r ** 3, device=features.device, dtype=features.dtype)
    out = out.scatter_add(2, ind[:, None].expand(-1, C, -1), features * w[:, None])
    return out.view(B, C, r, r, r)


def trilinear_devoxelize(features, coords, resolution, is_training=True):
    """features (B,C,R,R,R), continuous voxel coords (B,3,N) -> trilinear samples (B,C,N)."""
    B, C = features.shape[:2]
    r = int(resolution)
    feat = features.reshape(B, C, -1)
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    xl, yl, zl = torch.floor(x), torch.floor(y), torch.floor(z)
    x1, y1, z1 = x - xl, y - yl, z - zl
    x0, y0, z0 = 1.0 - x1, 1.0 - y1, 1.0 - z1
    i000 = xl.long() * r * r + yl.long() * r + zl.long()
    dz = (z1 > 0).long()
    dy = (y1 > 0).long() * r
    dx = (x1 > 0).long() * r * r
    corners = [(x0 * y0 * z0, i000), (x0 * y0 * z1, i000 + dz), (x0 * y1 * z0, i000 + dy),
               (x0 * y1 * z1, i000 + dy + dz), (x1 * y0 * z0, i000 + dx), (x1 * y0 * z1, i000 + dx + dz),
               (x1 * y1 * z0, i000 + dx + dy), (x1 * y1 * z1, i000 + dx + dy + dz)]
    out = 0
    for wgt, idx in corners:
        out = out + wgt[:, None] * feat.gather(2, idx[:, None].expand(-1, C, -1))
    return out


_SELECTED = None


def select_backend(verbose=True):
    """'cuda' (SuperFlex's compiled kernels) or 'torch' (this module). Call before importing SuperFlex."""
    global _SELECTED
    if _SELECTED:
        return _SELECTED
    want = os.environ.get("ASAP_PVCNN_BACKEND", "auto").lower()
    if want != "torch":
        try:
            import superflex.functional  # noqa: F401  (JIT-compiles the kernels on first use)
            _SELECTED = "cuda"
            return _SELECTED
        except Exception as e:  # missing nvcc / ninja / compiler
            if want == "cuda":
                raise
            if verbose:
                print(f"[asap] PVCNN CUDA kernels unavailable ({type(e).__name__}: {str(e)[:160]}); "
                      "using the PyTorch fallback", flush=True)
            for k in [k for k in sys.modules if k.startswith("superflex.functional")]:
                del sys.modules[k]
    mod = types.ModuleType("superflex.functional")
    mod.avg_voxelize = avg_voxelize
    mod.trilinear_devoxelize = trilinear_devoxelize
    sys.modules["superflex.functional"] = mod
    import superflex
    superflex.functional = mod
    _SELECTED = "torch"
    if verbose and want == "torch":
        print("[asap] PVCNN backend: PyTorch fallback (ASAP_PVCNN_BACKEND=torch)", flush=True)
    return _SELECTED
