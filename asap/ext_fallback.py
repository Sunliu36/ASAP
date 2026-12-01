"""Pure-PyTorch stand-ins for the two CUDA extensions that the AdaPoinTr code imports.

AdaPoinTr imports `pointnet2_ops.pointnet2_utils` (FPS + gather) and `chamfer` (the Chamfer-distance
extension behind extensions/chamfer_dist). If the official extensions are installed they are used
unchanged. Otherwise `install()` registers the modules below, which compute the same quantities in
PyTorch: FPS with the kernel's semantics (asap/fps.py), gather, and the nearest-neighbour squared
distances and indices with the analytic gradient of the original chamfer extension. They are slower and,
for Chamfer, need more memory (chunked), but make inference work without compiling CUDA code.
"""
import importlib
import sys
import types

import torch

from asap.fps import _fps_torch


def _gather_operation(features, idx):
    """features (B, C, N), idx (B, n) -> (B, C, n)."""
    return torch.gather(features, 2, idx.long()[:, None, :].expand(-1, features.shape[1], -1))


def _nn(a, b, chunk=1024):
    """For each point of a (B, N, 3): squared distance and index of its nearest point in b (B, M, 3).
    Distances are evaluated directly as sum((a - b)^2), as in the CUDA extension (the matrix-product form
    of cdist rounds near-coincident pairs to exactly 0, whose sqrt has an infinite gradient)."""
    d, i = [], []
    a32, b32 = a.float(), b.float()
    for s in range(0, a.shape[1], chunk):
        dd = torch.cdist(a32[:, s:s + chunk], b32, compute_mode="donot_use_mm_for_euclid_dist")
        j = dd.argmin(-1)
        nb = torch.gather(b32, 1, j[..., None].expand(-1, -1, 3))
        d.append(((a32[:, s:s + chunk] - nb) ** 2).sum(-1))
        i.append(j)
    return torch.cat(d, 1), torch.cat(i, 1).int()


def _chamfer_forward(xyz1, xyz2):
    dist1, idx1 = _nn(xyz1, xyz2)
    dist2, idx2 = _nn(xyz2, xyz1)
    return dist1, dist2, idx1, idx2


def _chamfer_backward(xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2):
    g1 = torch.zeros_like(xyz1)
    g2 = torch.zeros_like(xyz2)
    i1, i2 = idx1.long(), idx2.long()
    d1 = xyz1 - torch.gather(xyz2, 1, i1[..., None].expand(-1, -1, 3))
    t1 = 2 * grad_dist1[..., None] * d1
    g1 += t1
    g2.scatter_add_(1, i1[..., None].expand(-1, -1, 3), -t1)
    d2 = xyz2 - torch.gather(xyz1, 1, i2[..., None].expand(-1, -1, 3))
    t2 = 2 * grad_dist2[..., None] * d2
    g2 += t2
    g1.scatter_add_(1, i2[..., None].expand(-1, -1, 3), -t2)
    return g1, g2


def install(verbose=True):
    """Register the fallbacks for the extensions that are not importable; returns {name: 'cuda'|'torch'}."""
    used = {}
    try:
        importlib.import_module("pointnet2_ops.pointnet2_utils")
        used["pointnet2_ops"] = "cuda"
    except ImportError:
        pkg = types.ModuleType("pointnet2_ops")
        mod = types.ModuleType("pointnet2_ops.pointnet2_utils")
        mod.furthest_point_sample = lambda xyz, n: _fps_torch(xyz, n)
        mod.gather_operation = _gather_operation
        mod.ASAP_FALLBACK = True
        pkg.pointnet2_utils = mod
        sys.modules["pointnet2_ops"] = pkg
        sys.modules["pointnet2_ops.pointnet2_utils"] = mod
        used["pointnet2_ops"] = "torch"
    try:
        importlib.import_module("chamfer")
        used["chamfer"] = "cuda"
    except ImportError:
        mod = types.ModuleType("chamfer")
        mod.forward = _chamfer_forward
        mod.backward = _chamfer_backward
        sys.modules["chamfer"] = mod
        used["chamfer"] = "torch"
    if verbose and "torch" in used.values():
        print(f"[asap] CUDA extensions not found, using PyTorch fallbacks: {used}", flush=True)
    return used
