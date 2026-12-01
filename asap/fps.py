"""Farthest point sampling (FPS) with the semantics of the pointnet2_ops CUDA kernel.

The kernel used by AdaPoinTr and by our pipeline (Pointnet2_PyTorch, pointnet2_ops.furthest_point_sample)
always starts at index 0, keeps for every point its squared distance to the selected set, and picks the
argmax at each step. Points whose squared norm is <= 1e-3 are never selected (the kernel skips them).
This pure-PyTorch version reproduces that behaviour; when the CUDA extension is installed it is used instead.
"""
import math

import torch


def _n_threads(n, total=512):
    """Block size the extension launches for n points (cuda_utils.h opt_n_threads)."""
    return max(min(1 << int(math.log(n) / math.log(2.0)), total), 1)


def _tie_keys(N, device):
    """Order in which the kernel resolves exact ties: point k is scanned by thread t = k mod T in round
    r = k div T; a thread keeps its first strict maximum, and the block reduction (t vs. t + s for
    s = T/2, ..., 1, lower thread kept on ties) returns, among the threads holding the maximum, the one with
    the smallest bit-reversed index. Smaller key = preferred."""
    T = _n_threads(N)
    bits = int(math.log2(T))
    t = torch.arange(T)
    rev = torch.zeros_like(t)
    for b in range(bits):
        rev |= ((t >> b) & 1) << (bits - 1 - b)
    k = torch.arange(N)
    R = -(-N // T)
    return (rev[k % T] * R + k // T).to(device)


def _sqnorm(x, y, z, fma=True):
    """x*x + y*y + z*z in float32. fma=True rounds like the compiled kernel, fma(z, z, fma(x, x, y*y))
    (verified index-for-index against the extension, including inputs with many exact ties)."""
    if not fma:
        return x * x + y * y + z * z
    t = (x.double() * x.double() + (y * y).double()).float()
    return (z.double() * z.double() + t.double()).float()


def _fps_torch(xyz, n, fma=True):
    """xyz (B, N, 3) float -> (B, n) int32 indices, emulating the CUDA kernel (including its tie-breaking,
    which matters for symmetric shapes, and its skipping of points with squared norm <= 1e-3). With
    fma=True the squared distance is rounded like the kernel's fused multiply-adds."""
    B, N, _ = xyz.shape
    xyz = xyz.float().contiguous()
    dev = xyz.device
    key = _tie_keys(N, dev)[None].expand(B, -1)
    big = torch.full_like(key, N * 1024)
    idx = torch.zeros(B, n, dtype=torch.long, device=dev)
    dist = torch.full((B, N), 1e10, device=dev)
    mag = _sqnorm(xyz[..., 0], xyz[..., 1], xyz[..., 2], fma)
    valid = mag > 1e-3
    ar = torch.arange(B, device=dev)
    last = torch.zeros(B, dtype=torch.long, device=dev)
    for i in range(1, n):
        diff = xyz - xyz[ar, last][:, None]
        d = _sqnorm(diff[..., 0], diff[..., 1], diff[..., 2], fma)
        dist = torch.where(valid, torch.minimum(dist, d), dist)
        cand = torch.where(valid, dist, torch.full_like(dist, -1.0))
        tied = cand == cand.max(1, keepdim=True).values
        last = torch.where(tied, key, big).argmin(1)
        idx[:, i] = last
    return idx.int()


def furthest_point_sample(xyz, n):
    """(B, N, 3) -> (B, n) int32 indices; the CUDA kernel if available, else the PyTorch version."""
    try:
        from pointnet2_ops import pointnet2_utils as pu
        if getattr(pu, "ASAP_FALLBACK", False):
            raise ImportError
        return pu.furthest_point_sample(xyz.contiguous(), n)
    except ImportError:
        return _fps_torch(xyz, n)


def gather_points(xyz, idx):
    """(B, N, 3), (B, n) -> (B, n, 3)."""
    return torch.gather(xyz, 1, idx.long()[..., None].expand(-1, -1, xyz.shape[-1]))


def fps(xyz, n):
    """(B, N, 3) -> (B, n, 3) farthest point sample."""
    return gather_points(xyz, furthest_point_sample(xyz, n))
