"""DSQ primitive field and unions (paper Eq. 3, Eq. 4 and Eq. 7; Supp. A.6, A.8).

Each slot i predicts theta_i = (a_i, eps_i, R_i, t_i, tau_i, kappa_i, alpha_i) (Eq. 3): half-axes
out['scale'] (B,N,3), exponents out['shape'] (B,N,2), rotation out['rotate'] (B,N,3,3), translation
out['trans'] (B,N,3), taper out['tapering'] (B,N,2), bend curvature out['bending_k'] (B,N,3) and bend
angle out['bending_a'] (B,N,3), plus existence out['exist'] (B,N,1). The approximate signed distance
d_i(x) is SuperFlex's DSQ field (third_party/superflex, superflex.loss.utils.sdf_batch), evaluated at the
local coordinate R_i^T (x - t_i).
"""
import torch
from torch.utils.checkpoint import checkpoint

import asap  # noqa: F401  (puts third_party/superflex on sys.path)
from superflex.loss.utils import sdf_batch as dsq_sdf_batch

EXIST_THRESHOLD = 0.5
OTR_SHARPNESS = 200.0   # k of the LogSumExp union, Eq. 7
OTR_INACTIVE = 10.0     # distance substituted for inactive slots, Eq. 7


def _dsq_chunk(points, scale, shape, rotate, trans, tapering, bending_k, bending_a, use_floor):
    out = {"scale": scale, "shape": shape, "rotate": rotate, "trans": trans}
    if tapering is not None:
        out.update(tapering=tapering, bending_k=bending_k, bending_a=bending_a)
    return dsq_sdf_batch(points, out, use_floor=use_floor)


def primitive_sdf(points, out, use_floor=False, chunk=8192):
    """d_i(x) of every primitive at every point: points (B,M,3) -> (B,N,M). Chunked over points and
    gradient-checkpointed under autograd (identical values and gradients, less memory)."""
    keys = ("scale", "shape", "rotate", "trans")
    ext = ("tapering", "bending_k", "bending_a")
    args = [out[k] for k in keys] + [out.get(k) for k in ext]
    grad = torch.is_grad_enabled()
    parts = []
    for i in range(0, points.shape[1], chunk):
        p = points[:, i:i + chunk]
        if grad:
            parts.append(checkpoint(_dsq_chunk, p, *args, use_floor, use_reentrant=False))
        else:
            parts.append(_dsq_chunk(p, *args, use_floor))
    return torch.cat(parts, dim=2)


def union_sdf(points, out, exist_thresh=EXIST_THRESHOLD, chunk=None):
    """Eq. 4: hard union d_Theta(x) = min over slots with e_i > 0.5 (inactive -> +inf). (B,M,3) -> (B,M)."""
    if chunk is None:
        sdf = primitive_sdf(points, out)
    else:
        sdf = torch.cat([primitive_sdf(points[:, i:i + chunk], out) for i in range(0, points.shape[1], chunk)], 2)
    mask = (out["exist"] > exist_thresh).expand_as(sdf)
    sdf = torch.where(mask, sdf, torch.full_like(sdf, float("inf")))
    return sdf.min(dim=1).values


def occupancy(points, out, chunk=32768):
    """Eq. 4: o_Theta(x) = 1[d_Theta(x) <= 0]."""
    return union_sdf(points, out, chunk=chunk) <= 0


def soft_union(sdf, active, k=OTR_SHARPNESS, inactive=OTR_INACTIVE):
    """Eq. 7: -(1/k) log sum_i exp(-k dbar_i), dbar_i = d_i for active slots and 10 otherwise.
    sdf (B,N,M), active (B,N,M) bool -> (B,M)."""
    sdf = torch.where(active, sdf, torch.full_like(sdf, inactive))
    return -torch.logsumexp(-k * sdf, dim=1) / k
