"""The two normalization frames of ASAP (paper Eq. 1 and Eq. 2; Supp. A.4, Eqs. S4-S7).

Completion frame (Eq. 1), computed from the observation only:
    b, l = bounding-box center and longest side of the 2,048-point FPS sample of P
    t_C = b + 0.025 * l * (b - c) / ||b - c||,   s_C = 1.4 * l,   P_C = (P - t_C) / s_C
Decoder frame (Eq. 2), computed from the completion Y:
    t_D = mean(Y),   s_D = max(2 * max_{y,j} |y_j - t_D,j|, 1e-4),   Y_D = (Y - t_D) / s_D
"""
import torch

COMPLETION_OFFSET = 0.025  # beta in Eq. 1
COMPLETION_SCALE = 1.4     # alpha in Eq. 1
DECODER_SCALE_FLOOR = 1e-4  # floor of s_D in Eq. 2


def completion_frame(points, camera, beta=COMPLETION_OFFSET, alpha=COMPLETION_SCALE):
    """Eq. 1. points (B, N, 3) (the 2,048-point FPS sample), camera (B, 3) -> t_C (B, 1, 3), s_C (B, 1, 1)."""
    lo, hi = points.amin(1, keepdim=True), points.amax(1, keepdim=True)
    b = (lo + hi) / 2
    ell = (hi - lo).amax(-1, keepdim=True).clamp(min=1e-6)
    v = b - camera[:, None, :].to(points)
    t = b + beta * ell * v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return t, alpha * ell


def decoder_frame(points):
    """Eq. 2. points (B, N, 3) -> normalized points, t_D (B, 3), s_D (B,)."""
    t = points.mean(dim=1)
    c = points - t[:, None]
    s = (2 * c.abs().amax(dim=(1, 2))).clamp(min=DECODER_SCALE_FLOOR)
    return c / s[:, None, None], t, s


def to_frame(x, t, s):
    """Map points (B, M, 3) or a camera (B, 3) into the frame (x - t) / s."""
    if x.dim() == 2:
        return (x - t) / s[:, None]
    return (x - t[:, None]) / s[:, None, None]


def denormalize(out, translation, scale):
    """Supp. A.4 (Eq. S7): primitives from the decoder frame back to the input frame.
    Half-axes and translations scale with s_D, bend curvatures with 1/s_D; rotations, exponents,
    taper values and bend angles are unchanged."""
    s = scale.view(-1, 1, 1).to(out["scale"].dtype)
    o = dict(out)
    o["scale"] = out["scale"] * s
    o["trans"] = out["trans"] * s + translation.view(-1, 1, 3).to(out["trans"].dtype)
    if "bending_k" in out:
        o["bending_k"] = out["bending_k"] / s
    return o


def normalize(out, translation, scale):
    """Inverse of denormalize."""
    s = scale.view(-1, 1, 1).to(out["scale"].dtype)
    o = dict(out)
    o["scale"] = out["scale"] / s
    o["trans"] = (out["trans"] - translation.view(-1, 1, 3).to(out["trans"].dtype)) / s
    if "bending_k" in out:
        o["bending_k"] = out["bending_k"] * s
    return o
