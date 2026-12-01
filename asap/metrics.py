"""Evaluation metrics (paper Sec. 4.1; Supp. B.2).

IoU      hard-union occupancy (Eq. 4) at the stored occupancy queries vs. the labels.
Surface  marching cubes of the hard union on a 128^3 endpoint-inclusive grid over [-0.55, 0.55]^3,
         then SuperFlex's eval_mesh (CD-L1 = half sum of directional mean nearest-neighbour Euclidean
         distances; F-score at 0.01; normal consistency) against the complete target cloud T.
Hidden   reference points of T farther than 0.02 from the observation P are hidden; hidden recall is
         their fraction within 0.01 of a 20,000-point draw S of the predicted surface; hidden precision
         is the fraction of the points of S farther than 0.02 from P that lie within 0.01 of T. Hidden F
         is formed per object (0 when hidden recall is 0, else 2pr/(p+r) for finite p).
Free     fraction of 8 uniform samples per camera ray (u = 0.98 * U(0,1), seed 0) inside the union.
"""
import math

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

import asap  # noqa: F401
from superflex.utils.evaluation import eval_mesh
from asap.primitives import union_sdf

BOUND = 0.55
MC_RES = 128
HIDDEN_DIST = 0.02
F_TAU = 0.01
FREE_EXCLUDE = 0.02
EMPTY_METRICS = {"f-score": 0.0, "f-score-15": 0.0, "f-score-20": 0.0}


def grid(res=MC_RES, device="cuda"):
    lin = torch.linspace(-BOUND, BOUND, res, device=device)
    g = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1)
    return g.reshape(1, -1, 3)


def slice_out(out, b):
    return {k: (v[b:b + 1] if torch.is_tensor(v) else v) for k, v in out.items()}


@torch.no_grad()
def iou(out, points_iou, occupancies):
    """Per-object IoU of the hard union at the occupancy queries: (B,M,3), (B,M) -> (B,)."""
    inside = union_sdf(points_iou, out, chunk=32768) <= 0
    occ = occupancies.bool()
    return (inside & occ).sum(1).float() / (inside | occ).sum(1).clamp(min=1).float()


@torch.no_grad()
def union_mesh(out_b, res=MC_RES, g=None, chunk=131072):
    """Level-0 marching cubes of the hard union of one object (empty Trimesh if no zero level set)."""
    g = grid(res, out_b["scale"].device) if g is None else g
    sdf = union_sdf(g, out_b, chunk=chunk)[0].reshape(res, res, res).float().cpu().numpy()
    if not np.isfinite(sdf).any() or np.nanmin(sdf) > 0 or np.nanmax(sdf[np.isfinite(sdf)]) < 0:
        return trimesh.Trimesh()
    sdf = np.nan_to_num(sdf, nan=1.0, posinf=1.0, neginf=-1.0)
    spacing = 2 * BOUND / (res - 1)
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=(spacing,) * 3)
    return trimesh.Trimesh(verts - BOUND, faces, process=False)


def surface_metrics(mesh, target, normals):
    """SuperFlex eval_mesh (CD-L1/L2, F-scores, normal consistency); empty mesh -> F = 0, distances NaN."""
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return dict(EMPTY_METRICS)
    # eval_mesh also returns a mesh-based 'iou' placeholder (0 without query points); IoU is computed by iou().
    return {k: float(v) for k, v in eval_mesh(mesh, target, normals).items() if k != "iou"}


def completion_recall(mesh, target, observed, tau2=2 * F_TAU):
    """hidden/observed recall, hidden fraction, hidden precision (+ recall/precision at tau2)."""
    obs_tree = cKDTree(observed)
    hidden = obs_tree.query(target)[0] > HIDDEN_DIST
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return dict(hidden_recall=0.0, observed_recall=0.0, hidden_frac=float(hidden.mean()),
                    hidden_precision=float("nan"), hidden_recall_20=0.0, hidden_precision_20=float("nan"))
    surf = mesh.sample(20000)
    dt = cKDTree(surf).query(target)[0]
    d = dt <= F_TAU
    far = surf[obs_tree.query(surf)[0] > HIDDEN_DIST]
    dfar = cKDTree(target).query(far)[0] if len(far) else None
    nan = float("nan")
    return dict(
        hidden_recall=float(d[hidden].mean()) if hidden.any() else nan,
        observed_recall=float(d[~hidden].mean()) if (~hidden).any() else nan,
        hidden_frac=float(hidden.mean()),
        hidden_precision=float((dfar <= F_TAU).mean()) if len(far) else nan,
        hidden_recall_20=float((dt[hidden] <= tau2).mean()) if hidden.any() else nan,
        hidden_precision_20=float((dfar <= tau2).mean()) if len(far) else nan)


def hidden_f(recall, precision):
    """Per-object hidden F-score: 0 when recall is 0 (even if precision is undefined), else 2pr/(p+r)."""
    if recall == 0:
        return 0.0
    if math.isnan(recall) or math.isnan(precision) or recall + precision == 0:
        return float("nan")
    return 2 * precision * recall / (precision + recall)


@torch.no_grad()
def free_violation(out, observed, camera, n_per_ray=8, seed=0):
    """(B,M,3) observation, (B,3) camera -> (B,) fraction of ray samples inside the predicted union."""
    g = torch.Generator(device=observed.device).manual_seed(seed)
    B, M, _ = observed.shape
    u = (1 - FREE_EXCLUDE) * torch.rand(B, M, n_per_ray, 1, generator=g, device=observed.device)
    c = camera[:, None, None, :]
    x = (c + u * (observed[:, :, None, :] - c)).reshape(B, -1, 3)
    return (union_sdf(x, out, chunk=32768) < 0).float().mean(1)


def object_metrics(out_b, target, normals, observed=None, g=None):
    """All mesh-based metrics of one object (out_b: batch of 1, input frame)."""
    mesh = union_mesh(out_b, g=g)
    m = surface_metrics(mesh, target, normals)
    m["num_primitives"] = int((out_b["exist"] > 0.5).sum())
    m["empty_mesh"] = float(len(mesh.vertices) == 0 or len(mesh.faces) == 0)
    if observed is not None:
        m.update(completion_recall(mesh, target, observed))
        m["hidden_f"] = hidden_f(m["hidden_recall"], m["hidden_precision"])
    return m, mesh
