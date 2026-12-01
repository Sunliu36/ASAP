"""Export of predicted primitives (JSON parameters) and of the union surface (mesh)."""
import json

import numpy as np
import torch

PARAM_KEYS = (("half_axes", "scale"), ("exponents", "shape"), ("rotation", "rotate"), ("translation", "trans"),
              ("taper", "tapering"), ("bend_curvature", "bending_k"), ("bend_angle", "bending_a"))


def primitives_to_list(out_b, exist_thresh=0.5):
    """Active primitives of one object (batch of 1) as a list of dicts (input frame).
    Field convention (SuperFlex DSQ): local coordinate R^T (x - t); half_axes are half extents;
    exponents (eps1, eps2); taper (k_x, k_y); bend curvature / angle per axis (z, x, y)."""
    prims = []
    exist = out_b["exist"][0, :, 0]
    for i in torch.nonzero(exist > exist_thresh).flatten().tolist():
        p = {"slot": i, "existence": float(exist[i])}
        for name, key in PARAM_KEYS:
            if key in out_b and out_b[key] is not None:
                p[name] = np.asarray(out_b[key][0, i].detach().cpu(), dtype=float).round(6).tolist()
        prims.append(p)
    return prims


def save_json(path, out_b, **meta):
    with open(path, "w") as f:
        json.dump({**meta, "primitives": primitives_to_list(out_b)}, f, indent=1)


def save_mesh(path, mesh):
    """Union surface (marching cubes, Eq. 4) as .ply or .obj; empty predictions write nothing."""
    if len(mesh.vertices) and len(mesh.faces):
        mesh.export(path)
        return True
    return False
