"""Build the interactive-demo examples of the ASAP project page from GraspNet-1Billion RealSense frames.

For every object of each chosen frame: the same single-view preprocessing as the paper's real-sensor
benchmark (exp/prep_realsensor.py, 'plane' variant: eroded mask, back-projection, statistical outlier removal,
RANSAC support plane without a camera prior as for GraspNet there -> y-up gravity frame), normalized by the bounding box of the observed points, then
ASAP feed-forward and ASAP + OTR with the released code. The browser demo repeats the same preprocessing in
JavaScript for custom RGB-D input.

usage: make_examples.py <ASAP repo> <completer.pt> <GraspNet root> <out dir> [--device cuda]
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import scipy.io as sio
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

EXAMPLES = [  # (scene, annotation id, default object label, title)
    (150, 0, None, "Household items"),
    (168, 64, None, "Bowl and ice tray"),
    (170, 0, None, "Bowl and machine parts"),
    (130, 0, None, "Drill and bottles"),
]
N_OUT, MIN_PX, ERODE = 4096, 300, 1


def backproject(depth, K, sel):
    v, u = np.nonzero(sel)
    z = depth[v, u]
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)


def sor(P, k=16, std_ratio=2.0):
    d = cKDTree(P).query(P, k + 1)[0][:, 1:].mean(1)
    return d <= d.mean() + std_ratio * d.std()


def fit_plane(depth, K, mask, obj_pts, rng, iters=500, thr=0.01, max_tilt=None):
    """RANSAC support plane (copied from exp/prep_realsensor.py; GraspNet frames use max_tilt=None there)."""
    sel = (depth > 0) & ~ndimage.binary_dilation(mask, iterations=10)
    sel[1::2] = False
    sel[:, 1::2] = False
    P = backproject(depth, K, sel)
    cos_tilt = np.cos(np.radians(max_tilt)) if max_tilt is not None else -2.0
    best, bc, any_best, any_bc = None, -1, None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if n @ (-a) < 0:
            n = -n
        cnt = int((np.abs((P - a) @ n) < thr).sum())
        if cnt > any_bc:
            any_bc, any_best = cnt, (n, a)
        if -n[1] < cos_tilt or np.median((obj_pts - a) @ n) < -thr:
            continue
        if cnt > bc:
            bc, best = cnt, (n, a)
    if best is None:
        best, bc = any_best, any_bc
    n, a = best
    Q = P[np.abs((P - a) @ n) < thr]
    n = np.linalg.svd(Q - Q.mean(0), full_matrices=False)[2][2]
    if n @ (-Q.mean(0)) < 0:
        n = -n
    return n, bc / len(P)


def gravity_frame(up, centroid):
    y = up / np.linalg.norm(up)
    h = -centroid - (-centroid @ y) * y
    if np.linalg.norm(h) < 0.02 * np.linalg.norm(centroid):
        e = np.array([0.0, -1.0, 0.0])
        h = e - (e @ y) * y
    z = h / np.linalg.norm(h)
    return np.stack([np.cross(y, z), y, z])


def preprocess(depth, K, mask, seed):
    rng = np.random.default_rng(seed)
    m = ndimage.binary_erosion(mask, iterations=ERODE) & (depth > 0)
    P = backproject(depth, K, m)
    if len(P) < MIN_PX:
        return None
    P = P[sor(P)]
    if len(P) < MIN_PX:
        return None
    n_plane, inl = fit_plane(depth, K, mask, P, rng)
    G = gravity_frame(n_plane, P.mean(0))
    Pg = P @ G.T
    lo, hi = Pg.min(0), Pg.max(0)
    ctr, scale = (lo + hi) / 2, float((hi - lo).max())
    Pn = (Pg - ctr) / scale
    cam = -ctr / scale
    idx = rng.choice(len(Pn), N_OUT, replace=len(Pn) < N_OUT)
    return dict(points=Pn[idx].astype(np.float32), camera=cam.astype(np.float32), G=G, ctr=ctr, scale=scale,
                n_visible=int(len(P)), plane_inlier=float(inl))


def rnd(a, d=4):
    return np.round(np.asarray(a, dtype=np.float64), d).ravel().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("completer")
    ap.add_argument("graspnet")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    os.environ.setdefault("ASAP_PVCNN_BACKEND", "torch")
    import torch
    from omegaconf import OmegaConf
    from asap.completer import build_completer, complete
    from asap.model import build_decoder
    from asap.pipeline import decode
    from asap.export import primitives_to_list

    torch.manual_seed(0)
    dec = build_decoder(os.path.join(a.repo, "checkpoints", "asap_decoder.pt"), device=a.device)
    com = build_completer(a.completer, device=a.device)
    otr_cfg = dict(OmegaConf.to_container(OmegaConf.load(os.path.join(a.repo, "configs", "otr.yaml"))))
    os.makedirs(a.out, exist_ok=True)
    index = []
    test_dump = None
    for (scene, ann, default, title) in EXAMPLES:
        src = os.path.join(a.graspnet, f"scene_{scene:04d}", "realsense")
        name = f"gn_s{scene:04d}_{ann:04d}"
        od = os.path.join(a.out, name)
        os.makedirs(od, exist_ok=True)
        meta = sio.loadmat(os.path.join(src, "meta", f"{ann:04d}.mat"))
        K = np.asarray(meta["intrinsic_matrix"], np.float64)
        factor = float(np.asarray(meta["factor_depth"]).ravel()[0])
        depth_raw = np.array(Image.open(os.path.join(src, "depth", f"{ann:04d}.png")))
        depth = depth_raw.astype(np.float64) / factor
        label = np.array(Image.open(os.path.join(src, "label", f"{ann:04d}.png")))
        Image.open(os.path.join(src, "rgb", f"{ann:04d}.png")).convert("RGB").save(
            os.path.join(od, "rgb.jpg"), quality=88)
        Image.open(os.path.join(src, "rgb", f"{ann:04d}.png")).convert("RGB").resize((320, 180)).save(
            os.path.join(od, "thumb.jpg"), quality=85)
        shutil.copyfile(os.path.join(src, "depth", f"{ann:04d}.png"), os.path.join(od, "depth.png"))
        shutil.copyfile(os.path.join(src, "label", f"{ann:04d}.png"), os.path.join(od, "label.png"))
        objects = {}
        for oid in [int(v) for v in np.unique(label) if v != 0]:
            mask = label == oid
            inp = preprocess(depth, K, mask, seed=scene * 1000 + oid)
            if inp is None:
                continue
            P = torch.from_numpy(inp["points"])[None].to(a.device)
            c = torch.from_numpy(inp["camera"])[None].to(a.device)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.time()
            Y = complete(com, P, c)
            ff = decode(dec, Y, c, P, None)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
            t_ff = time.time() - t0
            otr = decode(dec, Y, c, P, otr_cfg)
            ys, xs = np.nonzero(mask)
            objects[str(oid)] = dict(
                n_visible=inp["n_visible"], plane_inlier=round(inp["plane_inlier"], 3),
                bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], area=int(mask.sum()),
                camera=rnd(inp["camera"]), G=rnd(inp["G"], 6), obs=rnd(inp["points"][:2048]), completion=rnd(Y[0].cpu().numpy()),
                ff=primitives_to_list(ff), otr=primitives_to_list(otr), t_ff_ms=round(1000 * t_ff, 1))
            print(f"{name} obj {oid:3d}: visible {inp['n_visible']:6d}  #prims ff {len(objects[str(oid)]['ff'])} "
                  f"otr {len(objects[str(oid)]['otr'])}  ff {1000 * t_ff:.0f} ms", flush=True)
            if test_dump is None:
                test_dump = dict(example=name, object=oid, points=rnd(inp["points"], 6), camera=rnd(inp["camera"], 6),
                                 completion=rnd(Y[0].cpu().numpy(), 6), ff=primitives_to_list(ff))
        dflt = default if default is not None else max(objects, key=lambda k: objects[k]["area"])
        with open(os.path.join(od, "results.json"), "w") as f:
            json.dump(dict(objects=objects), f, separators=(",", ":"))
        index.append(dict(id=name, title=title, scene=scene, ann=ann, camera="RealSense D435",
                          K=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], depth_scale=1.0 / factor,
                          width=int(depth_raw.shape[1]), height=int(depth_raw.shape[0]),
                          default_object=int(dflt), objects=sorted(int(k) for k in objects)))
    with open(os.path.join(a.out, "examples.json"), "w") as f:
        json.dump(index, f, indent=1)
    with open(os.path.join(a.out, "..", "test_reference.json"), "w") as f:
        json.dump(test_dump, f)
    print("done", [e["id"] for e in index])


if __name__ == "__main__":
    main()
