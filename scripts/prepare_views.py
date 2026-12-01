"""Data preparation: FPS targets, benchmark views and training / validation views (Supp. A.3, B.2).

    python scripts/prepare_views.py fps        --shapenet <ShapeNet> [--splits test,val]
        pointcloud_4096.npz (4,096-point FPS of pointcloud.npz, start index 0) next to each object; the
        evaluation target T and the complete input of the complete-input benchmarks.
    python scripts/prepare_views.py benchmark  --shapenet <ShapeNet> --out <views> --split test --objects 1000 [--heldout]
        <views>/{hpr,hpr_occ}/<cat>/<id>.npz: one seeded regular-camera HPR view per object (points, normals,
        camera, n_visible); hpr_occ adds 1-2 spherical occluders. --heldout: the held-out subset (disjoint
        from the 1,000 development-test objects). --split val --objects 512: the validation views.
    python scripts/prepare_views.py train      --shapenet <ShapeNet> --out <train views> [--tabletop] [--procs 8]
        <train views>/train_view{0,1}/<cat>/<id>.npz (or train_tt{0,1} with --tabletop): two seeded views of
        every training object (points float16, camera).
    python scripts/prepare_views.py val_tt     --shapenet <ShapeNet> --val-views <val views>/hpr --out <val views>/hpr_tt
        one seeded tabletop view of every validation object (completer selection).
    python scripts/prepare_views.py yaw        --shapenet <ShapeNet> --out <views> [--keys <object list>]
        <views>/swing_yaw/<cat>/<id>.npz: the hpr view of the benchmark command and its camera rotated about
        the gravity axis (+y) by a seeded yaw psi ~ U[0, 2 pi) (random-yaw benchmark, Sec. 4.4); gt_rot
        rotates the target in evaluate.py. Default object list: configs/splits/heldout_1000.txt.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import asap  # noqa: E402,F401
from asap.data import check_dir, data_cfg, fixed_subset, heldout_subset, object_keys  # noqa: E402
from asap.views import make_partial, seed_for  # noqa: E402


def cmd_fps(a):
    """Batched GPU FPS with start index 0 (64 objects at a time, grouped by point count)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    todo = []
    for c in sorted(os.listdir(a.shapenet)):
        for s in a.splits.split(","):
            lst = os.path.join(a.shapenet, c, f"{s}.lst")
            if os.path.exists(lst):
                todo += [os.path.join(a.shapenet, c, m.strip()) for m in open(lst) if m.strip()]
    todo = [m for m in todo if not os.path.exists(os.path.join(m, "pointcloud_4096.npz"))]
    print(f"[fps] {len(todo)} objects", flush=True)
    for s in range(0, len(todo), 64):
        groups = {}
        for m in todo[s:s + 64]:
            pc = np.load(os.path.join(m, "pointcloud.npz"))
            groups.setdefault(pc["points"].shape[0], []).append((m, pc))
        for items in groups.values():
            pts = torch.from_numpy(np.stack([pc["points"].astype(np.float32) for _, pc in items])).to(dev)
            B, N, _ = pts.shape
            idx = torch.zeros(B, 4096, dtype=torch.long, device=dev)
            dist = torch.full((B, N), float("inf"), device=dev)
            cur = torch.zeros(B, dtype=torch.long, device=dev)
            ar = torch.arange(B, device=dev)
            with torch.no_grad():
                for i in range(4096):
                    idx[:, i] = cur
                    dist = torch.minimum(dist, ((pts - pts[ar, cur].unsqueeze(1)) ** 2).sum(-1))
                    cur = dist.argmax(dim=1)
            for (m, pc), si in zip(items, idx.cpu().numpy()):
                np.savez(os.path.join(m, "pointcloud_4096.npz"), points=pc["points"][si], normals=pc["normals"][si])
        print(f"[fps] {min(s + 64, len(todo))}/{len(todo)}", flush=True)


def cmd_benchmark(a):
    from superflex.data.dataloader import ShapeNet
    ds = ShapeNet(split=a.split, cfg=data_cfg(a.shapenet, use_fps=True))
    sub = (heldout_subset if a.heldout else fixed_subset)(ds, a.objects)
    indices = sub.indices if hasattr(sub, "indices") else range(len(ds))
    for variant in a.variants.split(","):
        for i in indices:
            m = ds.models[i]
            out = os.path.join(a.out, variant, m["category"], f"{m['model_id']}.npz")
            if os.path.exists(out):
                continue
            pc = np.load(os.path.join(a.shapenet, m["category"], m["model_id"], "pointcloud.npz"))
            p, n, cam, nvis = make_partial(pc["points"].astype(np.float32), pc["normals"].astype(np.float32),
                                           f"{m['category']}/{m['model_id']}", variant)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez(out, points=p, normals=n, camera=cam, n_visible=nvis)
        print(f"[benchmark] {variant}: {len(indices)} objects -> {a.out}/{variant}", flush=True)


def _train_view(job):
    root, out_root, key, view, tabletop = job
    out = os.path.join(out_root, view, key + ".npz")
    if os.path.exists(out):
        return None
    pc = np.load(os.path.join(root, key, "pointcloud.npz"))
    p, _, cam, nvis = make_partial(pc["points"].astype(np.float32), pc["normals"].astype(np.float32), key, "hpr",
                                   salt=view, tabletop=tabletop)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out + ".tmp.npz", points=p.astype(np.float16), camera=cam, n_visible=nvis)
    os.replace(out + ".tmp.npz", out)
    return nvis


def cmd_train(a):
    keys = object_keys(a.shapenet, "train")
    views = [f"train_tt{v}" if a.tabletop else f"train_view{v}" for v in range(a.n_views)]
    jobs = [(a.shapenet, a.out, k, v, a.tabletop) for v in views for k in keys]
    t0 = time.time()
    with Pool(a.procs) as pool:
        for j, _ in enumerate(pool.imap_unordered(_train_view, jobs, chunksize=16)):
            if j % 2000 == 1999:
                print(f"[train] {j + 1}/{len(jobs)} {(j + 1) / (time.time() - t0):.1f} views/s", flush=True)
    print(f"[train] {len(jobs)} views -> {a.out}", flush=True)


def cmd_val_tt(a):
    check_dir(a.val_views, "validation views")
    keys = sorted(f"{c}/{f[:-4]}" for c in os.listdir(a.val_views) for f in os.listdir(os.path.join(a.val_views, c))
                  if f.endswith(".npz"))
    for k in keys:
        out = os.path.join(a.out, k + ".npz")
        if os.path.exists(out):
            continue
        pc = np.load(os.path.join(a.shapenet, k, "pointcloud.npz"))
        p, n, cam, nvis = make_partial(pc["points"].astype(np.float32), pc["normals"].astype(np.float32), k, "hpr",
                                       salt="val_tt", tabletop=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, points=p, normals=n, camera=cam, n_visible=nvis)
    print(f"[val_tt] {len(keys)} objects -> {a.out}", flush=True)


def cmd_yaw(a):
    check_dir(os.path.join(a.out, "hpr"), "hpr views (run the benchmark command first)")
    keys = open(a.keys).read().split()
    for k in keys:
        psi = np.random.default_rng(seed_for(k, "swing_yaw")).uniform(0, 2 * np.pi)
        c, s = np.cos(psi), np.sin(psi)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
        h = np.load(os.path.join(a.out, "hpr", k + ".npz"))
        out = os.path.join(a.out, "swing_yaw", k + ".npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, points=(h["points"] @ R.T).astype(np.float32), normals=(h["normals"] @ R.T).astype(np.float32),
                 camera=(h["camera"] @ R.T).astype(np.float32), n_visible=np.int64(h["n_visible"]),
                 gt_rot=R.astype(np.float32), psi=np.float32(psi))
    print(f"[yaw] {len(keys)} views -> {a.out}/swing_yaw", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fps", "benchmark", "train", "val_tt", "yaw"])
    ap.add_argument("--shapenet", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default="test,val", help="fps: splits")
    ap.add_argument("--split", default="test", help="benchmark: split")
    ap.add_argument("--objects", type=int, default=1000, help="benchmark: number of objects")
    ap.add_argument("--heldout", action="store_true", help="benchmark: held-out subset")
    ap.add_argument("--variants", default="hpr,hpr_occ", help="benchmark: view variants")
    ap.add_argument("--tabletop", action="store_true", help="train: tabletop cameras")
    ap.add_argument("--n-views", type=int, default=2, help="train: views per object")
    ap.add_argument("--procs", type=int, default=8, help="train: worker processes")
    ap.add_argument("--val-views", default=None, help="val_tt: the regular validation views (<cat>/<id>.npz)")
    ap.add_argument("--keys", default=os.path.join(asap.ROOT, "configs", "splits", "heldout_1000.txt"),
                    help="yaw: object list")
    a = ap.parse_args()
    check_dir(a.shapenet, "ShapeNet")
    if a.command != "fps" and not a.out:
        raise SystemExit("[prepare] --out is required")
    {"fps": cmd_fps, "benchmark": cmd_benchmark, "train": cmd_train, "val_tt": cmd_val_tt,
     "yaw": cmd_yaw}[a.command](a)


if __name__ == "__main__":
    main()
