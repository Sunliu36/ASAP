"""Train the completer (paper Sec. 3.2; Supp. A.1 "Completion" and A.3).

Two stages, each a config in configs/:
  completer_hpr.yaml          HPR adaptation: the released AdaPoinTr-PCN weights fine-tuned on regular-camera HPR
                              views of the ShapeNet training objects (25 epochs, occluder prob. 0.5, no other
                              augmentation); its completions of the training views train the decoder.
  completer_sensor_aug.yaml   sensor-augmented AdaPoinTr (the ASAP completer): the HPR-adapted checkpoint
                              fine-tuned for 15 epochs with tabletop views (prob. 0.5), occluders (0.5), edge
                              bleed / flying points (0.75), density reduction (1.0) and rotations; selection by
                              the mean validation CD-L1 over hpr, hpr_yaw, hpr_tt_yaw, hpr_tt_yaw_inj.
Every item: FPS to 2,048 points, completion frame of Eq. 1 (from the partial and its camera), target = 16,384
points of the complete surface in the same frame; loss = AdaPoinTr's reconstruction + denoising Chamfer-L1;
AdamW (wd 5e-4, none on biases / 1-d parameters), 200 warm-up steps, cosine decay to 1% of the learning rate,
gradient clipping at 10, batch norm momentum 0.01.

    python scripts/train_completer.py --config configs/completer_hpr.yaml --shapenet <ShapeNet> \
        --train-views <train views> --val-views <val views> --init <AdaPoinTr_PCN.pth> --out runs/completer_hpr
    python scripts/train_completer.py --config configs/completer_sensor_aug.yaml --shapenet <ShapeNet> \
        --train-views <train views> --val-views <val views> --val-tt-views <val tabletop views> \
        --init runs/completer_hpr/best.pt --out runs/completer_sensor_aug
Views come from scripts/prepare_views.py (train_views, train_views_tt, val_tt). The official chamfer and
pointnet2_ops CUDA extensions are used when installed (much faster); otherwise PyTorch fallbacks are used.
"""
import argparse
import json
import math
import os
import random
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import asap  # noqa: E402
from asap import augment  # noqa: E402
from asap.completer import N_IN, N_OUT, build_adapointr, load_adapointr_weights  # noqa: E402
from asap.data import N_GT, CompleterViews, check_dir, object_keys, worker_init  # noqa: E402
from asap.fps import fps  # noqa: E402
from asap.frames import completion_frame  # noqa: E402

BN_MOMENTUM = 0.01


def chamfer_l1(a, b):
    d = torch.cdist(a, b)
    return 0.5 * (d.min(2)[0].mean(1) + d.min(1)[0].mean(1))


def val_keys(view_root):
    """'<cat>/<id>' of the stored validation views (512 objects in the paper)."""
    return sorted(f"{c}/{f[:-4]}" for c in os.listdir(view_root) for f in os.listdir(os.path.join(view_root, c))
                  if f.endswith(".npz"))


def val_set(shapenet, val_views, val_tt_views, name, n=None):
    """Validation condition '<hpr|hpr_tt>[_yaw][_inj]': stored views, seeded yaw / injection per object."""
    root = val_tt_views if name.startswith("hpr_tt") else val_views
    check_dir(root, f"validation views for {name}")
    keys = val_keys(val_views)[:n] if n else val_keys(val_views)
    rng = np.random.default_rng(0)
    parts, gts, cams = [], [], []
    for k in keys:
        g = np.load(os.path.join(shapenet, k, "pointcloud.npz"))["points"]
        y_support = float(g[:, 1].min())
        g = g[rng.choice(len(g), N_GT, replace=False)].astype(np.float64)
        d = np.load(os.path.join(root, k + ".npz"))
        p, c = d["points"].astype(np.float64), d["camera"].astype(np.float64)
        if "_inj" in name:
            p = augment.inject_edges(p, c, y_support, np.random.default_rng(zlib.crc32(f"{k}:val_inj".encode())))
        if "_yaw" in name:
            R = augment.random_rotation(np.random.default_rng(zlib.crc32(f"{k}:val_yaw".encode())), always=True)
            p, g, c = p @ R.T, g @ R.T, R @ c
        parts.append(torch.from_numpy(np.asarray(p, np.float32)))
        gts.append(torch.from_numpy(np.asarray(g, np.float32)))
        cams.append(torch.from_numpy(np.asarray(c, np.float32)))
    return torch.stack(parts), torch.stack(gts), torch.stack(cams)


@torch.no_grad()
def validate(model, parts, gts, cams, batch):
    model.eval()
    cd = []
    for b in range(0, len(parts), batch):
        x = fps(parts[b:b + batch].cuda(), N_IN)
        t, s = completion_frame(x, cams[b:b + batch].cuda())
        y = fps(model(((x - t) / s).contiguous())[-1] * s + t, N_OUT)
        cd += [chamfer_l1(y[i:i + 1], gts[b + i:b + i + 1].cuda()).cpu() for i in range(len(y))]
    model.train()
    return torch.cat(cd).numpy()


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim == 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": no_decay, "weight_decay": 0.0}, {"params": decay, "weight_decay": weight_decay}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(asap.ROOT, "configs", "completer_sensor_aug.yaml"))
    ap.add_argument("--shapenet", required=True, help="ShapeNet root (ONet preprocessing)")
    ap.add_argument("--train-views", required=True, help="root with train_view{0,1}[, train_tt{0,1}]/<cat>/<id>.npz")
    ap.add_argument("--val-views", required=True, help="validation views (<cat>/<id>.npz, regular cameras)")
    ap.add_argument("--val-tt-views", default=None, help="validation views from tabletop cameras (val_tt)")
    ap.add_argument("--init", required=True, help="initial weights (official AdaPoinTr PCN release or a best.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=None, help="smoke tests: first n training objects")
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke tests: stop after this many steps")
    a = ap.parse_args()
    c = OmegaConf.load(a.config).train
    check_dir(a.shapenet, "ShapeNet")
    check_dir(a.train_views, "training views")
    check_dir(a.val_views, "validation views")
    if not os.path.exists(a.init):
        raise SystemExit(f"[completer] initial weights not found at {a.init!r}")
    os.makedirs(a.out, exist_ok=True)
    random.seed(c.seed)
    np.random.seed(c.seed)
    model = load_adapointr_weights(build_adapointr(), a.init).cuda().train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.momentum = BN_MOMENTUM
    keys = object_keys(a.shapenet, "train")[:a.n_train] if a.n_train else object_keys(a.shapenet, "train")
    ds = CompleterViews(a.shapenet, a.train_views, keys, c.p_occluder, c.p_tt, c.p_inj, c.p_dens, bool(c.aug_rot))
    workers = c.workers if a.workers is None else a.workers
    loader = DataLoader(ds, batch_size=c.batch, shuffle=True, num_workers=workers, drop_last=True, pin_memory=True,
                        worker_init_fn=worker_init, persistent_workers=workers > 0)
    spe = len(loader)
    total = c.epochs * spe
    opt = torch.optim.AdamW(param_groups(model, c.weight_decay), lr=c.lr, weight_decay=c.weight_decay)
    lam = lambda t: min(1.0, (t + 1) / c.warmup) * (  # noqa: E731
        c.min_lr_frac + (1 - c.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    vnames, sel = list(c.val_sets), list(c.select)
    vsets = {v: val_set(a.shapenet, a.val_views, a.val_tt_views, v, a.n_val) for v in vnames}
    print(f"[completer] train objects={len(keys)} steps/epoch={spe} epochs={c.epochs} total={total} val={vnames}",
          flush=True)

    def run_val():
        r = {v: float(validate(model, *vsets[v], c.batch).mean()) for v in vnames}
        return r, float(np.mean([r[v] for v in sel]))

    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        st = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(st["base_model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, history = st["step"], st["history"]
        b = torch.load(os.path.join(a.out, "best.pt"), map_location="cpu", weights_only=True)
        best = {"cd": b["val_cd"], "epoch": b["epoch"]}
        print(f"[completer] resumed at step {step}", flush=True)
    else:
        vr, score = run_val()
        step, best, history = 0, {"cd": score, "epoch": 0}, [{"epoch": 0, "val_cd": score, "val": vr}]
        print(f"[val] epoch=0 chamfer-L1={score:.6f} " + " ".join(f"{v}={x:.6f}" for v, x in vr.items()), flush=True)
        torch.save({"base_model": model.state_dict(), "epoch": 0, "val_cd": score}, os.path.join(a.out, "best.pt"))
    torch.manual_seed(c.seed + step)
    it, t_log, run = iter(loader), time.time(), []
    stop = min(total, a.max_steps) if a.max_steps else total
    while step < stop:
        try:
            x, gt, cam = next(it)
        except StopIteration:
            it = iter(loader)
            x, gt, cam = next(it)
        x, gt, cam = x.cuda(non_blocking=True), gt.cuda(non_blocking=True), cam.cuda(non_blocking=True)
        with torch.no_grad():
            x = fps(x, N_IN)
            t, s = completion_frame(x, cam)                    # Eq. 1
            x, gt = ((x - t) / s).contiguous(), ((gt - t) / s).contiguous()
        l_dn, l_rec = model.get_loss(model(x), gt)
        loss = l_dn + l_rec
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)
        opt.step()
        sched.step()
        step += 1
        run.append((l_rec.item(), l_dn.item()))
        if step % c.log_every == 0 or step == stop:
            r = np.mean(run, 0)
            print(f"[train] step {step}/{total} recon={r[0]:.5f} denoise={r[1]:.5f} lr={sched.get_last_lr()[0]:.2e} "
                  f"{len(run) / (time.time() - t_log):.2f} it/s", flush=True)
            run, t_log = [], time.time()
        if step % spe == 0:
            ep = step // spe
            vr, score = run_val()
            history.append({"epoch": ep, "val_cd": score, "val": vr})
            if score < best["cd"]:
                best = {"cd": score, "epoch": ep}
                torch.save({"base_model": model.state_dict(), "epoch": ep, "val_cd": score},
                           os.path.join(a.out, "best.pt"))
            print(f"[val] epoch={ep} chamfer-L1={score:.6f} best={best['cd']:.6f}@{best['epoch']}", flush=True)
            torch.save({"base_model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "history": history}, last)
    json.dump({"best": best, "history": history}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"[completer] done: best epoch {best['epoch']} val CD-L1 {best['cd']:.6f}", flush=True)


if __name__ == "__main__":
    main()
