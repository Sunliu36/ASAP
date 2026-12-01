"""Train the ASAP decoder (paper Sec. 3.4; Supp. A.1 "Decoder initialization", A.7).

Two stages, each a config in configs/:
  init  (decoder_init.yaml)  continue the released SuperFlex DSQ checkpoint on complete ShapeNet inputs
                             (20 epochs, lr 3e-4, 32,768 occupancy queries, no input normalization).
                             Selection: best complete-input validation IoU among the trained checkpoints.
  asap  (decoder_train.yaml) completion-aware training from the init checkpoint: 12,000 steps, batch 32,
                             lr 1e-4 (Adam + OneCycleLR), clip 10, 16,384 queries; input = a cached completion
                             of one of two HPR training views with prob. 0.8 or the complete surface with
                             prob. 0.2, mapped to the decoder frame (Eq. 2) together with the observation,
                             the complete surface and the occupancy queries; loss Eq. 6. Selection: best
                             validation IoU on 512 validation objects (cached completions of their views).

    python scripts/train_decoder.py --stage init --shapenet <ShapeNet> --init <released SuperFlex ckpt.pt> --out runs/init
    python scripts/train_decoder.py --stage asap --shapenet <ShapeNet> --init runs/init/best.pt \
        --train-completions <cached train completions> --val-views <val views> --val-completions <cached val completions> \
        --out runs/asap
Training completions come from the HPR-adapted completer (configs/completer_hpr.yaml) via
scripts/prepare_completions.py. Resumes from <out>/last.pt.
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import asap  # noqa: E402
from asap.data import check_dir, make_decoder_train_loader, make_loader, make_partial_loader  # noqa: E402
from asap.frames import decoder_frame  # noqa: E402
from asap.losses import DecoderLoss  # noqa: E402
from asap.model import ASAPDecoder, load_state  # noqa: E402
from asap.primitives import union_sdf  # noqa: E402


def nearest_index(x, y, chunk=8):
    """(B,M,3), (B,N,3) -> (B,M) index of each x point's nearest y point."""
    return torch.cat([torch.cdist(x[i:i + chunk], y[i:i + chunk]).argmin(-1) for i in range(0, len(x), chunk)])


@torch.no_grad()
def val_iou(model, loader, key, normalize):
    model.eval()
    ious = []
    for batch in loader:
        inp = batch[key].cuda().float()
        if normalize:
            inp_n, t, s = decoder_frame(inp)
            from asap.frames import denormalize
            out = denormalize(model(inp_n), t, s)
        else:
            out = model(inp)
        inside = union_sdf(batch["points_iou"].cuda().float(), out, chunk=32768) <= 0
        occ = batch["occupancies"].cuda().bool()
        ious.append(((inside & occ).sum(1).float() / (inside | occ).sum(1).clamp(min=1).float()).cpu())
    model.train()
    return float(torch.cat(ious).mean())


def save(model, path, **meta):
    torch.save({"model_state_dict": model.net.state_dict(), **meta}, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["init", "asap"], default="asap")
    ap.add_argument("--config", default=None, help="default: configs/decoder_<init|train>.yaml")
    ap.add_argument("--shapenet", required=True, help="ShapeNet root (ONet preprocessing)")
    ap.add_argument("--init", required=True, help="initial weights (released SuperFlex for init, init stage for asap)")
    ap.add_argument("--train-completions", default=None, help="asap: cached completions of the training views")
    ap.add_argument("--val-views", default=None, help="asap: root of the validation views (<bench>/<cat>/<id>.npz)")
    ap.add_argument("--val-completions", default=None, help="asap: cached completions of the validation views")
    ap.add_argument("--out", required=True, help="output directory (best.pt, last.pt)")
    ap.add_argument("--max-steps", type=int, default=None, help="override the number of steps (smoke tests)")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = OmegaConf.load(a.config or os.path.join(asap.ROOT, "configs",
                                                  f"decoder_{'init' if a.stage == 'init' else 'train'}.yaml"))
    t = cfg.train
    check_dir(a.shapenet, "ShapeNet")
    if not os.path.exists(a.init):
        raise SystemExit(f"[train] initial checkpoint not found at {a.init!r}")
    if a.stage == "asap":
        for p, what in ((a.train_completions, "training completions"), (a.val_views, "validation views"),
                        (a.val_completions, "validation completions")):
            check_dir(p, what)
    workers = t.num_workers if a.workers is None else a.workers
    torch.manual_seed(t.seed)
    np.random.seed(t.seed)
    os.makedirs(a.out, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(a.out, "config.yaml"))

    model = ASAPDecoder().cuda()
    state = load_state(a.init)
    target = model.net.state_dict()
    loadable = {k: v for k, v in state.items() if k in target and target[k].shape == v.shape}
    model.net.load_state_dict(loadable, strict=False)
    print(f"[train] init {a.init}: loaded {len(loadable)}/{len(target)} tensors", flush=True)

    norm = bool(t.normalize_input)
    if a.stage == "asap":
        train_loader = make_decoder_train_loader(a.shapenet, a.train_completions, t.batch_size, workers, t.n_iou,
                                                 augment=t.augment, p_complete=t.p_complete)
        val_loader = make_partial_loader(a.shapenet, a.val_views, cfg.val.bench, "val", t.batch_size, workers,
                                         cfg.val.objects, completion_root=a.val_completions)
        val_key = "completion"
    else:
        train_loader = make_loader(a.shapenet, "train", t.batch_size, workers, n_iou=t.n_iou, augment=t.augment)
        val_loader = make_loader(a.shapenet, "val", t.batch_size, workers, n_iou=t.n_iou, subset=cfg.val.objects)
        val_key = "points"
    steps_per_epoch = len(train_loader)
    total = a.max_steps or t.max_steps or t.epochs * steps_per_epoch
    epochs = math.ceil(total / steps_per_epoch)
    print(f"[train] stage={a.stage} steps/epoch={steps_per_epoch} total_steps={total} epochs={epochs}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=t.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t.lr, total_steps=total)
    loss_fn = DecoderLoss(cfg.loss)

    step, skipped, acc, n_acc, t0 = 0, 0, {}, 0, time.time()
    last = os.path.join(a.out, "last.pt")
    resume = torch.load(last, map_location="cpu", weights_only=False) if os.path.exists(last) else None
    if resume is not None and resume.get("total_steps") == total:
        model.net.load_state_dict(resume["model_state_dict"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        step, best = resume["step"], resume["best"]
        print(f"[train] resumed at step {step} (best val IoU {best:.4f})", flush=True)
    else:
        v0 = val_iou(model, val_loader, val_key, norm)
        print(f"[val] step=0 val_iou={v0:.4f}", flush=True)
        if a.stage == "asap":
            best = v0
            save(model, os.path.join(a.out, "best.pt"), step=0, val_iou=v0)
        else:  # init: select among the trained checkpoints only (step 0 = the released weights)
            best = -1.0
    model.train()
    while step < total:
        for batch in train_loader:
            if step >= total:
                break
            inp = batch["points"].cuda().float()
            if norm:  # decoder frame (Eq. 2) from the input; applied to every other quantity of the item
                inp, ts, ss = decoder_frame(inp)
            else:
                ts, ss = inp.new_zeros(inp.shape[0], 3), inp.new_ones(inp.shape[0])
            to_d = lambda x: (x.cuda().float() - ts[:, None]) / ss[:, None, None]  # noqa: E731
            out = model(inp)
            sb = {"points": inp, "points_iou": to_d(batch["points_iou"]), "occupancies": batch["occupancies"].cuda()}
            if a.stage == "asap":
                sb["surf_points"] = to_d(batch["partial"])                 # L_obs on the observation P_D
                sb["surf_nn"] = nearest_index(sb["surf_points"], inp)
                sb["complete_points"] = to_d(batch["complete_points"])     # L_full on S_D
            loss, logs = loss_fn(sb, out)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
            else:
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
                if torch.isfinite(gn):
                    opt.step()
                else:
                    skipped += 1
            sched.step()
            step += 1
            for k, v in logs.items():
                acc[k] = acc.get(k, 0.0) + v
            n_acc += 1
            if step % t.log_every == 0 or step == total:
                print(f"[train] step={step}/{total} lr={sched.get_last_lr()[0]:.2e} "
                      + " ".join(f"{k}={v / n_acc:.4f}" for k, v in acc.items())
                      + f" skipped={skipped} it/s={n_acc / (time.time() - t0):.2f}", flush=True)
                acc, n_acc, t0 = {}, 0, time.time()
            if step % t.eval_every == 0 or step == total:
                v = val_iou(model, val_loader, val_key, norm)
                print(f"[val] step={step} val_iou={v:.4f}", flush=True)
                if v > best:
                    best = v
                    save(model, os.path.join(a.out, "best.pt"), step=step, val_iou=v)
                save(model, last, step=step, val_iou=v, best=best, total_steps=total, opt=opt.state_dict(),
                     sched=sched.state_dict())
    print(f"[train] done: best val IoU {best:.4f}; weights in {os.path.join(a.out, 'best.pt')}", flush=True)


if __name__ == "__main__":
    main()
