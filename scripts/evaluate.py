"""Evaluate ASAP on a synthetic single-view benchmark (paper Sec. 4.1, Tables 1-2 protocol).

    python scripts/evaluate.py --shapenet <ShapeNet root> --views <views root> \
        --completions <cached completions root>  [--otr] [--out results.csv]
    python scripts/evaluate.py --shapenet ... --views ... --completer checkpoints/asap_completer.pt

Objects: the held-out test subset (default 1,000 objects, scripts/prepare_views.py builds its views; the
object list is configs/splits/heldout_1000.txt). The decoder reads the cached completion Y of every view
(<completions>/<bench>/<cat>/<id>.npz) or, with --completer, a completion computed on the fly with the
loader's batch size (16 in the paper's cached runs; AdaPoinTr is not bit-invariant to the batch composition,
so per-object values can differ slightly from a cached run). Prints the mean metrics and writes a
per-object CSV.
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import asap  # noqa: E402
from asap import metrics  # noqa: E402
from asap.data import make_partial_loader  # noqa: E402
from asap.model import build_decoder  # noqa: E402
from asap.pipeline import decode  # noqa: E402

COLUMNS = ["category", "name", "iou", "chamfer-L1", "chamfer-L2", "f-score", "f-score-15", "f-score-20", "normals",
           "num_primitives", "hidden_recall", "observed_recall", "hidden_frac", "hidden_precision", "hidden_f",
           "free_violation", "empty_mesh", "hidden_recall_20", "hidden_precision_20"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(asap.ROOT, "configs", "eval.yaml"))
    ap.add_argument("--shapenet", required=True, help="ShapeNet root (ONet preprocessing, with pointcloud_4096.npz)")
    ap.add_argument("--views", required=True, help="root of the stored partial views (<bench>/<cat>/<id>.npz)")
    ap.add_argument("--completions", default=None, help="root of cached completions (<bench>/<cat>/<id>.npz)")
    ap.add_argument("--completer", default=None, help="completer weights (computes the completions instead)")
    ap.add_argument("--decoder", default=os.path.join(asap.ROOT, "checkpoints", "asap_decoder.pt"))
    ap.add_argument("--bench", default=None, help="view variant (default from the config: hpr)")
    ap.add_argument("--objects", type=int, default=None, help="number of held-out objects (default 1000)")
    ap.add_argument("--dev", action="store_true", help="development-test subset instead of the held-out one")
    ap.add_argument("--otr", action="store_true", help="apply OTR (configs/otr.yaml)")
    ap.add_argument("--otr-config", default=os.path.join(asap.ROOT, "configs", "otr.yaml"))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-objects", type=int, default=None, help="stop after this many objects (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="asap_eval.csv")
    a = ap.parse_args()
    cfg = OmegaConf.load(a.config)
    bench, n_obj = a.bench or cfg.bench, a.objects or cfg.objects
    bs, workers = a.batch_size or cfg.batch_size, a.workers if a.workers is not None else cfg.num_workers
    if not a.completions and not a.completer:
        raise SystemExit("[eval] give --completions (cached Y) or --completer (weights)")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    loader = make_partial_loader(a.shapenet, a.views, bench, "test", bs, workers, n_obj, heldout=not a.dev,
                                 completion_root=a.completions)
    decoder = build_decoder(a.decoder)
    completer = None
    if a.completer:
        from asap.completer import build_completer, complete
        completer = build_completer(a.completer)
    otr = dict(OmegaConf.to_container(OmegaConf.load(a.otr_config))) if a.otr else None
    g = metrics.grid(cfg.mc_res)
    rows = []
    for batch in loader:
        part, cam = batch["partial"].cuda(), batch["camera"].cuda()
        y = complete(completer, part, cam) if completer is not None else batch["completion"].cuda()
        out = decode(decoder, y, cam, part, otr)
        ious = metrics.iou(out, batch["points_iou"].cuda(), batch["occupancies"].cuda()).cpu()
        fv = metrics.free_violation(out, part, cam).cpu()
        for b in range(y.shape[0]):
            m, _ = metrics.object_metrics(metrics.slice_out(out, b), batch["points"][b].numpy(),
                                          batch["normals"][b].numpy(), observed=batch["partial"][b].numpy(), g=g)
            rows.append({"category": batch["category"][b], "name": batch["model_id"][b], "iou": float(ious[b]),
                         "free_violation": float(fv[b]), **{k: v for k, v in m.items() if k in COLUMNS}})
        print(f"[eval] {len(rows)} objects, running IoU {np.mean([r['iou'] for r in rows]):.4f}", flush=True)
        if a.max_objects and len(rows) >= a.max_objects:
            break
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    means = {k: float(np.mean([r[k] for r in rows if k in r and not math.isnan(r[k])]))
             for k in COLUMNS[2:] if any(k in r for r in rows)}
    print(f"RESULT bench={bench} objects={len(rows)} mode={'otr' if otr else 'ff'} "
          f"completion={'model' if completer else 'cached'} " + " ".join(f"{k}={v:.4f}" for k, v in means.items()))
    print(f"[eval] per-object metrics written to {a.out}")


if __name__ == "__main__":
    main()
