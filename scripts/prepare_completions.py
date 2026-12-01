"""Cache completions Y of stored views with a completer (inputs of the decoder training and evaluation).

    python scripts/prepare_completions.py --completer <weights> --views <views>/hpr --out <completions>/hpr
        every <views>/hpr/<cat>/<id>.npz -> <out>/<cat>/<id>.npz with points (4096,3) float32
    python scripts/prepare_completions.py --completer <HPR-adapted weights> --views <train views>/train_view0 \
        --out <train completions>/train_view0 --train
        training views: stores points (float16), the observation 'partial' and its 'camera' as well
The decoder of the paper was trained on completions of the HPR-adapted completer (configs/completer_hpr.yaml)
and evaluated on completions of the sensor-augmented completer. Views are processed in sorted order in
batches of --batch (16 in the paper's cached runs).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from asap.completer import build_completer, complete  # noqa: E402
from asap.data import check_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--completer", required=True)
    ap.add_argument("--views", required=True, help="directory <cat>/<id>.npz of views (points, camera)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default=None, help="optional text file of '<cat>/<id>' keys, in processing order")
    ap.add_argument("--train", action="store_true", help="also store the partial and camera (training views)")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    check_dir(a.views, "views")
    if not os.path.exists(a.completer):
        raise SystemExit(f"[completions] completer weights not found at {a.completer!r}")
    keys = (open(a.keys).read().split() if a.keys else
            sorted(f"{c}/{f[:-4]}" for c in os.listdir(a.views) for f in os.listdir(os.path.join(a.views, c))
                   if f.endswith(".npz")))
    model = build_completer(a.completer)
    todo = [k for k in keys if not os.path.exists(os.path.join(a.out, k + ".npz"))]
    print(f"[completions] {len(todo)}/{len(keys)} to do", flush=True)
    for b0 in range(0, len(todo), a.batch):
        ks = todo[b0:b0 + a.batch]
        src = [np.load(os.path.join(a.views, k + ".npz")) for k in ks]
        x = torch.stack([torch.from_numpy(d["points"].astype(np.float32)) for d in src]).cuda()
        cam = torch.stack([torch.from_numpy(d["camera"].astype(np.float32)) for d in src]).cuda()
        y = complete(model, x, cam).cpu().numpy()
        for k, d, pts in zip(ks, src, y):
            out = os.path.join(a.out, k + ".npz")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if a.train:
                np.savez(out + ".tmp.npz", points=pts.astype(np.float16), partial=d["points"], camera=d["camera"])
            else:
                np.savez(out + ".tmp.npz", points=pts.astype(np.float32))
            os.replace(out + ".tmp.npz", out)
        if (b0 // a.batch) % 25 == 24:
            print(f"[completions] {b0 + len(ks)}/{len(todo)}", flush=True)
    print(f"[completions] done -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
