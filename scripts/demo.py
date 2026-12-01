"""ASAP demo: partial view -> completion -> primitives [-> OTR] on the bundled held-out views.

    python scripts/demo.py                       # all views in demo_data/, feed-forward and OTR
    python scripts/demo.py --views chair_e76b4872 --no-otr
    python scripts/demo.py --cached              # always use the cached completion Y

If checkpoints/asap_completer.pt is present (not part of the code archive), the full pipeline runs, including the
completer; otherwise the cached completion Y stored with each view is used. For every view and mode the demo
prints IoU, number of primitives, CD-L1, F-score, hidden F-score and the GPU time of each stage, and writes
the primitive parameters (JSON) and the union surface (PLY) to --out.
"""
import argparse
import csv
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import asap  # noqa: E402
from asap import export, metrics  # noqa: E402
from asap.model import build_decoder  # noqa: E402
from asap.pipeline import decode  # noqa: E402

ROOT = asap.ROOT


def load_view(path, device):
    d = np.load(path)
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32))[None].to(device)  # noqa: E731
    n = d["points_iou"].shape[0]
    occ = d["occupancies"]
    if occ.dtype == np.uint8 and occ.shape[0] != n:
        occ = np.unpackbits(occ)[:n]
    return dict(partial=t(d["partial"]), camera=t(d["camera"]), completion=t(d["completion"]),
                points_iou=t(d["points_iou"]), occupancies=torch.from_numpy(occ.astype(bool))[None].to(device),
                surface=np.asarray(d["surface"], np.float32), surface_normals=np.asarray(d["surface_normals"], np.float32),
                category=str(d["category"]), model_id=str(d["model_id"]))


class Timer:
    def __init__(self, device):
        self.cuda = device.startswith("cuda")

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.cuda:
            torch.cuda.synchronize()
        self.ms = 1000 * (time.perf_counter() - self.t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "demo_data"), help="directory of demo views (.npz)")
    ap.add_argument("--views", default=None, help="comma-separated view names (default: all)")
    ap.add_argument("--decoder", default=os.path.join(ROOT, "checkpoints", "asap_decoder.pt"))
    ap.add_argument("--completer", default=os.path.join(ROOT, "checkpoints", "asap_completer.pt"))
    ap.add_argument("--cached", action="store_true", help="use the cached completion even if the completer is present")
    ap.add_argument("--otr-config", default=os.path.join(ROOT, "configs", "otr.yaml"))
    ap.add_argument("--no-otr", action="store_true", help="feed-forward only")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"), help="output directory (JSON + PLY)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the OTR ray sampling")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-reference", action="store_true",
                    help="exit with an error if a cached-completion FF IoU differs from demo_data/reference.csv by > 1e-3")
    a = ap.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("[demo] CUDA is required (the PVCNN voxelization of the decoder is a CUDA kernel)")
    paths = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    if a.views:
        want = set(a.views.split(","))
        paths = [p for p in paths if os.path.basename(p)[:-4] in want]
    if not paths:
        raise SystemExit(f"[demo] no demo views found in {a.data}")
    ref = {}
    ref_csv = os.path.join(a.data, "reference.csv")
    if os.path.exists(ref_csv):
        ref = {r["view"]: r for r in csv.DictReader(open(ref_csv))}
    os.makedirs(a.out, exist_ok=True)

    print(f"[demo] loading decoder {os.path.relpath(a.decoder, ROOT)}", flush=True)
    decoder = build_decoder(a.decoder, device=a.device)
    completer = None
    if not a.cached and os.path.exists(a.completer):
        from asap.completer import build_completer, complete
        print(f"[demo] loading completer {os.path.relpath(a.completer, ROOT)}: running the full pipeline", flush=True)
        completer = build_completer(a.completer, device=a.device)
    elif not a.cached:
        print(f"[demo] completer weights not found at {os.path.relpath(a.completer, ROOT)} (they are not part "
              "of the code archive because of their size): using the cached completion Y stored with each view.",
              flush=True)
    otr_cfg = None if a.no_otr else dict(OmegaConf.to_container(OmegaConf.load(a.otr_config)))
    modes = ["ff"] + ([] if otr_cfg is None else ["otr"])
    g = metrics.grid(device=a.device)

    # Warm-up (CUDA kernels, cuDNN autotuning) so that the printed times are steady-state.
    v0 = load_view(paths[0], a.device)
    decode(decoder, v0["completion"])
    if completer is not None:
        complete(completer, v0["partial"], v0["camera"])

    rows = []
    hdr = (f"{'view':18s} {'mode':4s} {'Y':6s} {'IoU':>7s} {'ref':>7s} {'#prim':>5s} {'CD-L1':>7s} {'F@1%':>6s} "
           f"{'hidF':>6s} {'t_complete':>10s} {'t_decode':>9s}")
    print(hdr + "\n" + "-" * len(hdr))
    for path in paths:
        name = os.path.basename(path)[:-4]
        v = load_view(path, a.device)
        t_c = float("nan")
        y, y_src = v["completion"], "cached"
        if completer is not None:
            with Timer(a.device) as tm:
                y = complete(completer, v["partial"], v["camera"])
            t_c, y_src = tm.ms, "model"
            nn = torch.cdist(y[0], v["completion"][0]).min(1).values
            print(f"[demo] {name}: completion vs cached Y: max nearest-neighbour distance {nn.max().item():.2e}",
                  flush=True)
        for mode in modes:
            torch.manual_seed(a.seed)
            np.random.seed(a.seed)  # surface sampling of the metrics
            with Timer(a.device) as tm:
                out = decode(decoder, y, v["camera"], v["partial"], otr_cfg if mode == "otr" else None)
            iou = float(metrics.iou(out, v["points_iou"], v["occupancies"])[0])
            m, mesh = metrics.object_metrics(out, v["surface"], v["surface_normals"],
                                             observed=v["partial"][0].cpu().numpy(), g=g)
            r = ref.get(name, {})
            t_complete = f"{'-':>10s}" if completer is None else f"{t_c:8.1f}ms"
            ref_iou = float(r[f"ref_{mode}_iou"]) if r else float("nan")
            ref_np = int(r[f"ref_{mode}_prims"]) if r else -1
            rows.append(dict(view=name, mode=mode, completion=y_src, iou=iou, ref_iou=ref_iou,
                             num_primitives=m["num_primitives"], ref_num_primitives=ref_np,
                             chamfer_l1=m.get("chamfer-L1", float("nan")), f_score=m["f-score"],
                             hidden_f=m["hidden_f"], ms_complete="" if completer is None else round(t_c, 3),
                             ms_decode=tm.ms))
            print(f"{name:18s} {mode:4s} {y_src:6s} {iou:7.4f} {ref_iou:7.4f} {m['num_primitives']:5d} "
                  f"{m.get('chamfer-L1', float('nan')):7.4f} {m['f-score']:6.3f} {m['hidden_f']:6.3f} "
                  f"{t_complete} {tm.ms:7.1f}ms", flush=True)
            base = os.path.join(a.out, f"{name}_{mode}")
            export.save_json(base + ".json", out, view=name, mode=mode, completion=y_src, iou=iou,
                             frame="input frame of the view (ShapeNet/ONet object frame)")
            export.save_mesh(base + ".ply", mesh)
            if mode == "ff":
                np.savetxt(os.path.join(a.out, f"{name}_completion.xyz"), y[0].cpu().numpy(), fmt="%.5f")

    print("-" * len(hdr))
    for mode in modes:
        rr = [r for r in rows if r["mode"] == mode]
        print(f"[demo] {mode}: mean IoU {np.mean([r['iou'] for r in rr]):.4f} (reference {np.nanmean([r['ref_iou'] for r in rr]):.4f}), "
              f"mean #primitives {np.mean([r['num_primitives'] for r in rr]):.2f}, "
              f"mean decode time {np.mean([r['ms_decode'] for r in rr]):.1f} ms")
    dev_name = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"
    print(f"[demo] times: {dev_name}, batch size 1, after one warm-up pass; t_complete = FPS + completion "
          f"frame + AdaPoinTr + map back + FPS; t_decode = decoder frame + decoder (+ OTR) + denormalization "
          f"(metrics and mesh extraction excluded). Outputs in {a.out}")
    with open(os.path.join(a.out, "demo_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if a.check_reference:
        bad = [r for r in rows if r["mode"] == "ff" and r["completion"] == "cached"
               and not (abs(r["iou"] - r["ref_iou"]) <= 1e-3 and r["num_primitives"] == r["ref_num_primitives"])]
        if bad:
            raise SystemExit(f"[demo] reference mismatch: {[r['view'] for r in bad]}")
        print("[demo] reference check passed (cached-completion FF IoU within 1e-3, same #primitives)")


if __name__ == "__main__":
    main()
