"""Export the ASAP completer and decoder to ONNX for the in-browser demo (onnxruntime-web, wasm).

Changes for export only (the network weights and layers are unchanged):
  * AdaPoinTr's internal farthest point sampling uses a plain argmax (first maximum on exact ties) in float32
    instead of the CUDA kernel's tie-breaking emulation, so the traced graph holds no per-step constants.
  * The PVCNN voxelization uses the PyTorch fallback (ScatterElements with add reduction).
Then the completer weights are quantized (int8, dynamic, MatMul/Gemm) and every variant is checked end to
end (completion + decoder, IoU against the ShapeNet ground truth) on the 8 demo views of the repository.

usage: export_web_models.py <ASAP repo> <completer.pt> <out dir>
"""
import glob
import os
import sys
import time

os.environ["ASAP_PVCNN_BACKEND"] = "torch"
repo, ckpt, out = sys.argv[1:4]
sys.path.insert(0, repo)
os.makedirs(out, exist_ok=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(8)
import asap.ext_fallback as EF  # noqa: E402
import asap.fps as F  # noqa: E402


def fps_export(xyz, n):
    """FPS with the kernel's start (index 0), skip rule (squared norm <= 1e-3) and float32 distances;
    exact ties go to the first index."""
    B, N, _ = xyz.shape
    xyz = xyz.float()
    valid = (xyz * xyz).sum(-1) > 1e-3
    ar = torch.arange(B)
    dist = torch.full((B, N), 1e10)
    last = torch.zeros(B, dtype=torch.long)
    idx = [last]
    for _ in range(1, n):
        d = ((xyz - xyz[ar, last][:, None]) ** 2).sum(-1)
        dist = torch.where(valid, torch.minimum(dist, d), dist)
        last = torch.where(valid, dist, torch.full_like(dist, -1.0)).argmax(1)
        idx.append(last)
    return torch.stack(idx, 1).int()


EF._fps_torch = lambda xyz, n: fps_export(xyz, n)

from asap.completer import build_completer  # noqa: E402
from asap.frames import completion_frame, decoder_frame, denormalize  # noqa: E402
from asap.model import build_decoder  # noqa: E402
from asap.primitives import occupancy  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

KEYS = ("scale", "shape", "rotate", "trans", "tapering", "bending_k", "bending_a", "exist")


class ComplWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[-1]


class DecWrap(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, y):
        o = self.d(y)
        return tuple(o[k] for k in KEYS)


com = build_completer(ckpt, device="cpu")
dec = build_decoder(os.path.join(repo, "checkpoints", "asap_decoder.pt"), device="cpu")
for m in dec.modules():  # SuperFlex keeps a few constant tensors on CUDA as plain attributes
    for k, v in list(vars(m).items()):
        if torch.is_tensor(v) and v.is_cuda:
            setattr(m, k, v.cpu())
views = sorted(glob.glob(os.path.join(repo, "demo_data", "*.npz")))


def prep(d):
    part = torch.from_numpy(d["partial"]).float()[None]
    cam = torch.from_numpy(d["camera"]).float()[None]
    x = F.gather_points(part, F._fps_torch(part, 2048))
    t, s = completion_frame(x, cam)
    return ((x - t) / s).contiguous(), t, s


xc0, _, _ = prep(np.load(views[0]))
c32 = os.path.join(out, "asap_completer_fp32.onnx")
d32 = os.path.join(out, "asap_decoder.onnx")
c8 = os.path.join(out, "asap_completer.onnx")
t0 = time.time()
torch.onnx.export(ComplWrap(com).eval(), (xc0,), c32, opset_version=17, dynamo=False, input_names=["x"],
                  output_names=["y"], do_constant_folding=True)
yd0 = decoder_frame(torch.from_numpy(np.load(views[0])["completion"]).float()[None])[0]
torch.onnx.export(DecWrap(dec).eval(), (yd0,), d32, opset_version=17, dynamo=False, input_names=["y"],
                  output_names=list(KEYS), do_constant_folding=True)
quantize_dynamic(c32, c8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
print(f"export {time.time() - t0:.0f}s: completer fp32 {os.path.getsize(c32) / 1e6:.1f} MB, int8 "
      f"{os.path.getsize(c8) / 1e6:.1f} MB, decoder {os.path.getsize(d32) / 1e6:.1f} MB", flush=True)


def iou_of(o, d):
    q = torch.from_numpy(d["points_iou"]).float()[None]
    occ = occupancy(q, o)[0].numpy()
    gt = np.unpackbits(d["occupancies"])[: len(occ)].astype(bool)
    return float((occ & gt).sum() / max((occ | gt).sum(), 1))


opts = ort.SessionOptions()
opts.intra_op_num_threads = 1  # like the browser without cross-origin isolation
ds = ort.InferenceSession(d32, opts, providers=["CPUExecutionProvider"])
for name, path in (("fp32", c32), ("int8", c8)):
    cs = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    ious, tc, td = [], [], []
    for v in views:
        d = np.load(v)
        xc, t, s = prep(d)
        a = time.time()
        y = cs.run(None, {"x": xc.numpy()})[0]
        tc.append(time.time() - a)
        Y = F.fps(torch.from_numpy(y) * s + t, 4096)
        yd, tD, sD = decoder_frame(Y)
        a = time.time()
        res = ds.run(None, {"y": yd.numpy()})
        td.append(time.time() - a)
        o = denormalize({k: torch.from_numpy(r) for k, r in zip(KEYS, res)}, tD, sD)
        ious.append(iou_of(o, d))
    print(f"{name}: mean IoU {np.mean(ious):.4f} per view {np.round(ious, 4).tolist()} | 1-thread CPU: completer "
          f"{np.mean(tc):.2f}s decoder {np.mean(td):.2f}s", flush=True)
# reference: cached paper completion + PyTorch decoder
ref = []
for v in views:
    d = np.load(v)
    Yc = torch.from_numpy(d["completion"]).float()[None]
    yd, tD, sD = decoder_frame(Yc)
    with torch.no_grad():
        ref.append(iou_of(denormalize(dec(yd), tD, sD), d))
print(f"reference (paper completions, PyTorch decoder): mean IoU {np.mean(ref):.4f}")
