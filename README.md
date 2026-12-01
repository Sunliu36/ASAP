# ASAP: High-Fidelity Amodal Shape Abstraction into Compact Primitive Representations from Single-View Point Clouds

Shao Yang Liu<sup>1</sup>, TzuYu Chuang<sup>2</sup>, Ching-Hsiang Chang<sup>1</sup>, YuanFu Yang<sup>2</sup>, Min Sun<sup>1</sup>

<sup>1</sup>National Tsing Hua University &nbsp; <sup>2</sup>National Yang Ming Chiao Tung University

[Project page](https://sunliu36.github.io/ASAP/) | [Interactive demo](https://sunliu36.github.io/ASAP/#demo) | [Paper](docs/static/pdf/ASAP_preprint.pdf) | [Appendix](docs/static/pdf/ASAP_appendix.pdf) | [Video](docs/static/video/asap_overview.mp4)

![ASAP overview](docs/static/img/teaser.png)

ASAP completes the hidden side of a single-view point cloud first, then abstracts the full shape into a compact
union of at most 16 deformable superquadrics (DSQs) in one forward pass. An optional observation-constrained
test-time refinement (OTR) reconciles the solids with the observed surface and free space.

This repository contains the full ASAP pipeline (completer, completion-aware decoder, deformable-superquadric
field, OTR), the training recipes of the completer and the decoder, the evaluation metrics, the trained decoder
weights and eight held-out demo views. "Supp." below refers to the appendix of the paper
([PDF](docs/static/pdf/ASAP_appendix.pdf)).

```
partial view P + camera c ──FPS 2,048──► completion frame (Eq. 1) ──► sensor-augmented AdaPoinTr ──► map back, FPS 4,096 = Y
Y ──► decoder frame (Eq. 2) ──► completion-aware decoder (PVCNN + 16 slots) ──► ≤16 DSQs + existence (Eq. 3-4)
                                                         └──► optional OTR on the slot features q (Eq. 7-8)
```

## Contents

| Path | What |
|---|---|
| `asap/` | our code (module map below) |
| `scripts/demo.py` | partial view → completion → primitives (→ OTR); prints IoU, #primitives, CD-L1, F-score, hidden F, time; writes JSON + PLY |
| `scripts/evaluate.py` | benchmark evaluation (per-object CSV + means) |
| `scripts/train_decoder.py` | decoder training (`--stage init`, `--stage asap`) |
| `scripts/train_completer.py` | completer training (HPR adaptation, sensor augmentation) |
| `scripts/prepare_views.py`, `scripts/prepare_completions.py` | data preparation (FPS targets, synthetic views, cached completions) |
| `configs/` | hyper-parameters of the paper (`model`, `decoder_init`, `decoder_train`, `completer_hpr`, `completer_sensor_aug`, `otr`, `eval`) and the held-out object lists (`splits/`) |
| `checkpoints/asap_decoder.pt` | ASAP decoder weights (8 MB, `state_dict` only) |
| `demo_data/` | 8 held-out ShapeNet views (one per category: airplane, car, chair, display, lamp, rifle, sofa, table) + `reference.csv` |
| `docs/`, `scripts/web_demo/` | project page with the in-browser demo (ONNX networks, example frames) and the scripts that build it |
| `third_party/superflex`, `third_party/PoinTr` | the parts of SuperFlex and PoinTr/AdaPoinTr used at run time, with their original `LICENSE` and a `NOTICE.md` listing what was taken and modified |

**Completer weights.** The weights of the sensor-augmented AdaPoinTr completer (130 MB) are too large for the
git repository. Download `asap_completer.pt` from the [Releases page](https://github.com/Sunliu36/ASAP/releases) and copy it to
`checkpoints/asap_completer.pt` to run the full pipeline. Without it, the demo uses the completion `Y` cached
with each demo view (computed by the same completer) and runs the decoder and OTR end to end.

## Installation

Python 3.10 and a CUDA GPU (any recent NVIDIA GPU; we used RTX A6000 and RTX 3090).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The decoder's PVCNN voxelization kernels (from SuperFlex) are compiled on first use when `nvcc` and `ninja` are
available (set `CUDA_HOME` to a CUDA 12.x toolkit; the `nvcc` of CUDA 11.5 fails with gcc 11, and the fallback
below is then used after the compiler error). Otherwise, or with
`ASAP_PVCNN_BACKEND=torch`, a PyTorch implementation of the two kernels is used; it reproduces the reference
feed-forward IoU and primitive counts of all demo views. Likewise, the completer uses the `pointnet2_ops` and
`chamfer` CUDA extensions when they are installed and PyTorch fallbacks otherwise (`asap/ext_fallback.py`;
the fallback farthest point sampling returns the same indices as the CUDA kernel, but is slower). To build the
extensions:

```bash
pip install wheel
pip install --no-build-isolation "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib"
cd third_party/PoinTr/extensions/chamfer_dist && python setup.py install
```

## Quick demo

```bash
python scripts/demo.py                # all 8 views, feed-forward (ff) and OTR
python scripts/demo.py --no-otr       # feed-forward only
python scripts/demo.py --cached --check-reference   # decoder on the cached Y, checked against reference.csv
```

Expected output with the cached completions (`--cached`, or when the completer weights are absent):

```
view               mode Y          IoU     ref #prim   CD-L1   F@1%   hidF ...
airplane_e9f39176  ff   cached  0.7166  0.7166     7  ...
airplane_e9f39176  otr  cached  0.75xx  0.7613     7  ...
...
[demo] ff: mean IoU 0.6616 (reference 0.6616), mean #primitives 6.12, ...
```

The `ff` rows reproduce the per-object values of the paper's held-out benchmark (`ref`, from
`demo_data/reference.csv`) to within 1e-4 IoU with the same primitive counts (both with the compiled PVCNN
kernels and with the PyTorch fallback). OTR draws random rays; its values vary by about ±0.01 IoU per view
around the reference (which was computed in batches of 16 with a different random stream), occasionally more on
thin structures (standard deviation 0.009 over the 1,000 held-out objects, at most 0.15), while the benchmark
mean is stable to about 0.02 percentage points.

With `checkpoints/asap_completer.pt`, the completer runs on each partial view alone (batch size 1). AdaPoinTr's
output is not bit-invariant to the batch composition (its k-NN and farthest point sampling turn last-bit
differences of the batched matrix products into different point selections), so `Y` differs slightly from the
cached completions, which were computed in batches of 16 (maximum nearest-neighbour deviation 0.010-0.024 on the
demo views; per-view IoU change up to about ±0.02, mean IoU over the 8 views 0.658 vs. 0.662). Run on the
original batches of 16 (`scripts/prepare_completions.py --keys configs/splits/heldout_3000.txt`), the completer
of this repository reproduces the cached completions bit for bit on the GPU model they were computed on (RTX A6000,
checked on 48 objects). On other GPUs the completions differ in the last bits (median nearest-neighbour deviation
about 2e-6 on an RTX 3090), which changes per-object IoU by at most 0.015 and the benchmark mean by less than 0.01
percentage points.

Outputs (in `outputs/`): `<view>_<mode>.json` (active primitives: half-axes, exponents, rotation matrix,
translation, taper, bend curvature, bend angle, existence, in the object frame of the view), `<view>_<mode>.ply`
(marching-cubes surface of the primitive union), `<view>_completion.xyz` and `demo_results.csv`.
Printed times are GPU times at batch size 1 after a warm-up; they depend on the GPU, its load and on whether the
CUDA extensions are installed, and are not the latency protocol of the paper.

## Evaluation

Data: ShapeNet in the Occupancy Networks preprocessing (13 categories, `pointcloud.npz`, `points.npz`,
`{train,val,test}.lst`, as released with [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks)
by Mescheder et al., CVPR 2019). Then

```bash
python scripts/prepare_views.py fps --shapenet $SHAPENET                       # pointcloud_4096.npz (targets)
python scripts/prepare_views.py benchmark --shapenet $SHAPENET --out $VIEWS --objects 3000 --heldout
python scripts/prepare_completions.py --completer checkpoints/asap_completer.pt \
    --views $VIEWS/hpr --out $COMPLETIONS/hpr --keys configs/splits/heldout_3000.txt
python scripts/evaluate.py --shapenet $SHAPENET --views $VIEWS --completions $COMPLETIONS [--otr]
# random yaw (Sec. 4.4): the hpr views rotated about the gravity axis by a seeded yaw
python scripts/prepare_views.py yaw --shapenet $SHAPENET --out $VIEWS
python scripts/prepare_completions.py --completer checkpoints/asap_completer.pt \
    --views $VIEWS/swing_yaw --out $COMPLETIONS/swing_yaw --keys configs/splits/heldout_1000.txt
python scripts/evaluate.py --shapenet $SHAPENET --views $VIEWS --completions $COMPLETIONS --bench swing_yaw [--otr]
```

`evaluate.py` scores the 1,000-object held-out benchmark (ShapeNet test objects disjoint from the 1,000
development-test objects; `configs/splits/heldout_1000.txt`). Its views and completions are a subset of the
3,000-object set above (`heldout_3000.txt`, in the order and batches of 16 in which the paper's completions were
computed). `evaluate.py --completer` instead runs the completer on the fly in the loader's batches.
Run times on one RTX 3090 with a 24-core CPU: `fps` 10 min, `benchmark` 13 min, completions of the 3,000 views
6 min, `evaluate.py` 13 min per 1,000 objects (18 min with OTR), mostly CPU time for marching cubes and the
mesh metrics.

## Training

```bash
# Completer: (1) HPR adaptation of the released AdaPoinTr-PCN weights, (2) sensor augmentation
python scripts/prepare_views.py train --shapenet $SHAPENET --out $TRAIN_VIEWS             # train_view{0,1}
python scripts/prepare_views.py train --shapenet $SHAPENET --out $TRAIN_VIEWS --tabletop  # train_tt{0,1}
python scripts/prepare_views.py benchmark --shapenet $SHAPENET --out $VAL_VIEWS --split val --objects 512 --variants hpr
python scripts/prepare_views.py val_tt --shapenet $SHAPENET --val-views $VAL_VIEWS/hpr --out $VAL_VIEWS/hpr_tt
python scripts/train_completer.py --config configs/completer_hpr.yaml --shapenet $SHAPENET \
    --train-views $TRAIN_VIEWS --val-views $VAL_VIEWS/hpr --init AdaPoinTr_PCN.pth --out runs/completer_hpr
python scripts/train_completer.py --config configs/completer_sensor_aug.yaml --shapenet $SHAPENET \
    --train-views $TRAIN_VIEWS --val-views $VAL_VIEWS/hpr --val-tt-views $VAL_VIEWS/hpr_tt \
    --init runs/completer_hpr/best.pt --out runs/completer_sensor_aug

# Decoder: training inputs are completions of the HPR-adapted completer (stage 1 above)
for v in train_view0 train_view1; do
  python scripts/prepare_completions.py --completer runs/completer_hpr/best.pt --train \
      --views $TRAIN_VIEWS/$v --out $TRAIN_COMPLETIONS/$v; done
python scripts/prepare_completions.py --completer runs/completer_hpr/best.pt --views $VAL_VIEWS/hpr --out $VAL_COMPLETIONS/hpr
python scripts/train_decoder.py --stage init --shapenet $SHAPENET --init <released SuperFlex ckpt.pt> --out runs/decoder_init
python scripts/train_decoder.py --stage asap --shapenet $SHAPENET --init runs/decoder_init/best.pt \
    --train-completions $TRAIN_COMPLETIONS --val-views $VAL_VIEWS --val-completions $VAL_COMPLETIONS --out runs/decoder
```

The released SuperFlex checkpoint is available from the [SuperFlex repository](https://github.com/gabrieltavernini/superflex),
and the AdaPoinTr-PCN weights (`AdaPoinTr_PCN.pth`) from the [PoinTr repository](https://github.com/yuxumin/PoinTr). In the init stage, `best.pt` is the
trained checkpoint with the best complete-input validation IoU (the released weights at step 0 are not
candidates). The scripts are the recipe of the paper ported from our experiment code. Re-run on an RTX 3090, the
`asap` stage started from our init checkpoint stays within 0.008 of our validation IoU at every 1,000 steps and
ends at 0.6658 (ours 0.6649, feed-forward benchmark IoU 65.83%). The full chain from the released
SuperFlex weights (`--stage init`, then `--stage asap`) gives 65.80% (three full-chain seeds in Supp. C.8: 65.85 ±
0.03%), and one epoch of sensor augmentation lands between our two original runs (validation CD-L1 0.0163 vs.
0.0158 and 0.0164). Stage 1 of the completer (HPR adaptation) was not re-run.

## Paper → code

| Paper | Code |
|---|---|
| Eq. 1 / Supp. A.4 (Eq. S4), completion frame (`t_C = b + 0.025 l v`, `s_C = 1.4 l`, FPS 2,048) | `asap/frames.py:completion_frame`, `asap/completer.py:complete` |
| Supp. A.4 (Eq. S5), completion output `Y = FPS_4096(s_C C(P_C) + t_C)` | `asap/completer.py:complete`, `asap/fps.py` |
| Eq. 2 / Supp. A.4 (Eq. S6), decoder frame (mean, `2 max|y - t_D|`, floor 1e-4) | `asap/frames.py:decoder_frame`, `to_frame` |
| Supp. A.4 (Eq. S7), denormalization (`a s_D`, `t s_D + t_D`, `κ / s_D`) | `asap/frames.py:denormalize` |
| Sec. 3.3 / Supp. A.6, decoder (PVCNN, 16 slots × 128, one layer applied 3×, head H) | `asap/model.py:ASAPDecoder`, `configs/model.yaml`, `third_party/superflex/superflex/superflex.py` |
| Eq. 3 / Supp. A.6, DSQ parameters and field `d_i(x)` | `asap/primitives.py:primitive_sdf` → `superflex/loss/utils.py:sdf_batch`; heads in `superflex/models/heads.py` |
| Eq. 4 / Supp. A.6, hard union and occupancy (`e_i > 0.5`) | `asap/primitives.py:union_sdf`, `occupancy` |
| Eq. 5 / Supp. A.7, probabilistic union (`clip(e_i σ(-d_i/0.001), 0, 0.9999)`) and `L_IoU` | `asap/losses.py:DecoderLoss.forward` |
| Eq. 6 / Supp. A.7, `L_D` = 0.2 L_obs + 0.2 L_IoU + 5 L_overlap + 1.26 L_sparse + 0.02 L_exist + 0.2 L_full | `asap/losses.py:DecoderLoss`, `full_surface_loss`; weights in `configs/decoder_train.yaml` |
| Sec. 3.4, training on completion errors (p = 0.8 completion / 0.2 complete; 12,000 steps, batch 32, lr 1e-4) | `asap/data.py:CompletionShapeNet`, `scripts/train_decoder.py`, `configs/decoder_train.yaml` |
| Supp. A.1, decoder initialization (20 epochs on complete inputs, lr 3e-4) | `scripts/train_decoder.py --stage init`, `configs/decoder_init.yaml` |
| Eq. 7 / Supp. A.8, LogSumExp union (k = 200, inactive = 10) | `asap/primitives.py:soft_union` |
| Eq. 8 / Supp. A.8, OTR objective (60 Adam steps, lr 0.005, weights 1 / 3 / 0.1 / 1, ≤512 rays, u ∈ [0, 0.9] ×4, [1.05, 1.6] ×2) | `asap/otr.py:refine`, `configs/otr.yaml` |
| Sec. 3.2 / Supp. A.3, sensor augmentation (tabletop views, occluder, edge bleed / flying points, density, rotation) | `asap/augment.py`, `asap/views.py`, `asap/data.py:CompleterViews`, `configs/completer_sensor_aug.yaml` |
| Supp. A.1, completer training (AdamW, wd 5e-4, warm-up 200, cosine, clip 10, 15 epochs, batch 16) | `scripts/train_completer.py`, `configs/completer_{hpr,sensor_aug}.yaml` |
| Sec. 4.1 / Supp. B.2, metrics (IoU, CD-L1, F@0.01, hidden recall / precision / F, free-space violation) | `asap/metrics.py` |
| Benchmark views and object subsets | `asap/views.py`, `asap/data.py:heldout_subset`, `scripts/prepare_views.py`, `configs/splits/` |

Names used in the experiment logs, for reference: the decoder is the "completion-aware DSQ decoder"; the
completer is the "sensor-augmented AdaPoinTr"; the "HPR-adapted AdaPoinTr" is its stage-1 checkpoint.

## Limits

* Only the DSQ primitive family of the paper is included; baselines, the timing harness of the paper's latency
  table, the grasp-filtering studies and the analytic collision-proxy queries of Sec. 4.6 are not part of this
  repository.
* The weights of the HPR-adapted completer (stage 1) and the cached training completions of the decoder (2.9 GB)
  are not included; they are produced by the Training commands above.
* Reproduction from raw ShapeNet in a fresh environment (RTX 3090): all benchmark, validation and training views
  are bit-identical to ours, and `evaluate.py` gives 65.83% IoU, CD-L1 1.883, F@0.01 36.06%, hidden F 39.53% and
  5.32 primitives feed-forward, 67.94% IoU with OTR and 59.06% under random yaw (paper: 65.83, 1.882, 36.06,
  39.56, 5.32, 67.93 and 59.06).
* The demo views are derived from ShapeNet (see `demo_data/reference.csv` for the object identifiers); ShapeNet's
  terms of use apply to them.

## License

The ASAP code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE). Noncommercial research,
teaching and personal use are permitted. For commercial use, please contact the authors.

Code under `third_party/` keeps its original MIT license (`third_party/*/LICENSE`, with a `NOTICE.md` listing what
was taken and modified). The demo views and the model weights are derived from ShapeNet and are subject to the
ShapeNet terms of use.

## Acknowledgements

ASAP builds on [SuperFlex](https://github.com/gabrieltavernini/superflex) and
[PoinTr / AdaPoinTr](https://github.com/yuxumin/PoinTr). We thank their authors for releasing their code.

## Citation

```bibtex
@misc{liu2026asap,
  title  = {ASAP: High-Fidelity Amodal Shape Abstraction into Compact
            Primitive Representations from Single-View Point Clouds},
  author = {Liu, Shao Yang and Chuang, TzuYu and Chang, Ching-Hsiang
            and Yang, YuanFu and Sun, Min},
  year   = {2026},
  note   = {Preprint}
}
```
