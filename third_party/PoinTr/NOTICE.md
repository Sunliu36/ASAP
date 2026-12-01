# Third-party code: PoinTr / AdaPoinTr

Source: https://github.com/yuxumin/PoinTr, commit 4603257 (MIT License, see `LICENSE` in this directory,
unchanged). AdaPoinTr: Diverse Point Cloud Completion with Adaptive Geometry-Aware Transformers.

Only the files needed to build, run and fine-tune the AdaPoinTr network are included:
`models/AdaPoinTr.py`, `models/Transformer_utils.py`, `models/build.py`, `utils/{registry,config,logger,misc}.py`,
`extensions/chamfer_dist/` (Chamfer-distance CUDA extension: `__init__.py`, sources and `setup.py`; its file
headers name its original authors) and `cfgs/PCN_models/AdaPoinTr.yaml` (the PCN model configuration, whose
`model` block `asap/completer.py` reproduces).

Modifications:

1. `models/__init__.py` is reduced: the original also imports and registers TopNet, PoinTr, GRNet, PCN,
   FoldingNet and SnowFlakeNet, which are not shipped; ours imports `build_model_from_cfg` and AdaPoinTr only.

No other file was changed. The CUDA extensions `pointnet2_ops` (https://github.com/erikwijmans/Pointnet2_PyTorch,
not shipped) and `chamfer` (`extensions/chamfer_dist`) are used when installed; otherwise
`asap/ext_fallback.py` (our code) registers PyTorch implementations under the same module names
(`asap/fps.py` reproduces the pointnet2_ops farthest point sampling index for index, including its tie-breaking).
The released AdaPoinTr-PCN weights (initialization of our completer training) are available from the PoinTr
repository and are not included.
