# Third-party code: SuperFlex

Source: https://github.com/gabrieltavernini/superflex (MIT License, see `LICENSE` in this directory,
unchanged). SuperFlex: Deformable Superquadrics for Point Cloud Decomposition.

Only the files needed at run time are included:

| Path | Used for |
|---|---|
| `superflex/superflex.py`, `superflex/models/*.py` | decoder network: PVCNN encoder, slot decoder, DSQ head (ASAP decoder) |
| `superflex/functional/` (incl. `src/`, PVCNN kernels adapted by SuperFlex from mit-han-lab/pvcnn, MIT) | voxelization kernels, JIT-compiled on first use |
| `superflex/loss/utils.py` | DSQ signed-distance field `sdf_batch` (paper Eq. 3) |
| `superflex/utils/evaluation.py`, `safe_operations.py`, `transforms.py` | `eval_mesh` (CD, F-score, normal consistency) and numerical helpers |
| `superflex/data/dataloader.py`, `transform.py`, `transform_occlusions.py` | ShapeNet dataset class, geometric augmentation, camera sampling, hidden point removal, spherical occluders |

Modifications (each marked with an `[ASAP supplementary]` comment in the file):

1. `superflex/loss/utils.py`: removed the unused import of `superflex.loss.sampler` (it requires a Cython build
   and sympy and is not used by `sdf_batch`).
2. `superflex/utils/evaluation.py`: the import of the dataset classes moved inside `build_dataloader` (lazy), so
   that `eval_mesh` can be imported without the data stack.
3. `superflex/data/dataloader.py`: the import of `torch_geometric.nn.fps` moved into the scene-dataset branch that
   uses it (lazy), so that torch-geometric is not required.

No other line was changed. When the CUDA toolkit is not available, `asap/pvcnn_fallback.py` (our code) replaces
the two compiled PVCNN functions by PyTorch implementations without modifying these files.
