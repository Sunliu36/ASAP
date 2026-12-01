"""Datasets (ShapeNet in the Occupancy Networks preprocessing, loaded with SuperFlex's ShapeNet class).

Expected layout (paths are arguments of the scripts):
  <shapenet>/<category>/<model_id>/{pointcloud.npz, points.npz, pointcloud_4096.npz}, <category>/{train,val,test}.lst
    pointcloud.npz       100k surface points + normals            (ONet release)
    points.npz           100k occupancy queries + packed labels    (ONet release)
    pointcloud_4096.npz  FPS sample of pointcloud.npz (scripts/prepare_views.py fps)
  <views>/<bench>/<category>/<model_id>.npz       partial view: points (4096,3), normals, camera (3,)
  <completions>/<bench>/<category>/<model_id>.npz  completion: points (4096,3)
  <train_views>/train_view{0,1}|train_tt{0,1}/<category>/<model_id>.npz   training views
  <train_completions>/train_view{0,1}/<category>/<model_id>.npz           points, partial, camera
"""
import os
import random
import zipfile

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data._utils.collate import default_collate

import asap  # noqa: F401
from superflex.data.dataloader import ShapeNet
from superflex.data.transform_occlusions import HRPOcclusion, get_random_camera
from asap import augment
from asap.views import PHI, random_occluder

# Category order of the object list (it defines fixed_subset / heldout_subset and hence the benchmark objects).
SHAPENET_ORDER = ["03211117", "02691156", "03636649", "02828884", "03001627", "04090263", "04379243",
                  "02958343", "04401088", "02933112", "03691459", "04256520", "04530566"]


def check_dir(path, what="dataset"):
    if not path or not os.path.isdir(path):
        raise SystemExit(f"[asap] {what} not found at {path!r}")
    return path


def _pinned_categories(path):
    present = {d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))}
    return list(SHAPENET_ORDER) if present == set(SHAPENET_ORDER) else None


def data_cfg(shapenet_path, augment=False, occlusions=False, use_fps=False, categories=None):
    if categories is None:
        categories = _pinned_categories(shapenet_path)
    return OmegaConf.create({
        "shapenet": {"path": shapenet_path, "categories": categories, "normalize": False,
                     "load_occupancy": True, "use_fps": use_fps},
        "trainer": {"augmentations": augment, "occlusions": occlusions, "force_occlusions": False},
    })


def subsample_collate(n_iou):
    """Randomly keep n_iou occupancy queries per object (unbiased IoU-loss estimate)."""
    def collate(items):
        if n_iou:
            for it in items:
                m = it["points_iou"].shape[0]
                if m > n_iou:
                    idx = torch.from_numpy(np.random.choice(m, n_iou, replace=False))
                    it["points_iou"] = it["points_iou"][idx]
                    it["occupancies"] = it["occupancies"][idx]
        return default_collate(items)
    return collate


def worker_init(wid):
    s = (torch.initial_seed() + wid) % 2**32
    np.random.seed(s)
    random.seed(s)


def fixed_subset(ds, n, seed=0):
    """The first n of a seeded permutation, sorted (development-test / validation subsets)."""
    if not n or n >= len(ds):
        return ds
    idx = np.sort(np.random.default_rng(seed).permutation(len(ds))[:n])
    return Subset(ds, idx.tolist())


def heldout_subset(ds, n, exclude=1000, seed=1):
    """n test objects disjoint from fixed_subset(exclude) (the held-out benchmark)."""
    dev = set(fixed_subset(ds, exclude).indices) if exclude and exclude < len(ds) else set()
    pool = np.array([i for i in range(len(ds)) if i not in dev])
    idx = np.sort(np.random.default_rng(seed).permutation(pool)[:n])
    return Subset(ds, idx.tolist())


def make_loader(shapenet_path, split, batch_size, num_workers, n_iou=None, augment=False, subset=None,
                shuffle=None, heldout=False):
    """Complete-input loader (decoder initialization stage and complete-input evaluation)."""
    check_dir(shapenet_path, "ShapeNet")
    ds = ShapeNet(split=split, cfg=data_cfg(shapenet_path, augment, False, split in ("val", "test")))
    ds = (heldout_subset if heldout else fixed_subset)(ds, subset)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split == "train") if shuffle is None else shuffle,
                      num_workers=num_workers, pin_memory=True, drop_last=(split == "train"),
                      collate_fn=subsample_collate(n_iou), worker_init_fn=worker_init,
                      persistent_workers=num_workers > 0)


class PartialEval(Dataset):
    """Benchmark item: complete target ('points', 'normals', 'points_iou', 'occupancies' from ShapeNet)
    plus the stored view ('partial', 'partial_normals', 'camera') and, with completion_root, the stored
    completion ('completion'). A view file with 'gt_rot' (rotated benchmarks) rotates the target too."""

    def __init__(self, base, view_root, bench, completion_root=None):
        self.ds = base.dataset if isinstance(base, Subset) else base
        self.idx = base.indices if isinstance(base, Subset) else list(range(len(base)))
        self.root = os.path.join(view_root, bench)
        self.croot = os.path.join(completion_root, bench) if completion_root else None

    def __len__(self):
        return len(self.idx)

    def key(self, j):
        m = self.ds.models[self.idx[j]]
        return m["category"], m["model_id"]

    def __getitem__(self, j):
        item = self.ds[self.idx[j]]
        cat, mid = self.key(j)
        p = np.load(os.path.join(self.root, cat, f"{mid}.npz"))
        item["partial"] = torch.from_numpy(p["points"]).float()
        item["partial_normals"] = torch.from_numpy(p["normals"]).float()
        item["camera"] = torch.from_numpy(p["camera"]).float()
        item["category"] = cat
        if "gt_rot" in p.files:
            R = torch.from_numpy(p["gt_rot"]).float()
            for k in ("points", "normals", "points_iou"):
                if k in item:
                    item[k] = item[k].float() @ R.T
        if self.croot:
            item["completion"] = torch.from_numpy(
                np.load(os.path.join(self.croot, cat, f"{mid}.npz"))["points"]).float()
        return item


def make_partial_loader(shapenet_path, view_root, bench, split, batch_size, num_workers, subset,
                        heldout=False, completion_root=None):
    check_dir(shapenet_path, "ShapeNet")
    check_dir(os.path.join(view_root, bench), "partial views")
    if completion_root:
        check_dir(os.path.join(completion_root, bench), "cached completions")
    ds = ShapeNet(split=split, cfg=data_cfg(shapenet_path, use_fps=True))
    ds = PartialEval((heldout_subset if heldout else fixed_subset)(ds, subset), view_root, bench, completion_root)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                      collate_fn=subsample_collate(None), worker_init_fn=worker_init)


class CompletionShapeNet(ShapeNet):
    """Training items of the completion-aware decoder (paper Sec. 3.4).

    With probability 1 - p_complete, 'points' (the network input) is a cached completion of one of the
    object's two seeded HPR training views (<completion_root>/train_view{0,1}/<cat>/<id>.npz, keys points,
    partial, camera), and 'partial' is the view it was completed from; with probability p_complete both are
    a clean 4,096-point sample of the complete surface (camera from SuperFlex's get_random_camera). The input,
    the observation, the camera, the complete sample 'complete_points' and the occupancy queries share the
    item's geometric augmentation (SuperFlex's training transforms)."""

    def __init__(self, split, cfg, completion_root, views=("train_view0", "train_view1"), n_points=4096,
                 p_complete=0.2):
        super().__init__(split=split, cfg=cfg)
        self.croot, self.views, self.n_points, self.p_complete = completion_root, list(views), n_points, p_complete
        missing = [f"{v}/{m['category']}/{m['model_id']}" for v in self.views for m in self.models
                   if not os.path.exists(f"{self.croot}/{v}/{m['category']}/{m['model_id']}.npz")]
        if missing:
            raise FileNotFoundError(f"{len(missing)} completions missing under {self.croot}, e.g. {missing[:3]}")

    def _load_pointcloud(self, model_path):
        pc = np.load(f"{model_path}/pointcloud.npz")
        pts, nrm = pc["points"].astype(np.float32), pc["normals"].astype(np.float32)
        full = np.random.choice(pts.shape[0], self.n_points, replace=False)
        self._complete = pts[full]
        if random.random() < self.p_complete:
            p, self._partial = pts[full], pts[full]
            self._camera = get_random_camera(pts, phi_range=PHI).astype(np.float32)
        else:
            cat, mid = model_path.rstrip("/").split("/")[-2:]
            d = np.load(f"{self.croot}/{random.choice(self.views)}/{cat}/{mid}.npz")
            p, self._partial = d["points"].astype(np.float32), d["partial"].astype(np.float32)
            self._camera = d["camera"].astype(np.float32)
        return p, np.zeros_like(p), pts[full], nrm[full], pc

    def __getitem__(self, idx):
        for attempt in range(3):  # transient read errors on network file systems
            try:
                return self._getitem(idx)
            except (zipfile.BadZipFile, OSError, ValueError, EOFError) as e:
                print(f"[data] read error idx={idx} attempt={attempt + 1}: {type(e).__name__}: {e}", flush=True)
        return self._getitem(int(np.random.randint(len(self))))

    def _getitem(self, idx):
        res = super().__getitem__(idx)
        M = res["aug_matrix"].numpy()
        A, b = M[:3, :3], M[:3, 3]
        res["complete_points"] = torch.from_numpy((self._complete @ A.T + b).astype(np.float32))
        res["camera"] = torch.from_numpy((A @ self._camera + b).astype(np.float32))
        res["partial"] = torch.from_numpy((self._partial @ A.T + b).astype(np.float32))
        return res


def make_decoder_train_loader(shapenet_path, completion_root, batch_size, num_workers, n_iou, augment=True,
                              p_complete=0.2):
    check_dir(shapenet_path, "ShapeNet")
    check_dir(completion_root, "cached training completions")
    ds = CompletionShapeNet("train", data_cfg(shapenet_path, augment=augment), completion_root,
                            p_complete=p_complete)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True,
                      drop_last=True, collate_fn=subsample_collate(n_iou), worker_init_fn=worker_init,
                      persistent_workers=num_workers > 0)


# ----------------------------------------------------------------------------------------------- completer
REGULAR_VIEWS = ("train_view0", "train_view1")
TABLETOP_VIEWS = ("train_tt0", "train_tt1")
N_GT, N_PARTIAL = 16384, 4096


def object_keys(shapenet_path, split):
    """'<cat>/<id>' keys of a split in the pinned category order."""
    cats = data_cfg(shapenet_path).shapenet.categories or sorted(
        d for d in os.listdir(shapenet_path) if os.path.isdir(os.path.join(shapenet_path, d)))
    return [f"{c}/{i}" for c in cats for i in open(os.path.join(shapenet_path, c, f"{split}.lst")).read().split()]


class CompleterViews(Dataset):
    """Training items of the sensor-augmented completer (Supp. A.3): one cached HPR view (tabletop
    pool with probability p_tt, regular pool otherwise), then the online augmentations of asap/augment.py.
    Returns (partial (4096,3), complete target (16384,3), camera (3,))."""

    def __init__(self, shapenet_path, view_root, keys, p_occluder=0.5, p_tt=0.5, p_inj=0.75, p_dens=1.0,
                 aug_rot=True):
        self.shapenet, self.view_root, self.keys = shapenet_path, view_root, keys
        self.p_occluder, self.p_tt, self.p_inj, self.p_dens, self.aug_rot = p_occluder, p_tt, p_inj, p_dens, aug_rot

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        views = TABLETOP_VIEWS if random.random() < self.p_tt else REGULAR_VIEWS
        d = np.load(os.path.join(self.view_root, random.choice(views), k + ".npz"))
        p, cam = d["points"].astype(np.float32), d["camera"].astype(np.float64)
        if random.random() < self.p_occluder:
            q, _ = random_occluder(p, cam)
            if q is not p:
                p = q[np.random.choice(q.shape[0], N_PARTIAL, replace=q.shape[0] < N_PARTIAL)]
        gt = np.load(os.path.join(self.shapenet, k, "pointcloud.npz"))["points"]
        y_support = float(gt[:, 1].min())
        gt = gt[np.random.choice(gt.shape[0], N_GT, replace=False)].astype(np.float32)
        if self.p_inj or self.p_dens or self.aug_rot:
            rng = np.random.default_rng(np.random.randint(2**31))
            if random.random() < self.p_inj:
                p = augment.inject_edges(p, cam, y_support, rng)
            if random.random() < self.p_dens:
                p = augment.density_match(p, rng)
            if self.aug_rot:
                R = augment.random_rotation(rng)
                p, gt, cam = (p @ R.T).astype(np.float32), (gt @ R.T).astype(np.float32), R @ cam
        return torch.from_numpy(np.ascontiguousarray(p)), torch.from_numpy(gt), torch.from_numpy(cam).float()
