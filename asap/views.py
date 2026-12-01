"""Synthetic single-view observations (Supp. A.3, "Cached camera views").

Regular camera (SuperFlex's get_random_camera): c = b_S + d_S (sin phi cos theta, sin phi sin theta, cos phi),
theta ~ U(0, 2 pi), phi ~ U(pi/4, 3 pi/4) (polar axis z). Tabletop camera: c = b_S + d_S (cos e sin theta,
sin e, cos e cos theta), e ~ U(30, 70) degrees above the y-up horizon. b_S, d_S: bounding-box center and
diagonal of the complete cloud. Visibility: SuperFlex's hidden point removal (HRPOcclusion, radius 1e3 d_S,
spherical flipping about c, convex hull). 4,096 visible points are drawn, with replacement only when scarce.
Every view is seeded by crc32('<cat>/<id>:<salt>') so that the benchmark and training views are reproducible.
"""
import random
import zlib

import numpy as np

import asap  # noqa: F401
from superflex.data.transform_occlusions import HRPOcclusion, RandomOcclusion, get_random_camera

PHI = (np.pi / 4, 3 * np.pi / 4)
N_OUT = 4096
ELEV_TT = (30.0, 70.0)
MIN_OCC_POINTS = 256


def seed_for(key, salt):
    return zlib.crc32(f"{key}:{salt}".encode()) & 0x7FFFFFFF


def get_tabletop_camera(points, elev=ELEV_TT):
    lo, hi = points[:, :3].min(0), points[:, :3].max(0)
    theta = random.uniform(0, 2 * np.pi)
    e = np.radians(random.uniform(*elev))
    return (lo + hi) / 2 + np.linalg.norm(hi - lo) * np.array([np.cos(e) * np.sin(theta), np.sin(e),
                                                               np.cos(e) * np.cos(theta)])


def random_occluder(points, camera, normals=None):
    """1-2 spherical occluders between the camera and the partial (SuperFlex's RandomOcclusion);
    returns the surviving points (and normals), or the input if fewer than 256 points survive."""
    occ = RandomOcclusion(camera_position=camera, phi_range=PHI, always_apply=True, p=1.0)
    d = occ(points=points) if normals is None else occ(points=points, normals=normals)
    if d["points"].shape[0] >= MIN_OCC_POINTS:
        return d["points"], d.get("normals")
    return points, normals


def make_partial(points, normals, key, variant="hpr", salt=None, tabletop=False):
    """One seeded view of a complete cloud (100k points): (points (4096,3), normals, camera (3,), #visible).
    salt=None gives the benchmark views ('camera' / 'occ' / 'sample' seeds); variant 'hpr_occ' adds occluders."""
    s = seed_for(key, salt or "camera")
    random.seed(s)
    np.random.seed(s)
    cam = get_tabletop_camera(points) if tabletop else get_random_camera(points, phi_range=PHI)
    d = HRPOcclusion(camera_position=cam, always_apply=True, p=1.0)(points=points, normals=normals)
    p, n = d["points"], d["normals"]
    if variant == "hpr_occ":
        s2 = seed_for(key, "occ")
        random.seed(s2)
        np.random.seed(s2)
        p, n = random_occluder(p, cam, n)
    rng = np.random.default_rng(seed_for(key, f"{salt}_sample" if salt else "sample"))
    idx = rng.choice(p.shape[0], N_OUT, replace=p.shape[0] < N_OUT)
    return p[idx].astype(np.float32), n[idx].astype(np.float32), cam.astype(np.float32), p.shape[0]
