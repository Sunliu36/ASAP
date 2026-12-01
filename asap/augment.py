"""Sensor augmentation of the completer (paper Sec. 3.2; Supp. A.3).

Applied online, in this order, to one cached HPR view (regular camera with prob. 0.5, tabletop camera
otherwise; see asap/views.py): spherical occluder (prob. 0.5, SuperFlex's RandomOcclusion, kept only if
>= 256 points survive, then resampled to 4,096), edge-bleed / flying-point injection (prob. 0.75),
density reduction (prob. 1), rotation (z tilt, x tilt, y yaw, each with prob. 0.5).

inject_edges: the view is projected through a pinhole at its camera (looking at the partial's bbox center,
y up) so that the object spans w ~ U(60, 200) sensor pixels; the silhouette is rasterized on a 48 x 48 grid
(3 padding cells, one binary closing) and each point gets its distance to the silhouette in sensor
pixels and a ring index k = max(2, 1 + ceil(d_px)). Points in rings k = 2, 3, 4 whose background lies
>= 0.1 behind them move to the background (bleed, ring-specific probability, spatially coherent random
field with sigma 4 px) or to a uniform interpolation between their depth and the background (flying
point, independent draws, only without bleed). The background is the support plane y = min_y of the
complete target when the ray meets it within 3 units behind the point, else a surface U(0.3, 1.5)
farther. A second random field must exceed 0.6 for an event to be possible. The ring rates below are
sensor-informed constants measured on YCB-V/LM-O real-vs-rendered depth.
density_match: a target count n ~ log-U(800, 30000); only when n < 4096 (and < #points) the view keeps n
unique points, resampled with replacement to 4,096.
"""
import numpy as np
from scipy import ndimage
from scipy.special import ndtr

TILT, YAW = np.pi / 24, np.pi
BLEED = {2: 0.32043718224083084, 3: 0.17427908113391985, 4: 0.08690148836803283}
FLY = {2: 0.0306816019140317, 3: 0.027065004887585533, 4: 0.024540613679018813}
SPAN_PX = (60.0, 200.0)
GRID = 48
SMOOTH_PX = 4.0
GAP_MIN = 0.1
FAR = (0.3, 1.5)
FAR_MAX = 3.0
P_NEAR = 0.6
N_DENS = (800.0, 30000.0)


def _axis_rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def random_rotation(rng, p=0.5, always=False):
    """3x3 R (x -> R x): z tilt U(-pi/24, pi/24), then x tilt, then yaw about y U(-pi, pi); each applied
    with probability p (always=True: all three). The same R rotates the partial, the target and the camera."""
    R = np.eye(3)
    for axis, lim in ((2, TILT), (0, TILT), (1, YAW)):
        if always or rng.random() < p:
            R = _axis_rot(axis, rng.uniform(-lim, lim)) @ R
    return R


def inject_edges(p, cam, y_support, rng, stats=None):
    """p (N,3) visible points, cam (3,), y_support: support-plane height -> corrupted points (N,3)."""
    p = p.astype(np.float64)
    cam = cam.astype(np.float64)
    f = (p.min(0) + p.max(0)) / 2 - cam
    f /= np.linalg.norm(f)
    up = np.array([0.0, 1.0, 0.0]) if abs(f[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = p - cam
    t = np.linalg.norm(d, axis=1)
    ray = d / t[:, None]
    z = d @ f
    uv = np.stack([d @ r, d @ u], 1) / z[:, None]
    lo = uv.min(0)
    ext = max((uv.max(0) - lo).max(), 1e-9)
    px_cell = rng.uniform(*SPAN_PX) / GRID
    pad = 3
    ij = np.clip(np.floor((uv - lo) / ext * GRID).astype(int), 0, GRID - 1) + pad
    mask = np.zeros((GRID + 2 * pad,) * 2, bool)
    mask[ij[:, 0], ij[:, 1]] = True
    mask = ndimage.binary_closing(mask, iterations=1)
    mask[ij[:, 0], ij[:, 1]] = True
    edt = ndimage.distance_transform_edt(mask)[ij[:, 0], ij[:, 1]]
    dpx = np.maximum(edt - rng.random(len(p)), 0.0) * px_cell
    k = np.maximum(2, 1 + np.ceil(dpx).astype(int))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_pl = np.where(ray[:, 1] < -1e-6, (y_support - cam[1]) / ray[:, 1], np.inf)
    t_far = t + rng.uniform(*FAR)
    t_bg = np.where((t_pl > t) & (t_pl < t + FAR_MAX), t_pl, t_far)

    def field():
        g = ndimage.gaussian_filter(rng.standard_normal(mask.shape), SMOOTH_PX / px_cell)
        return ndtr(g / max(g.std(), 1e-12))[ij[:, 0], ij[:, 1]]

    gap_ok = (t_bg - t >= GAP_MIN) & (field() >= P_NEAR)
    uf = field()
    fly_u, a = rng.random(len(p)), rng.random(len(p))
    t_new = t.copy()
    n_b = n_f = 0
    for kk in (2, 3, 4):
        sel = (k == kk) & gap_ok
        bl = sel & (uf < BLEED[kk])
        fl = sel & ~bl & (fly_u < FLY[kk])
        t_new[bl] = t_bg[bl]
        t_new[fl] = t[fl] + a[fl] * (t_bg[fl] - t[fl])
        n_b, n_f = n_b + bl.sum(), n_f + fl.sum()
    if stats is not None:
        stats.update(ring=float((k <= 4).mean()), gap=float(((k <= 4) & gap_ok).mean()),
                     bleed=n_b / len(p), fly=n_f / len(p))
    return (cam + ray * t_new[:, None]).astype(np.float32)


def density_match(p, rng, n_out=4096):
    n = int(np.exp(rng.uniform(*np.log(N_DENS))))
    if n >= n_out or n >= len(p):
        return p
    keep = rng.choice(len(p), n, replace=False)
    return p[keep[rng.choice(n, n_out, replace=True)]]
