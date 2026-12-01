"""Observation-constrained test-time refinement, OTR (paper Sec. 3.5, Eq. 7-8; Supp. A.8).

Only the final slot features q (16 x 128) are optimized; the network weights (including the head H), the
existence probabilities and the active mask M_i = 1[e_i(q_0) > 0.5] stay at their feed-forward values.
With the LogSumExp union d~_q of Eq. 7 (k = 200, inactive slots = 10) and rays x(u) = c_D + u (p - c_D):

  L_OTR = w_surface E_{p in P_D} |T_0.05(d~_q(p))|                      (observed points on the surface)
        + w_prior   (1/16) sum_i ||q_i - q_0,i||^2                     (stay near the FF solution)
        + w_free    E_{x in F} [0.005 - d~_q(x)]_+ ,  u ~ U(0, 0.9)     (seen-through space is empty)
        + w_keep    E_{x in H} BCE(-d~_q(x)/0.01, sigmoid(-d~_{q0}(x)/0.01)),  u ~ U(1.05, 1.6)
                                                                       (keep FF occupancy behind the view)
Each step draws up to 512 rays (n_free // 4) of the observation, 4 free and 2 hidden samples per ray.
Adam, 60 steps, lr 0.005, weights surface 1 / free 3 / prior 0.1 / keep 1.
"""
import torch

from asap.primitives import primitive_sdf, soft_union

DEFAULT_OTR = dict(steps=60, lr=5e-3, w_obs=1.0, w_free=3.0, w_prior=0.1, w_keep=1.0)


def free_space_samples(points, camera, n_per_ray=4, max_frac=0.9):
    """Samples x(u), u ~ U(0, max_frac), on the camera -> observed-point segments (free set F)."""
    B, M, _ = points.shape
    u = torch.rand(B, M, n_per_ray, 1, device=points.device) * max_frac
    c = camera[:, None, None, :]
    return (c + u * (points[:, :, None, :] - c)).reshape(B, M * n_per_ray, 3)


def occluded_samples(points, camera, n_per_ray=2, lo=1.05, hi=1.6):
    """Samples x(u), u ~ U(lo, hi), beyond the observed points (hidden set H)."""
    B, M, _ = points.shape
    u = lo + (hi - lo) * torch.rand(B, M, n_per_ray, 1, device=points.device)
    c = camera[:, None, None, :]
    return (c + u * (points[:, :, None, :] - c)).reshape(B, M * n_per_ray, 3)


def refine(model, points, camera, steps=60, lr=5e-3, w_obs=1.0, w_free=3.0, w_prior=0.1, w_keep=1.0,
           margin=0.005, n_free=2048, trunc=0.05, keep_tau=0.01, obs_points=None):
    """points: the network input (Y_D); camera: c_D; obs_points: the observation P_D (defaults to points).
    All in the decoder frame. Returns the refined output dict (existence frozen at its FF value)."""
    obs = points if obs_points is None else obs_points
    with torch.no_grad():
        q0 = model.slot_features(points)
        out0 = model.heads(q0)
    exist = out0["exist"] > 0.5                                         # (B,N,1), frozen
    q = q0.clone().requires_grad_(True)
    opt = torch.optim.Adam([q], lr=lr)
    for _ in range(steps):
        out = {**model.heads(q), "exist": out0["exist"]}
        sel = torch.randperm(obs.shape[1], device=obs.device)[:n_free // 4]   # up to 512 rays
        free = free_space_samples(obs[:, sel], camera)
        d_obs = soft_union(primitive_sdf(obs, out), exist.expand(-1, -1, obs.shape[1]))
        d_free = soft_union(primitive_sdf(free, out), exist.expand(-1, -1, free.shape[1]))
        l_obs = (trunc * torch.tanh(d_obs / trunc)).abs().mean()
        l_free = torch.relu(margin - d_free).mean()
        l_prior = ((q - q0) ** 2).sum(-1).mean()
        loss = w_obs * l_obs + w_free * l_free + w_prior * l_prior
        if w_keep > 0:
            occ_x = occluded_samples(obs[:, sel], camera)
            ex = exist.expand(-1, -1, occ_x.shape[1])
            with torch.no_grad():
                o0 = torch.sigmoid(-soft_union(primitive_sdf(occ_x, out0), ex) / keep_tau)
            logit = -soft_union(primitive_sdf(occ_x, out), ex) / keep_tau
            loss = loss + w_keep * torch.nn.functional.binary_cross_entropy_with_logits(logit, o0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = model.heads(q)
        out["exist"] = out0["exist"]
        out["assign_matrix"] = None
    return out
