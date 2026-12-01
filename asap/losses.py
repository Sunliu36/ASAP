"""Decoder training objective (paper Eq. 5-6; Supp. A.7).

L_D = 0.2 L_obs + 0.2 L_IoU + 5 L_overlap + 1.26 L_sparse + 0.02 L_exist + 0.2 L_full

L_obs, L_IoU, L_overlap, L_sparse and L_exist follow SuperFlex's unsupervised IoU objective
(superflex.loss.loss.IoULoss), with the observed-surface term evaluated on the original observation
P_D (each observed point takes the soft assignment of its nearest completed input point). L_full fits
the hard union (Eq. 4) to the complete surface S_D.
"""
import torch
import torch.nn as nn

from asap.primitives import primitive_sdf, union_sdf

LOSS_DEFAULTS = dict(truncation=0.05, leaky_relu=0.1, w_iou=0.2, w_sdf=0.2, w_overlap=5.0, w_sps=1.26,
                     w_ext=0.02, temperature=1e-3, exist_thred=24, w_full_surf=0.2)


class DecoderLoss(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        c = dict(LOSS_DEFAULTS, **(dict(cfg) if cfg else {}))
        self.truncation, self.leaky = c["truncation"], c["leaky_relu"]
        self.w_iou, self.w_sdf, self.w_overlap = c["w_iou"], c["w_sdf"], c["w_overlap"]
        self.w_sps, self.w_ext, self.w_full = c["w_sps"], c["w_ext"], c["w_full_surf"]
        self.temperature, self.exist_thred = c["temperature"], c["exist_thred"]

    def forward(self, batch, out):
        """batch (decoder frame, on the model's device): 'points' network input (B,4096,3); 'points_iou'
        occupancy queries Q_D and 'occupancies' labels g; optional 'surf_points' (the observation P_D) with
        'surf_nn' (index of each observed point's nearest input point); optional 'complete_points' S_D."""
        pc, points_iou, gt_occ = batch["points"], batch["points_iou"], batch["occupancies"].float()
        out = dict(out)
        out["scale"] = torch.clamp(out["scale"], min=0.01)   # loss-local half-axis clamp
        logs = {}

        # L_obs: assignment-weighted, truncated (T_0.05), leaky-rectified SDF at the observed points.
        assign = out["assign_matrix"].transpose(1, 2)                          # (B,N,Ms)
        if "surf_points" in batch:
            pc = batch["surf_points"]
            nn_idx = batch["surf_nn"][:, None, :].expand(-1, assign.shape[1], -1)
            assign = torch.gather(assign, 2, nn_idx)
        sdf_surf = primitive_sdf(pc, out, use_floor=True)
        trunc = self.truncation * torch.tanh(sdf_surf / self.truncation)
        l_sdf = 16 * (assign * torch.abs(nn.functional.leaky_relu(trunc, negative_slope=self.leaky))).sum(1).mean()

        # L_IoU (Eq. 5): p_i = clip(e_i sigmoid(-d_i / 0.001), 0, 0.9999), p = 1 - prod_i (1 - p_i).
        exist_w = out["exist"]
        sdf_vol = primitive_sdf(points_iou, out, use_floor=True)
        p_occ = torch.clamp(exist_w * torch.sigmoid(-sdf_vol / self.temperature), 0.0, 0.9999)
        pred_occ = 1.0 - torch.exp(torch.log(1.0 - p_occ).sum(dim=1))
        inter = (pred_occ * gt_occ).sum(dim=1)
        union = (pred_occ + gt_occ - pred_occ * gt_occ).sum(dim=1)
        iou = (inter + 1e-6) / (torch.clamp(union, min=1.0) + 1e-6)
        l_iou = -torch.log(iou).mean()

        # L_overlap: volume deep (0.05) inside more than one active primitive.
        ind = torch.sigmoid(-(sdf_vol + self.truncation) / self.temperature)
        l_overlap = torch.relu(((exist_w > 0.5) * ind).sum(dim=1) - 1).mean()

        # L_exist (target 1[m_i > 24], detached) and L_sparse (assignment mass m_i).
        am = out["assign_matrix"]                                              # (B,Ms,N)
        exist_tgt = (am.sum(1) > self.exist_thred).float().detach()
        l_ext = nn.functional.binary_cross_entropy(out["exist"].squeeze(-1), exist_tgt)
        l_sps = ((am.sum(1) / am.shape[1] + 0.01).sqrt().mean(1).pow(2)).mean()

        loss = (self.w_sdf * l_sdf + self.w_iou * l_iou + self.w_overlap * l_overlap
                + self.w_ext * l_ext + self.w_sps * l_sps)
        logs.update(loss=loss.item(), sdf=l_sdf.item(), iou_loss=l_iou.item(), soft_iou=iou.mean().item(),
                    overlap=l_overlap.item(), exist_loss=l_ext.item(), sparsity=l_sps.item(),
                    n_prims=(out["exist"] > 0.5).float().sum(dim=(1, 2)).mean().item())

        # L_full: hard union (Eq. 4) on the complete surface; non-finite (empty union) -> 0.
        if self.w_full > 0 and "complete_points" in batch:
            l_full = full_surface_loss(batch["complete_points"], out, self.truncation)
            loss = loss + self.w_full * l_full
            logs["full_surf"] = l_full.item()
        return loss, logs


def full_surface_loss(points, out, trunc=0.05):
    """L_full = 16 E_{x in S_D} |T_0.05(d_Theta(x))| (out['scale'] already clamped to >= 0.01)."""
    d = union_sdf(points, out)
    d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    return 16 * (trunc * torch.tanh(d / trunc)).abs().mean()
