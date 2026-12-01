"""Completion-aware decoder (paper Sec. 3.3; Supp. A.6): the SuperFlex DSQ network (third_party/superflex) reading the
completion Y in the decoder frame of Eq. 2."""
import os

import torch
import torch.nn as nn
from omegaconf import OmegaConf

import asap
from asap.pvcnn_fallback import select_backend

PVCNN_BACKEND = select_backend()
from superflex.superflex import SuperFlex  # noqa: E402

DEFAULT_MODEL_CFG = os.path.join(asap.ROOT, "configs", "model.yaml")


class ASAPDecoder(nn.Module):
    """PVCNN encoder + 16 slots (dim 128) + one shared decoder layer applied 3x + DSQ head H.
    forward(Y_D (B,4096,3)) -> dict with the DSQ parameters of Eq. 3, 'exist' (B,16,1) and the soft
    slot assignment 'assign_matrix' (B,4096,16) used by the training losses."""

    def __init__(self, model_cfg=DEFAULT_MODEL_CFG):
        super().__init__()
        cfg = OmegaConf.load(model_cfg).superflex
        self.net = SuperFlex(cfg)

    def forward(self, x):
        return self.net(x)

    def slot_features(self, x):
        """Final slot features q (B,16,128) of the last decoder application (the variables of OTR)."""
        feats = self.net.point_encoder(x)
        queries, _ = self.net.layers(self.net.init_queries, feats)
        return queries[-1][:, :-1]

    def heads(self, q):
        """Head H: slot features -> DSQ parameters and existence."""
        return self.net.heads(q)


def load_state(path):
    """Weights of a checkpoint: a plain state_dict (the released file) or a training checkpoint
    {'model_state_dict': ...} written by scripts/train_decoder.py."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("model_state_dict", state) if isinstance(state, dict) else state


def build_decoder(ckpt=None, model_cfg=DEFAULT_MODEL_CFG, device="cuda"):
    model = ASAPDecoder(model_cfg)
    if ckpt:
        model.net.load_state_dict(load_state(ckpt))
    return model.to(device).eval()
