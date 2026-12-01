"""Completer wrapper (paper Sec. 3.2, Eq. 1; Supp. A.4, Eqs. S4-S5).

Y = FPS_4096( s_C * C((FPS_2048(P) - t_C) / s_C) + t_C ), with C the sensor-augmented AdaPoinTr
(third_party/PoinTr, the PCN AdaPoinTr architecture) and (t_C, s_C) the completion frame of Eq. 1.
"""
import os
import sys

import torch
from easydict import EasyDict

import asap
from asap.ext_fallback import install as install_ext_fallbacks
from asap.fps import fps
from asap.frames import completion_frame

POINTR = os.path.join(asap.THIRD_PARTY, "PoinTr")
N_IN, N_OUT = 2048, 4096

# The `model` block of third_party/PoinTr/cfgs/PCN_models/AdaPoinTr.yaml (unchanged).
ADAPOINTR_PCN = EasyDict({
    "NAME": "AdaPoinTr", "num_query": 512, "num_points": 16384, "center_num": [512, 256],
    "global_feature_dim": 1024, "encoder_type": "graph", "decoder_type": "fc",
    "encoder_config": {"embed_dim": 384, "depth": 6, "num_heads": 6, "k": 8, "n_group": 2, "mlp_ratio": 2.,
                       "block_style_list": ["attn-graph", "attn", "attn", "attn", "attn", "attn"],
                       "combine_style": "concat"},
    "decoder_config": {"embed_dim": 384, "depth": 8, "num_heads": 6, "k": 8, "n_group": 2, "mlp_ratio": 2.,
                       "self_attn_block_style_list": ["attn-graph"] + ["attn"] * 7,
                       "self_attn_combine_style": "concat",
                       "cross_attn_block_style_list": ["attn-graph"] + ["attn"] * 7,
                       "cross_attn_combine_style": "concat"},
})


def build_adapointr():
    """The AdaPoinTr network (random weights)."""
    install_ext_fallbacks()
    if POINTR not in sys.path:
        sys.path.insert(0, POINTR)
    from models.AdaPoinTr import AdaPoinTr
    return AdaPoinTr(EasyDict(ADAPOINTR_PCN))


def load_adapointr_weights(model, path):
    """Accepts a plain state_dict (released file), a training checkpoint {'base_model': ...} written by
    scripts/train_completer.py, or the official PoinTr release format {'base_model'/'model': ...}."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("base_model", "model"):
        if isinstance(state, dict) and k in state and isinstance(state[k], dict):
            state = state[k]
            break
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v.float() for k, v in state.items()}
    model.load_state_dict(state)
    return model


def build_completer(ckpt, device="cuda"):
    return load_adapointr_weights(build_adapointr(), ckpt).to(device).eval()


@torch.no_grad()
def complete(model, partial, camera, n_out=N_OUT):
    """partial (B, N, 3) and camera (B, 3) in the input frame -> completion Y (B, n_out, 3), same frame."""
    x = fps(partial.float(), N_IN)
    t, s = completion_frame(x, camera.float())
    y = model(((x - t) / s).contiguous())[-1]
    return fps(y * s + t, n_out)
