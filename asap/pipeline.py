"""End-to-end inference: P, c -> [completer] -> Y -> decoder (Eq. 2) -> primitives [-> OTR] (input frame)."""
import torch

from asap.frames import decoder_frame, denormalize, to_frame
from asap.otr import refine


def decode(decoder, completion, camera=None, observation=None, otr=None):
    """completion Y (B,4096,3) in the input frame -> primitives in the input frame. With otr (a dict of
    asap.otr.refine arguments) the slot features are refined against the observation and its camera."""
    y_d, t, s = decoder_frame(completion)
    if otr:
        if camera is None or observation is None:
            raise ValueError("OTR needs the observation and its camera")
        with torch.enable_grad():
            out = refine(decoder, y_d, to_frame(camera, t, s), obs_points=to_frame(observation, t, s), **otr)
    else:
        with torch.no_grad():
            out = decoder(y_d)
    return denormalize(out, t, s)


def run(decoder, partial, camera, completer=None, completion=None, otr=None):
    """partial (B,N,3), camera (B,3). Either a completer network or a precomputed completion is required."""
    if completion is None:
        if completer is None:
            raise ValueError("need a completer or a cached completion")
        from asap.completer import complete  # needs the AdaPoinTr requirements only here
        completion = complete(completer, partial, camera)
    return decode(decoder, completion, camera, partial, otr), completion
