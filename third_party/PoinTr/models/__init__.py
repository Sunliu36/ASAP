# [ASAP supplementary] Reduced from the original models/__init__.py, which also registers TopNet, PoinTr,
# GRNet, PCN, FoldingNet and SnowFlakeNet. Only AdaPoinTr is shipped and registered here.
from .build import build_model_from_cfg
import models.AdaPoinTr
