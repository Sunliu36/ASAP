"""ASAP: amodal shape abstraction from a single partial view.

Pipeline: partial view P + camera c -> completer (sensor-augmented AdaPoinTr) -> completion Y ->
completion-aware decoder -> union of at most 16 deformable superquadrics (DSQs) -> optional
observation-constrained test-time refinement (OTR).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD_PARTY = os.path.join(ROOT, "third_party")
_SUPERFLEX = os.path.join(THIRD_PARTY, "superflex")
if _SUPERFLEX not in sys.path:
    sys.path.insert(0, _SUPERFLEX)

__version__ = "0.1.0"
