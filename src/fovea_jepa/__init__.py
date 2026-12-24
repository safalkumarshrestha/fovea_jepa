"""Fovea-JEPA: conditional multi-view classification on frozen vision transformers."""

from .core import *  # noqa: F401,F403
from .cascade import FoveaCascade, encode_view, mirror_batch  # noqa: F401

__version__ = "1.2.0"
