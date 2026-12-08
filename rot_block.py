"""Convenience re-export so the deliverable `rot_block.py` exists at the project root."""
from seacot.rot_block import RotationGate, rotate_planes  # noqa: F401

__all__ = ["RotationGate", "rotate_planes"]
