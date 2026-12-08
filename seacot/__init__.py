"""SeaCoT package: full-graph sea recurrence block inserted into a frozen Qwen2.5 backbone.

Independent implementation. No code/data/weights reused from any other project.
"""
from .sea_block import SeaBlock
from .backbone import SeaQwen

__all__ = ["SeaBlock", "SeaQwen"]
