"""
Self-supervised RL algorithms implementation.

This module contains various self-supervised reinforcement learning algorithms
including contrastive learning, predictive models, and representation learning.
"""

from .contrastive_rl import ContrastiveRLAgent
from .predictive_rl import PredictiveRLAgent
from .curl import CURLAgent
from .spr import SPRAgent

__all__ = [
    "ContrastiveRLAgent",
    "PredictiveRLAgent", 
    "CURLAgent",
    "SPRAgent",
]
