"""
Self-supervised Reinforcement Learning Package

This package implements self-supervised reinforcement learning algorithms including
contrastive learning, predictive models, and representation learning for RL tasks.

WARNING: This is for research and educational purposes only. Not for production control
of real-world systems.
"""

__version__ = "0.1.0"
__author__ = "RL Research Team"

from .algorithms import *
from .models import *
from .envs import *
from .utils import *

__all__ = [
    "SelfSupervisedRLAgent",
    "ContrastiveRLAgent", 
    "PredictiveModel",
    "ContrastiveEncoder",
    "ReplayBuffer",
    "SelfSupervisedTrainer",
]
