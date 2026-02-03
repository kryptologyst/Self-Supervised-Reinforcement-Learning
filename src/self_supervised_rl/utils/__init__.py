"""
Utility functions and classes for self-supervised RL.

This module provides various utility functions including device management,
seeding, logging, and other helper functions used throughout the package.
"""

import random
import numpy as np
import torch
import os
from typing import Optional, Dict, Any, List
import logging
import json
from pathlib import Path


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU).
    
    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss value
        filepath: Path to save checkpoint
        metadata: Optional metadata to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metadata': metadata or {}
    }
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    torch.save(checkpoint, filepath)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    filepath: str
) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        filepath: Path to checkpoint file
        
    Returns:
        Dictionary containing checkpoint information
    """
    checkpoint = torch.load(filepath, map_location=get_device())
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


class Logger:
    """Simple logger for training metrics."""
    
    def __init__(self, log_dir: str, name: str = "training"):
        """Initialize logger.
        
        Args:
            log_dir: Directory to save logs
            name: Logger name
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_dir / f"{name}.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(name)
        
        # Metrics storage
        self.metrics = {}
        
    def log(self, message: str) -> None:
        """Log a message.
        
        Args:
            message: Message to log
        """
        self.logger.info(message)
        
    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        """Log training metrics.
        
        Args:
            metrics: Dictionary of metrics
            step: Training step
        """
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append((step, value))
            
        # Log to console
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.log(f"Step {step} | {metrics_str}")
        
    def save_metrics(self, filename: str = "metrics.json") -> None:
        """Save metrics to file.
        
        Args:
            filename: Name of metrics file
        """
        with open(self.log_dir / filename, 'w') as f:
            json.dump(self.metrics, f, indent=2)
            
    def get_metric_history(self, metric_name: str) -> List[tuple]:
        """Get history of a specific metric.
        
        Args:
            metric_name: Name of metric
            
        Returns:
            List of (step, value) tuples
        """
        return self.metrics.get(metric_name, [])


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, restore_best_weights: bool = True):
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: torch.nn.Module) -> bool:
        """Check if training should stop.
        
        Args:
            val_loss: Validation loss
            model: Model to potentially restore
            
        Returns:
            True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
            return True
            
        return False


def normalize_observations(observations: np.ndarray, running_stats: Optional[Dict] = None) -> tuple:
    """Normalize observations using running statistics.
    
    Args:
        observations: Array of observations
        running_stats: Optional running statistics
        
    Returns:
        Tuple of (normalized_observations, updated_stats)
    """
    if running_stats is None:
        running_stats = {
            'mean': np.zeros(observations.shape[1:]),
            'var': np.ones(observations.shape[1:]),
            'count': 0
        }
    
    # Update running statistics
    batch_mean = np.mean(observations, axis=0)
    batch_var = np.var(observations, axis=0)
    batch_count = observations.shape[0]
    
    # Update running mean and variance
    delta = batch_mean - running_stats['mean']
    total_count = running_stats['count'] + batch_count
    
    running_stats['mean'] += delta * batch_count / total_count
    running_stats['var'] = (
        (running_stats['count'] * running_stats['var'] + 
         batch_count * batch_var + 
         running_stats['count'] * batch_count * delta**2 / total_count) / total_count
    )
    running_stats['count'] = total_count
    
    # Normalize observations
    normalized = (observations - running_stats['mean']) / np.sqrt(running_stats['var'] + 1e-8)
    
    return normalized, running_stats


def create_experiment_dir(base_dir: str, experiment_name: str) -> Path:
    """Create experiment directory with timestamp.
    
    Args:
        base_dir: Base directory for experiments
        experiment_name: Name of experiment
        
    Returns:
        Path to experiment directory
    """
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(base_dir) / f"{experiment_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    return exp_dir


def compute_confidence_interval(data: List[float], confidence: float = 0.95) -> tuple:
    """Compute confidence interval for data.
    
    Args:
        data: List of values
        confidence: Confidence level (0.95 for 95% CI)
        
    Returns:
        Tuple of (mean, lower_bound, upper_bound)
    """
    data = np.array(data)
    n = len(data)
    mean = np.mean(data)
    std_err = np.std(data) / np.sqrt(n)
    
    # Use t-distribution for small samples
    if n < 30:
        from scipy import stats
        t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
    else:
        # Use normal distribution for large samples
        t_val = 1.96  # 95% confidence
    
    margin_error = t_val * std_err
    
    return mean, mean - margin_error, mean + margin_error


class SafetyGuard:
    """Safety guard for RL experiments.
    
    This class provides safety checks and limits for RL experiments,
    particularly important for real-world applications.
    """
    
    def __init__(
        self,
        max_episodes: int = 10000,
        max_steps_per_episode: int = 1000,
        max_wall_clock_time: float = 3600.0,  # 1 hour
        safety_threshold: float = 1.0
    ):
        """Initialize safety guard.
        
        Args:
            max_episodes: Maximum number of episodes
            max_steps_per_episode: Maximum steps per episode
            max_wall_clock_time: Maximum wall clock time in seconds
            safety_threshold: Safety threshold for actions
        """
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.max_wall_clock_time = max_wall_clock_time
        self.safety_threshold = safety_threshold
        
        self.start_time = None
        self.episode_count = 0
        self.total_steps = 0
        
    def start_experiment(self) -> None:
        """Start timing the experiment."""
        import time
        self.start_time = time.time()
        
    def check_episode_limit(self) -> bool:
        """Check if episode limit is reached.
        
        Returns:
            True if episode limit is reached
        """
        return self.episode_count >= self.max_episodes
        
    def check_step_limit(self, steps: int) -> bool:
        """Check if step limit is reached.
        
        Args:
            steps: Current episode steps
            
        Returns:
            True if step limit is reached
        """
        return steps >= self.max_steps_per_episode
        
    def check_time_limit(self) -> bool:
        """Check if time limit is reached.
        
        Returns:
            True if time limit is reached
        """
        if self.start_time is None:
            return False
            
        import time
        elapsed_time = time.time() - self.start_time
        return elapsed_time >= self.max_wall_clock_time
        
    def check_safety(self, action: np.ndarray) -> bool:
        """Check if action is safe.
        
        Args:
            action: Action to check
            
        Returns:
            True if action is safe
        """
        return np.all(np.abs(action) <= self.safety_threshold)
        
    def increment_episode(self) -> None:
        """Increment episode counter."""
        self.episode_count += 1
        
    def add_steps(self, steps: int) -> None:
        """Add steps to total counter.
        
        Args:
            steps: Number of steps to add
        """
        self.total_steps += steps
