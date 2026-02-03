"""
Replay buffer implementation for self-supervised RL.

This module provides various replay buffer implementations for storing
and sampling experience data for self-supervised learning.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from collections import deque
import random


class ReplayBuffer:
    """Standard replay buffer for storing experience tuples.
    
    Args:
        capacity: Maximum number of experiences to store
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        device: Device to store tensors on
    """
    
    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        device: Optional[torch.device] = None
    ) -> None:
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or torch.device("cpu")
        
        # Storage
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        
        self.size = 0
        self.ptr = 0
        
    def add(
        self,
        state: np.ndarray,
        action: Union[int, np.ndarray],
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """Add experience to buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        # Convert action to array if needed
        if isinstance(action, int):
            action_array = np.zeros(self.action_dim)
            action_array[action] = 1.0
        else:
            action_array = action
            
        self.states[self.ptr] = state
        self.actions[self.ptr] = action_array
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Dictionary containing batched experiences
        """
        indices = np.random.choice(self.size, batch_size, replace=False)
        
        return {
            'states': torch.FloatTensor(self.states[indices]).to(self.device),
            'actions': torch.FloatTensor(self.actions[indices]).to(self.device),
            'rewards': torch.FloatTensor(self.rewards[indices]).to(self.device),
            'next_states': torch.FloatTensor(self.next_states[indices]).to(self.device),
            'dones': torch.BoolTensor(self.dones[indices]).to(self.device)
        }
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size


class PrioritizedReplayBuffer:
    """Prioritized replay buffer with importance sampling.
    
    Args:
        capacity: Maximum number of experiences to store
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        alpha: Prioritization exponent
        beta: Importance sampling exponent
        device: Device to store tensors on
    """
    
    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        device: Optional[torch.device] = None
    ) -> None:
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.alpha = alpha
        self.beta = beta
        self.device = device or torch.device("cpu")
        
        # Storage
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        
        # Priorities
        self.priorities = np.zeros(capacity, dtype=np.float32)
        
        self.size = 0
        self.ptr = 0
        
    def add(
        self,
        state: np.ndarray,
        action: Union[int, np.ndarray],
        reward: float,
        next_state: np.ndarray,
        done: bool,
        priority: Optional[float] = None
    ) -> None:
        """Add experience to buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
            priority: Optional priority value
        """
        # Convert action to array if needed
        if isinstance(action, int):
            action_array = np.zeros(self.action_dim)
            action_array[action] = 1.0
        else:
            action_array = action
            
        self.states[self.ptr] = state
        self.actions[self.ptr] = action_array
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        # Set priority
        if priority is None:
            priority = 1.0
        self.priorities[self.ptr] = priority
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size: int) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray]:
        """Sample batch of experiences with importance weights.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (batched_experiences, indices, importance_weights)
        """
        if self.size == 0:
            raise ValueError("Buffer is empty")
            
        # Compute sampling probabilities
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(self.size, batch_size, p=probs)
        
        # Compute importance weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        return {
            'states': torch.FloatTensor(self.states[indices]).to(self.device),
            'actions': torch.FloatTensor(self.actions[indices]).to(self.device),
            'rewards': torch.FloatTensor(self.rewards[indices]).to(self.device),
            'next_states': torch.FloatTensor(self.next_states[indices]).to(self.device),
            'dones': torch.BoolTensor(self.dones[indices]).to(self.device)
        }, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update priorities for given indices.
        
        Args:
            indices: Indices to update
            priorities: New priority values
        """
        self.priorities[indices] = priorities
        
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size


class EpisodicReplayBuffer:
    """Episodic replay buffer for storing complete episodes.
    
    Args:
        capacity: Maximum number of episodes to store
        max_episode_length: Maximum length of episodes
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        device: Device to store tensors on
    """
    
    def __init__(
        self,
        capacity: int,
        max_episode_length: int,
        state_dim: int,
        action_dim: int,
        device: Optional[torch.device] = None
    ) -> None:
        self.capacity = capacity
        self.max_episode_length = max_episode_length
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or torch.device("cpu")
        
        # Storage for episodes
        self.episodes = deque(maxlen=capacity)
        
    def add_episode(
        self,
        states: List[np.ndarray],
        actions: List[Union[int, np.ndarray]],
        rewards: List[float],
        next_states: List[np.ndarray],
        dones: List[bool]
    ) -> None:
        """Add complete episode to buffer.
        
        Args:
            states: List of states in episode
            actions: List of actions in episode
            rewards: List of rewards in episode
            next_states: List of next states in episode
            dones: List of done flags in episode
        """
        episode = {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'next_states': np.array(next_states),
            'dones': np.array(dones),
            'length': len(states)
        }
        
        self.episodes.append(episode)
        
    def sample_episode(self) -> Dict[str, torch.Tensor]:
        """Sample a random episode.
        
        Returns:
            Dictionary containing episode data
        """
        if len(self.episodes) == 0:
            raise ValueError("No episodes in buffer")
            
        episode = random.choice(self.episodes)
        
        return {
            'states': torch.FloatTensor(episode['states']).to(self.device),
            'actions': torch.FloatTensor(episode['actions']).to(self.device),
            'rewards': torch.FloatTensor(episode['rewards']).to(self.device),
            'next_states': torch.FloatTensor(episode['next_states']).to(self.device),
            'dones': torch.BoolTensor(episode['dones']).to(self.device),
            'length': episode['length']
        }
    
    def sample_transitions(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample random transitions from all episodes.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Dictionary containing batched transitions
        """
        if len(self.episodes) == 0:
            raise ValueError("No episodes in buffer")
            
        all_states = []
        all_actions = []
        all_rewards = []
        all_next_states = []
        all_dones = []
        
        for episode in self.episodes:
            all_states.extend(episode['states'])
            all_actions.extend(episode['actions'])
            all_rewards.extend(episode['rewards'])
            all_next_states.extend(episode['next_states'])
            all_dones.extend(episode['dones'])
        
        # Sample random indices
        total_transitions = len(all_states)
        indices = np.random.choice(total_transitions, batch_size, replace=True)
        
        return {
            'states': torch.FloatTensor(np.array(all_states)[indices]).to(self.device),
            'actions': torch.FloatTensor(np.array(all_actions)[indices]).to(self.device),
            'rewards': torch.FloatTensor(np.array(all_rewards)[indices]).to(self.device),
            'next_states': torch.FloatTensor(np.array(all_next_states)[indices]).to(self.device),
            'dones': torch.BoolTensor(np.array(all_dones)[indices]).to(self.device)
        }
    
    def __len__(self) -> int:
        """Return number of episodes in buffer."""
        return len(self.episodes)
    
    def total_transitions(self) -> int:
        """Return total number of transitions across all episodes."""
        return sum(episode['length'] for episode in self.episodes)
