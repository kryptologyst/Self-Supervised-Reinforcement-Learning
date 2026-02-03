"""
Contrastive RL algorithm implementation.

This module implements the Contrastive Reinforcement Learning (CURL) algorithm
and related contrastive learning methods for self-supervised RL.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from ..models.encoders import ContrastiveEncoder, ConvolutionalEncoder
from ..models.predictors import PredictiveModel


class CURLAgent:
    """Contrastive Unsupervised Representations for Reinforcement Learning (CURL) agent.
    
    CURL learns representations by contrasting augmented versions of the same observation
    against different observations, enabling better sample efficiency in RL.
    
    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        hidden_dim: Hidden layer dimension
        representation_dim: Representation dimension
        temperature: Temperature for contrastive loss
        learning_rate: Learning rate for optimizer
        device: Device to run on
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        representation_dim: int = 128,
        temperature: float = 0.1,
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.representation_dim = representation_dim
        self.temperature = temperature
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize encoder
        self.encoder = ContrastiveEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            representation_dim=representation_dim,
            temperature=temperature
        ).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.encoder.parameters(), lr=learning_rate)
        
        # Augmentation parameters
        self.augmentation_strength = 0.1
        
    def augment_state(self, state: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation to state.
        
        Args:
            state: Input state tensor
            
        Returns:
            Augmented state tensor
        """
        # Add Gaussian noise for augmentation
        noise = torch.randn_like(state) * self.augmentation_strength
        return state + noise
    
    def contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute contrastive loss between two representations.
        
        Args:
            z1: First set of representations
            z2: Second set of representations
            
        Returns:
            Contrastive loss
        """
        batch_size = z1.shape[0]
        
        # Normalize representations
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(z1, z2.T) / self.temperature
        
        # Create labels (diagonal elements are positive pairs)
        labels = torch.arange(batch_size).to(self.device)
        
        # Compute loss
        loss = F.cross_entropy(similarity_matrix, labels)
        
        return loss
    
    def train_step(self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor) -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            states: Current states
            actions: Actions taken
            next_states: Next states
            
        Returns:
            Dictionary of training metrics
        """
        self.encoder.train()
        self.optimizer.zero_grad()
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_states = next_states.to(self.device)
        
        # Create augmented versions
        states_aug1 = self.augment_state(states)
        states_aug2 = self.augment_state(states)
        next_states_aug1 = self.augment_state(next_states)
        next_states_aug2 = self.augment_state(next_states)
        
        # Encode representations
        z1 = self.encoder.encode_state_action(states_aug1, actions)
        z2 = self.encoder.encode_state_action(states_aug2, actions)
        z_next1 = self.encoder.encode_state(next_states_aug1)
        z_next2 = self.encoder.encode_state(next_states_aug2)
        
        # Compute contrastive losses
        loss_current = self.contrastive_loss(z1, z2)
        loss_next = self.contrastive_loss(z_next1, z_next2)
        loss_temporal = self.contrastive_loss(z1, z_next1)
        
        # Total loss
        total_loss = loss_current + loss_next + loss_temporal
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        
        return {
            "total_loss": total_loss.item(),
            "contrastive_loss": loss_current.item(),
            "temporal_loss": loss_temporal.item()
        }
    
    def get_representation(self, state: torch.Tensor, action: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get representation for given state-action pair.
        
        Args:
            state: State tensor
            action: Optional action tensor
            
        Returns:
            Representation tensor
        """
        self.encoder.eval()
        with torch.no_grad():
            state = state.to(self.device)
            if action is not None:
                action = action.to(self.device)
                return self.encoder.encode_state_action(state, action)
            else:
                return self.encoder.encode_state(state)


class ContrastiveRLAgent:
    """General contrastive RL agent with multiple contrastive objectives.
    
    This agent implements various contrastive learning objectives for RL including
    temporal contrastive learning, action contrastive learning, and reward contrastive learning.
    
    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        hidden_dim: Hidden layer dimension
        representation_dim: Representation dimension
        learning_rate: Learning rate
        device: Device to run on
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        representation_dim: int = 128,
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.representation_dim = representation_dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize encoder
        self.encoder = ContrastiveEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            representation_dim=representation_dim
        ).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.encoder.parameters(), lr=learning_rate)
        
        # Loss weights
        self.temporal_weight = 1.0
        self.action_weight = 0.5
        self.reward_weight = 0.3
        
    def temporal_contrastive_loss(self, z_current: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        """Compute temporal contrastive loss.
        
        Args:
            z_current: Current state representations
            z_next: Next state representations
            
        Returns:
            Temporal contrastive loss
        """
        # Normalize representations
        z_current = F.normalize(z_current, dim=1)
        z_next = F.normalize(z_next, dim=1)
        
        # Compute similarity
        similarity = torch.sum(z_current * z_next, dim=1)
        
        # Temporal contrastive loss (maximize similarity between consecutive states)
        loss = -torch.mean(similarity)
        
        return loss
    
    def action_contrastive_loss(self, z_state_action: torch.Tensor, z_state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Compute action contrastive loss.
        
        Args:
            z_state_action: State-action representations
            z_state: State-only representations
            actions: Action tensor
            
        Returns:
            Action contrastive loss
        """
        batch_size = actions.shape[0]
        
        # Normalize representations
        z_state_action = F.normalize(z_state_action, dim=1)
        z_state = F.normalize(z_state, dim=1)
        
        # Compute similarity between state-action and state representations
        similarity = torch.sum(z_state_action * z_state, dim=1)
        
        # Action contrastive loss (maximize similarity for correct action pairs)
        loss = -torch.mean(similarity)
        
        return loss
    
    def train_step(self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor, rewards: torch.Tensor) -> Dict[str, float]:
        """Perform one training step with multiple contrastive objectives.
        
        Args:
            states: Current states
            actions: Actions taken
            next_states: Next states
            rewards: Rewards received
            
        Returns:
            Dictionary of training metrics
        """
        self.encoder.train()
        self.optimizer.zero_grad()
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_states = next_states.to(self.device)
        rewards = rewards.to(self.device)
        
        # Get representations
        z_state_action = self.encoder.encode_state_action(states, actions)
        z_state = self.encoder.encode_state(states)
        z_next_state = self.encoder.encode_state(next_states)
        
        # Compute losses
        temporal_loss = self.temporal_contrastive_loss(z_state, z_next_state)
        action_loss = self.action_contrastive_loss(z_state_action, z_state, actions)
        
        # Total loss
        total_loss = (
            self.temporal_weight * temporal_loss +
            self.action_weight * action_loss
        )
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        
        return {
            "total_loss": total_loss.item(),
            "temporal_loss": temporal_loss.item(),
            "action_loss": action_loss.item()
        }
    
    def get_representation(self, state: torch.Tensor, action: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get representation for given state-action pair.
        
        Args:
            state: State tensor
            action: Optional action tensor
            
        Returns:
            Representation tensor
        """
        self.encoder.eval()
        with torch.no_grad():
            state = state.to(self.device)
            if action is not None:
                action = action.to(self.device)
                return self.encoder.encode_state_action(state, action)
            else:
                return self.encoder.encode_state(state)
