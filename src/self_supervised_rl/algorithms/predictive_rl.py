"""
Predictive RL algorithm implementation.

This module implements predictive reinforcement learning algorithms that learn
environment dynamics through self-supervised prediction tasks.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from ..models.predictors import PredictiveModel, DynamicsModel, UncertaintyAwarePredictor


class PredictiveRLAgent:
    """Predictive RL agent using self-supervised learning.
    
    This agent learns environment dynamics by predicting next states given
    current states and actions, using this learned model for planning and control.
    
    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        hidden_dim: Hidden layer dimension
        learning_rate: Learning rate for optimizer
        device: Device to run on
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize predictive model
        self.predictive_model = PredictiveModel(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        ).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.predictive_model.parameters(), lr=learning_rate)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
    def train_step(self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor) -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            states: Current states
            actions: Actions taken
            next_states: Next states
            
        Returns:
            Dictionary of training metrics
        """
        self.predictive_model.train()
        self.optimizer.zero_grad()
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_states = next_states.to(self.device)
        
        # Predict next states
        predicted_next_states = self.predictive_model(states, actions)
        
        # Compute loss
        loss = self.criterion(predicted_next_states, next_states)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return {
            "prediction_loss": loss.item(),
            "mse_error": torch.mean((predicted_next_states - next_states) ** 2).item()
        }
    
    def predict_next_state(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next state given current state and action.
        
        Args:
            state: Current state tensor
            action: Action tensor
            
        Returns:
            Predicted next state tensor
        """
        self.predictive_model.eval()
        with torch.no_grad():
            state = state.to(self.device)
            action = action.to(self.device)
            return self.predictive_model(state, action)
    
    def plan_action(self, state: torch.Tensor, horizon: int = 5) -> torch.Tensor:
        """Plan action sequence using learned dynamics model.
        
        Args:
            state: Current state tensor
            horizon: Planning horizon
            
        Returns:
            Planned action sequence
        """
        self.predictive_model.eval()
        
        # Simple random shooting for action planning
        batch_size = state.shape[0]
        best_reward = float('-inf')
        best_actions = None
        
        # Sample multiple action sequences
        for _ in range(100):  # Number of action sequences to sample
            actions = torch.randn(batch_size, horizon, self.action_dim).to(self.device)
            current_state = state
            
            total_reward = 0
            for t in range(horizon):
                action = actions[:, t, :]
                next_state = self.predict_next_state(current_state, action)
                
                # Simple reward based on state change magnitude
                reward = -torch.norm(next_state - current_state, dim=1).mean()
                total_reward += reward.item()
                
                current_state = next_state
            
            if total_reward > best_reward:
                best_reward = total_reward
                best_actions = actions
        
        return best_actions[:, 0, :] if best_actions is not None else torch.randn(batch_size, self.action_dim).to(self.device)


class ModelBasedRLAgent:
    """Model-based RL agent with learned dynamics and reward models.
    
    This agent learns both environment dynamics and reward functions,
    enabling model-based planning and control.
    
    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        hidden_dim: Hidden layer dimension
        learning_rate: Learning rate for optimizer
        device: Device to run on
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize dynamics model
        self.dynamics_model = DynamicsModel(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        ).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.dynamics_model.parameters(), lr=learning_rate)
        
        # Loss functions
        self.state_criterion = nn.MSELoss()
        self.reward_criterion = nn.MSELoss()
        
    def train_step(self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor, rewards: torch.Tensor) -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            states: Current states
            actions: Actions taken
            next_states: Next states
            rewards: Rewards received
            
        Returns:
            Dictionary of training metrics
        """
        self.dynamics_model.train()
        self.optimizer.zero_grad()
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_states = next_states.to(self.device)
        rewards = rewards.to(self.device)
        
        # Predict next states and rewards
        predicted_next_states, predicted_rewards = self.dynamics_model(states, actions)
        
        # Compute losses
        state_loss = self.state_criterion(predicted_next_states, next_states)
        reward_loss = self.reward_criterion(predicted_rewards.squeeze(), rewards)
        
        # Total loss
        total_loss = state_loss + reward_loss
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        
        return {
            "total_loss": total_loss.item(),
            "state_loss": state_loss.item(),
            "reward_loss": reward_loss.item(),
            "state_mse": torch.mean((predicted_next_states - next_states) ** 2).item(),
            "reward_mse": torch.mean((predicted_rewards.squeeze() - rewards) ** 2).item()
        }
    
    def predict_transition(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict next state and reward.
        
        Args:
            state: Current state tensor
            action: Action tensor
            
        Returns:
            Tuple of (predicted_next_state, predicted_reward)
        """
        self.dynamics_model.eval()
        with torch.no_grad():
            state = state.to(self.device)
            action = action.to(self.device)
            return self.dynamics_model(state, action)
    
    def model_rollout(self, initial_state: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Perform model rollout for given action sequence.
        
        Args:
            initial_state: Initial state tensor
            actions: Action sequence tensor
            
        Returns:
            Tuple of (predicted_states, predicted_rewards)
        """
        self.dynamics_model.eval()
        
        batch_size = initial_state.shape[0]
        horizon = actions.shape[1]
        
        states = [initial_state]
        rewards = []
        current_state = initial_state
        
        with torch.no_grad():
            for t in range(horizon):
                action = actions[:, t, :]
                next_state, reward = self.predict_transition(current_state, action)
                
                states.append(next_state)
                rewards.append(reward)
                current_state = next_state
        
        predicted_states = torch.stack(states[1:], dim=1)  # Exclude initial state
        predicted_rewards = torch.stack(rewards, dim=1)
        
        return predicted_states, predicted_rewards


class UncertaintyAwareRLAgent:
    """Uncertainty-aware RL agent with ensemble methods.
    
    This agent uses ensemble methods to provide uncertainty estimates
    for predictions, enabling risk-aware planning and exploration.
    
    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        hidden_dim: Hidden layer dimension
        num_models: Number of models in ensemble
        learning_rate: Learning rate for optimizer
        device: Device to run on
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_models: int = 5,
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_models = num_models
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize uncertainty-aware predictor
        self.predictor = UncertaintyAwarePredictor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_models=num_models
        ).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.predictor.parameters(), lr=learning_rate)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
    def train_step(self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor) -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            states: Current states
            actions: Actions taken
            next_states: Next states
            
        Returns:
            Dictionary of training metrics
        """
        self.predictor.train()
        self.optimizer.zero_grad()
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_states = next_states.to(self.device)
        
        # Get predictions with uncertainty
        mean_pred, uncertainty = self.predictor(states, actions)
        
        # Compute loss (only on mean prediction)
        loss = self.criterion(mean_pred, next_states)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return {
            "prediction_loss": loss.item(),
            "mean_uncertainty": torch.mean(uncertainty).item(),
            "max_uncertainty": torch.max(uncertainty).item(),
            "mse_error": torch.mean((mean_pred - next_states) ** 2).item()
        }
    
    def predict_with_uncertainty(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict next state with uncertainty estimate.
        
        Args:
            state: Current state tensor
            action: Action tensor
            
        Returns:
            Tuple of (predicted_next_state, uncertainty_estimate)
        """
        self.predictor.eval()
        with torch.no_grad():
            state = state.to(self.device)
            action = action.to(self.device)
            return self.predictor(state, action)
    
    def uncertainty_based_exploration(self, state: torch.Tensor, action_candidates: torch.Tensor) -> torch.Tensor:
        """Select action based on uncertainty for exploration.
        
        Args:
            state: Current state tensor
            action_candidates: Candidate actions
            
        Returns:
            Selected action with highest uncertainty
        """
        self.predictor.eval()
        
        best_action = None
        max_uncertainty = 0
        
        with torch.no_grad():
            for action in action_candidates:
                _, uncertainty = self.predict_with_uncertainty(state, action.unsqueeze(0))
                avg_uncertainty = torch.mean(uncertainty).item()
                
                if avg_uncertainty > max_uncertainty:
                    max_uncertainty = avg_uncertainty
                    best_action = action
        
        return best_action if best_action is not None else action_candidates[0]
