"""
Unit tests for self-supervised RL package.

This module contains comprehensive unit tests for all components
of the self-supervised RL package.
"""

import pytest
import torch
import numpy as np
import gymnasium as gym
from unittest.mock import Mock, patch

from self_supervised_rl.algorithms import PredictiveRLAgent, ContrastiveRLAgent, CURLAgent
from self_supervised_rl.models.encoders import StateEncoder, ActionEncoder, ContrastiveEncoder
from self_supervised_rl.models.predictors import PredictiveModel, DynamicsModel
from self_supervised_rl.buffers import ReplayBuffer, PrioritizedReplayBuffer
from self_supervised_rl.utils import set_seed, get_device, count_parameters


class TestEncoders:
    """Test encoder implementations."""
    
    def test_state_encoder(self):
        """Test state encoder."""
        encoder = StateEncoder(input_dim=4, hidden_dim=64, output_dim=32)
        
        # Test forward pass
        state = torch.randn(10, 4)
        output = encoder(state)
        
        assert output.shape == (10, 32)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_action_encoder(self):
        """Test action encoder."""
        encoder = ActionEncoder(action_dim=2, hidden_dim=32, output_dim=16)
        
        # Test forward pass
        action = torch.randn(10, 2)
        output = encoder(action)
        
        assert output.shape == (10, 16)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_contrastive_encoder(self):
        """Test contrastive encoder."""
        encoder = ContrastiveEncoder(
            state_dim=4,
            action_dim=2,
            hidden_dim=64,
            representation_dim=32
        )
        
        # Test state encoding
        state = torch.randn(10, 4)
        state_repr = encoder.encode_state(state)
        assert state_repr.shape == (10, 32)
        
        # Test action encoding
        action = torch.randn(10, 2)
        action_repr = encoder.encode_action(action)
        assert action_repr.shape == (10, 16)
        
        # Test joint encoding
        joint_repr = encoder.encode_state_action(state, action)
        assert joint_repr.shape == (10, 32)


class TestPredictors:
    """Test predictor implementations."""
    
    def test_predictive_model(self):
        """Test predictive model."""
        model = PredictiveModel(state_dim=4, action_dim=2, hidden_dim=64)
        
        # Test forward pass
        state = torch.randn(10, 4)
        action = torch.randn(10, 2)
        output = model(state, action)
        
        assert output.shape == (10, 4)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_dynamics_model(self):
        """Test dynamics model."""
        model = DynamicsModel(state_dim=4, action_dim=2, hidden_dim=64)
        
        # Test forward pass
        state = torch.randn(10, 4)
        action = torch.randn(10, 2)
        next_state, reward = model(state, action)
        
        assert next_state.shape == (10, 4)
        assert reward.shape == (10, 1)
        assert not torch.isnan(next_state).any()
        assert not torch.isnan(reward).any()


class TestAlgorithms:
    """Test RL algorithm implementations."""
    
    def test_predictive_rl_agent(self):
        """Test predictive RL agent."""
        agent = PredictiveRLAgent(
            state_dim=4,
            action_dim=2,
            hidden_dim=64,
            learning_rate=1e-3
        )
        
        # Test training step
        states = torch.randn(32, 4)
        actions = torch.randn(32, 2)
        next_states = torch.randn(32, 4)
        
        loss_dict = agent.train_step(states, actions, next_states)
        
        assert 'prediction_loss' in loss_dict
        assert 'mse_error' in loss_dict
        assert loss_dict['prediction_loss'] >= 0
    
    def test_contrastive_rl_agent(self):
        """Test contrastive RL agent."""
        agent = ContrastiveRLAgent(
            state_dim=4,
            action_dim=2,
            hidden_dim=64,
            representation_dim=32,
            learning_rate=1e-3
        )
        
        # Test training step
        states = torch.randn(32, 4)
        actions = torch.randn(32, 2)
        next_states = torch.randn(32, 4)
        rewards = torch.randn(32)
        
        loss_dict = agent.train_step(states, actions, next_states, rewards)
        
        assert 'total_loss' in loss_dict
        assert 'temporal_loss' in loss_dict
        assert 'action_loss' in loss_dict
        assert loss_dict['total_loss'] >= 0
    
    def test_curl_agent(self):
        """Test CURL agent."""
        agent = CURLAgent(
            state_dim=4,
            action_dim=2,
            hidden_dim=64,
            representation_dim=32,
            temperature=0.1,
            learning_rate=1e-3
        )
        
        # Test training step
        states = torch.randn(32, 4)
        actions = torch.randn(32, 2)
        next_states = torch.randn(32, 4)
        
        loss_dict = agent.train_step(states, actions, next_states)
        
        assert 'total_loss' in loss_dict
        assert 'contrastive_loss' in loss_dict
        assert 'temporal_loss' in loss_dict
        assert loss_dict['total_loss'] >= 0


class TestBuffers:
    """Test replay buffer implementations."""
    
    def test_replay_buffer(self):
        """Test standard replay buffer."""
        buffer = ReplayBuffer(
            capacity=1000,
            state_dim=4,
            action_dim=2
        )
        
        # Test adding experiences
        for i in range(100):
            state = np.random.randn(4)
            action = np.random.randn(2)
            reward = np.random.randn()
            next_state = np.random.randn(4)
            done = i % 10 == 9
            
            buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == 100
        
        # Test sampling
        batch = buffer.sample(32)
        
        assert batch['states'].shape == (32, 4)
        assert batch['actions'].shape == (32, 2)
        assert batch['rewards'].shape == (32,)
        assert batch['next_states'].shape == (32, 4)
        assert batch['dones'].shape == (32,)
    
    def test_prioritized_replay_buffer(self):
        """Test prioritized replay buffer."""
        buffer = PrioritizedReplayBuffer(
            capacity=1000,
            state_dim=4,
            action_dim=2,
            alpha=0.6,
            beta=0.4
        )
        
        # Test adding experiences
        for i in range(100):
            state = np.random.randn(4)
            action = np.random.randn(2)
            reward = np.random.randn()
            next_state = np.random.randn(4)
            done = i % 10 == 9
            
            buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == 100
        
        # Test sampling with priorities
        batch, indices, weights = buffer.sample(32)
        
        assert batch['states'].shape == (32, 4)
        assert indices.shape == (32,)
        assert weights.shape == (32,)
        
        # Test priority updates
        new_priorities = np.random.rand(32)
        buffer.update_priorities(indices, new_priorities)


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test that seeds are set
        np_random = np.random.rand()
        torch_random = torch.rand(1).item()
        
        # Set seed again and check reproducibility
        set_seed(42)
        np_random2 = np.random.rand()
        torch_random2 = torch.rand(1).item()
        
        assert np_random == np_random2
        assert torch_random == torch_random2
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ['cpu', 'cuda', 'mps']
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = torch.nn.Linear(10, 5)
        param_count = count_parameters(model)
        
        # Linear layer: 10*5 + 5 = 55 parameters
        assert param_count == 55


class TestIntegration:
    """Integration tests."""
    
    def test_training_loop(self):
        """Test complete training loop."""
        # Create environment
        env = gym.make('CartPole-v1')
        
        # Create agent
        agent = PredictiveRLAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            hidden_dim=64,
            learning_rate=1e-3
        )
        
        # Create buffer
        buffer = ReplayBuffer(
            capacity=10000,
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n
        )
        
        # Collect some data
        state, _ = env.reset()
        for _ in range(100):
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            buffer.add(state, action, reward, next_state, done)
            
            if done:
                state, _ = env.reset()
            else:
                state = next_state
        
        # Train agent
        batch = buffer.sample(32)
        loss_dict = agent.train_step(
            batch['states'],
            batch['actions'],
            batch['next_states']
        )
        
        assert 'prediction_loss' in loss_dict
        assert loss_dict['prediction_loss'] >= 0
        
        env.close()
    
    def test_device_compatibility(self):
        """Test device compatibility."""
        device = get_device()
        
        # Test that models work on detected device
        encoder = StateEncoder(input_dim=4, hidden_dim=64, output_dim=32)
        encoder = encoder.to(device)
        
        state = torch.randn(10, 4).to(device)
        output = encoder(state)
        
        assert output.device == device
        assert not torch.isnan(output).any()


if __name__ == "__main__":
    pytest.main([__file__])
