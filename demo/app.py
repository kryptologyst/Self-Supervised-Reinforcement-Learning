"""
Interactive demo for self-supervised reinforcement learning.

This Streamlit app provides an interactive interface for exploring
self-supervised RL algorithms and visualizing their performance.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import gymnasium as gym
from pathlib import Path
import sys
import json
import time

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from self_supervised_rl.algorithms import CURLAgent, ContrastiveRLAgent, PredictiveRLAgent
from self_supervised_rl.utils import set_seed, get_device
from self_supervised_rl.buffers import ReplayBuffer


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Self-Supervised RL Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Self-Supervised Reinforcement Learning Demo")
    st.markdown("""
    This demo showcases various self-supervised RL algorithms including:
    - **Predictive RL**: Learning environment dynamics through state prediction
    - **Contrastive RL**: Learning representations through contrastive learning
    - **CURL**: Contrastive Unsupervised Representations for RL
    
    **⚠️ WARNING**: This is for research and educational purposes only. 
    Not for production control of real-world systems.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Algorithm selection
    algorithm = st.sidebar.selectbox(
        "Algorithm",
        ["predictive", "contrastive", "curl"],
        help="Select the self-supervised RL algorithm to use"
    )
    
    # Environment selection
    env_name = st.sidebar.selectbox(
        "Environment",
        ["CartPole-v1", "MountainCar-v0", "Acrobot-v1"],
        help="Select the environment to train on"
    )
    
    # Training parameters
    st.sidebar.subheader("Training Parameters")
    max_episodes = st.sidebar.slider("Max Episodes", 100, 2000, 1000)
    learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001)
    batch_size = st.sidebar.slider("Batch Size", 16, 128, 64)
    hidden_dim = st.sidebar.slider("Hidden Dimension", 64, 512, 256)
    
    # Model parameters
    st.sidebar.subheader("Model Parameters")
    representation_dim = st.sidebar.slider("Representation Dimension", 32, 256, 128)
    temperature = st.sidebar.slider("Temperature (Contrastive)", 0.01, 1.0, 0.1, 0.01)
    
    # Training controls
    st.sidebar.subheader("Training Controls")
    if st.sidebar.button("🚀 Start Training", type="primary"):
        train_agent(algorithm, env_name, max_episodes, learning_rate, 
                   batch_size, hidden_dim, representation_dim, temperature)
    
    if st.sidebar.button("📊 Load Results"):
        load_and_display_results()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Training Progress")
        
        # Placeholder for training plots
        if 'training_data' not in st.session_state:
            st.session_state.training_data = None
            
        if st.session_state.training_data is not None:
            plot_training_progress()
        else:
            st.info("Click 'Start Training' to begin training and see progress here.")
    
    with col2:
        st.header("Algorithm Info")
        display_algorithm_info(algorithm)
        
        st.header("Environment Info")
        display_environment_info(env_name)
    
    # Bottom section for detailed analysis
    if st.session_state.training_data is not None:
        st.header("Detailed Analysis")
        
        tab1, tab2, tab3 = st.tabs(["Loss Curves", "Performance Metrics", "Model Analysis"])
        
        with tab1:
            plot_loss_curves()
            
        with tab2:
            plot_performance_metrics()
            
        with tab3:
            analyze_model_performance()


def train_agent(algorithm, env_name, max_episodes, learning_rate, batch_size, 
                hidden_dim, representation_dim, temperature):
    """Train the selected agent."""
    
    # Set up progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Initialize environment
    env = gym.make(env_name)
    set_seed(42)
    
    # Create agent
    device = get_device()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
    
    if algorithm == "predictive":
        agent = PredictiveRLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            device=device
        )
    elif algorithm == "contrastive":
        agent = ContrastiveRLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            representation_dim=representation_dim,
            learning_rate=learning_rate,
            device=device
        )
    elif algorithm == "curl":
        agent = CURLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            representation_dim=representation_dim,
            temperature=temperature,
            learning_rate=learning_rate,
            device=device
        )
    
    # Create replay buffer
    buffer = ReplayBuffer(
        capacity=100000,
        state_dim=state_dim,
        action_dim=action_dim,
        device=device
    )
    
    # Training data storage
    training_data = {
        'episodes': [],
        'rewards': [],
        'losses': [],
        'episode_lengths': [],
        'algorithm': algorithm,
        'env_name': env_name
    }
    
    # Training loop
    for episode in range(max_episodes):
        # Update progress
        progress = episode / max_episodes
        progress_bar.progress(progress)
        status_text.text(f"Episode {episode + 1}/{max_episodes}")
        
        # Train episode
        episode_reward, episode_loss, episode_length = train_single_episode(
            agent, env, buffer, batch_size, algorithm
        )
        
        # Store data
        training_data['episodes'].append(episode)
        training_data['rewards'].append(episode_reward)
        training_data['losses'].append(episode_loss)
        training_data['episode_lengths'].append(episode_length)
        
        # Update display every 50 episodes
        if episode % 50 == 0:
            plot_training_progress(training_data)
    
    # Store final results
    st.session_state.training_data = training_data
    
    # Final status
    progress_bar.progress(1.0)
    status_text.text("Training completed!")
    
    env.close()


def train_single_episode(agent, env, buffer, batch_size, algorithm):
    """Train for a single episode."""
    state, _ = env.reset()
    done = False
    episode_reward = 0
    episode_loss = 0
    episode_length = 0
    
    states = []
    actions = []
    next_states = []
    rewards = []
    
    while not done and episode_length < 500:
        # Random action for data collection
        action = env.action_space.sample()
        
        # Take step
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Store experience
        states.append(state)
        actions.append(action)
        next_states.append(next_state)
        rewards.append(reward)
        
        # Add to buffer
        buffer.add(state, action, reward, next_state, done)
        
        state = next_state
        episode_reward += reward
        episode_length += 1
        
        # Train if buffer has enough samples
        if len(buffer) >= batch_size and episode_length % 4 == 0:
            batch = buffer.sample(batch_size)
            
            if algorithm == "predictive":
                loss_dict = agent.train_step(
                    batch['states'], 
                    batch['actions'], 
                    batch['next_states']
                )
            elif algorithm in ["contrastive", "curl"]:
                loss_dict = agent.train_step(
                    batch['states'],
                    batch['actions'], 
                    batch['next_states'],
                    batch['rewards']
                )
            
            episode_loss += loss_dict.get('total_loss', loss_dict.get('prediction_loss', 0))
    
    return episode_reward, episode_loss / max(episode_length // 4, 1), episode_length


def plot_training_progress(data=None):
    """Plot training progress."""
    if data is None:
        data = st.session_state.training_data
    
    if data is None:
        return
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Episode Rewards', 'Training Loss', 'Episode Length', 'Reward Moving Average'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Episode rewards
    fig.add_trace(
        go.Scatter(x=data['episodes'], y=data['rewards'], 
                  mode='lines', name='Reward', line=dict(color='blue')),
        row=1, col=1
    )
    
    # Training loss
    fig.add_trace(
        go.Scatter(x=data['episodes'], y=data['losses'], 
                  mode='lines', name='Loss', line=dict(color='red')),
        row=1, col=2
    )
    
    # Episode length
    fig.add_trace(
        go.Scatter(x=data['episodes'], y=data['episode_lengths'], 
                  mode='lines', name='Length', line=dict(color='green')),
        row=2, col=1
    )
    
    # Moving average
    window = 50
    if len(data['rewards']) >= window:
        moving_avg = pd.Series(data['rewards']).rolling(window=window).mean()
        fig.add_trace(
            go.Scatter(x=data['episodes'], y=moving_avg, 
                      mode='lines', name=f'Moving Avg ({window})', line=dict(color='orange')),
            row=2, col=2
        )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def plot_loss_curves():
    """Plot detailed loss curves."""
    data = st.session_state.training_data
    if data is None:
        return
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data['episodes'], 
        y=data['losses'],
        mode='lines',
        name='Training Loss',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title="Training Loss Over Time",
        xaxis_title="Episode",
        yaxis_title="Loss",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)


def plot_performance_metrics():
    """Plot performance metrics."""
    data = st.session_state.training_data
    if data is None:
        return
    
    # Calculate metrics
    rewards = np.array(data['rewards'])
    lengths = np.array(data['episode_lengths'])
    
    # Create metrics dataframe
    metrics_df = pd.DataFrame({
        'Episode': data['episodes'],
        'Reward': rewards,
        'Length': lengths,
        'Reward_MA_10': pd.Series(rewards).rolling(10).mean(),
        'Reward_MA_50': pd.Series(rewards).rolling(50).mean(),
        'Length_MA_10': pd.Series(lengths).rolling(10).mean(),
        'Length_MA_50': pd.Series(lengths).rolling(50).mean()
    })
    
    # Display summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Final Reward", f"{rewards[-1]:.2f}")
    with col2:
        st.metric("Max Reward", f"{np.max(rewards):.2f}")
    with col3:
        st.metric("Avg Length", f"{np.mean(lengths):.2f}")
    with col4:
        st.metric("Max Length", f"{np.max(lengths):.2f}")
    
    # Plot metrics
    fig = px.line(metrics_df, x='Episode', y=['Reward', 'Reward_MA_50'], 
                  title="Reward Performance")
    st.plotly_chart(fig, use_container_width=True)


def analyze_model_performance():
    """Analyze model performance."""
    data = st.session_state.training_data
    if data is None:
        return
    
    st.subheader("Performance Analysis")
    
    # Calculate improvement metrics
    rewards = np.array(data['rewards'])
    early_rewards = np.mean(rewards[:100])
    late_rewards = np.mean(rewards[-100:])
    improvement = late_rewards - early_rewards
    
    st.metric("Early Performance (Episodes 1-100)", f"{early_rewards:.2f}")
    st.metric("Late Performance (Last 100 Episodes)", f"{late_rewards:.2f}")
    st.metric("Improvement", f"{improvement:.2f}")
    
    # Learning curve analysis
    st.subheader("Learning Curve Analysis")
    
    # Calculate learning rate (improvement per episode)
    window = 100
    if len(rewards) >= window:
        learning_rates = []
        for i in range(window, len(rewards)):
            early_avg = np.mean(rewards[i-window:i-window//2])
            late_avg = np.mean(rewards[i-window//2:i])
            learning_rate = late_avg - early_avg
            learning_rates.append(learning_rate)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(window, len(rewards))),
            y=learning_rates,
            mode='lines',
            name='Learning Rate',
            line=dict(color='purple')
        ))
        
        fig.update_layout(
            title="Learning Rate Over Time",
            xaxis_title="Episode",
            yaxis_title="Learning Rate (Reward Improvement)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)


def display_algorithm_info(algorithm):
    """Display information about the selected algorithm."""
    info = {
        "predictive": {
            "name": "Predictive RL",
            "description": "Learns environment dynamics by predicting next states given current states and actions.",
            "key_features": ["State prediction", "Dynamics learning", "Model-based planning"],
            "use_cases": ["Environment modeling", "Planning", "Sample efficiency"]
        },
        "contrastive": {
            "name": "Contrastive RL", 
            "description": "Learns representations through contrastive learning objectives.",
            "key_features": ["Representation learning", "Contrastive objectives", "Temporal consistency"],
            "use_cases": ["Feature learning", "Sample efficiency", "Transfer learning"]
        },
        "curl": {
            "name": "CURL",
            "description": "Contrastive Unsupervised Representations for Reinforcement Learning.",
            "key_features": ["Data augmentation", "Contrastive learning", "Representation quality"],
            "use_cases": ["Visual RL", "Sample efficiency", "Representation learning"]
        }
    }
    
    alg_info = info[algorithm]
    
    st.markdown(f"**{alg_info['name']}**")
    st.markdown(alg_info['description'])
    
    st.markdown("**Key Features:**")
    for feature in alg_info['key_features']:
        st.markdown(f"• {feature}")
    
    st.markdown("**Use Cases:**")
    for use_case in alg_info['use_cases']:
        st.markdown(f"• {use_case}")


def display_environment_info(env_name):
    """Display information about the selected environment."""
    info = {
        "CartPole-v1": {
            "description": "Balance a pole on a cart by applying forces to the cart.",
            "state_space": "4D continuous (cart position, velocity, pole angle, angular velocity)",
            "action_space": "2 discrete actions (left/right force)",
            "objective": "Keep pole balanced for as long as possible (max 500 steps)"
        },
        "MountainCar-v0": {
            "description": "Drive a car up a mountain using momentum.",
            "state_space": "2D continuous (position, velocity)",
            "action_space": "3 discrete actions (left, right, no-op)",
            "objective": "Reach the goal at the top of the mountain"
        },
        "Acrobot-v1": {
            "description": "Swing up a two-link pendulum using torque on the first joint.",
            "state_space": "6D continuous (joint angles and velocities)",
            "action_space": "3 discrete actions (negative, zero, positive torque)",
            "objective": "Swing the pendulum to reach the goal height"
        }
    }
    
    env_info = info[env_name]
    
    st.markdown(f"**{env_name}**")
    st.markdown(env_info['description'])
    st.markdown(f"**State Space:** {env_info['state_space']}")
    st.markdown(f"**Action Space:** {env_info['action_space']}")
    st.markdown(f"**Objective:** {env_info['objective']}")


def load_and_display_results():
    """Load and display previously saved results."""
    st.info("This feature would load previously saved training results. Implementation depends on your specific data storage format.")


if __name__ == "__main__":
    main()
