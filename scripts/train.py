"""
Training script for self-supervised reinforcement learning.

This script provides a comprehensive training pipeline for various self-supervised
RL algorithms including contrastive learning and predictive models.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
import gymnasium as gym
from omegaconf import OmegaConf
import wandb
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from self_supervised_rl.algorithms import CURLAgent, ContrastiveRLAgent, PredictiveRLAgent
from self_supervised_rl.utils import set_seed, get_device, Logger, SafetyGuard, create_experiment_dir
from self_supervised_rl.buffers import ReplayBuffer


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train self-supervised RL agent")
    
    # Algorithm selection
    parser.add_argument("--algorithm", type=str, default="predictive", 
                       choices=["predictive", "contrastive", "curl"],
                       help="Self-supervised RL algorithm to use")
    
    # Environment
    parser.add_argument("--env", type=str, default="CartPole-v1",
                       help="Environment name")
    parser.add_argument("--max_episodes", type=int, default=1000,
                       help="Maximum number of episodes")
    parser.add_argument("--max_steps_per_episode", type=int, default=500,
                       help="Maximum steps per episode")
    
    # Training parameters
    parser.add_argument("--learning_rate", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size for training")
    parser.add_argument("--buffer_size", type=int, default=100000,
                       help="Replay buffer size")
    parser.add_argument("--update_frequency", type=int, default=4,
                       help="Model update frequency")
    
    # Model parameters
    parser.add_argument("--hidden_dim", type=int, default=256,
                       help="Hidden dimension")
    parser.add_argument("--representation_dim", type=int, default=128,
                       help="Representation dimension")
    
    # Experiment settings
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (auto, cpu, cuda, mps)")
    parser.add_argument("--log_dir", type=str, default="./logs",
                       help="Log directory")
    parser.add_argument("--save_dir", type=str, default="./checkpoints",
                       help="Save directory")
    parser.add_argument("--experiment_name", type=str, default="ssl_rl",
                       help="Experiment name")
    
    # Logging
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--wandb_project", type=str, default="self-supervised-rl",
                       help="W&B project name")
    
    # Safety
    parser.add_argument("--max_wall_clock_time", type=float, default=3600.0,
                       help="Maximum wall clock time in seconds")
    parser.add_argument("--safety_threshold", type=float, default=1.0,
                       help="Safety threshold for actions")
    
    return parser.parse_args()


def create_agent(args: argparse.Namespace, env: gym.Env) -> Any:
    """Create the appropriate agent based on algorithm selection.
    
    Args:
        args: Command line arguments
        env: Environment
        
    Returns:
        Initialized agent
    """
    device = get_device() if args.device == "auto" else torch.device(args.device)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
    
    if args.algorithm == "predictive":
        agent = PredictiveRLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            learning_rate=args.learning_rate,
            device=device
        )
    elif args.algorithm == "contrastive":
        agent = ContrastiveRLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            representation_dim=args.representation_dim,
            learning_rate=args.learning_rate,
            device=device
        )
    elif args.algorithm == "curl":
        agent = CURLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            representation_dim=args.representation_dim,
            learning_rate=args.learning_rate,
            device=device
        )
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")
    
    return agent


def train_episode(
    agent: Any,
    env: gym.Env,
    buffer: ReplayBuffer,
    episode: int,
    logger: Logger,
    safety_guard: SafetyGuard
) -> Dict[str, float]:
    """Train for one episode.
    
    Args:
        agent: RL agent
        env: Environment
        buffer: Replay buffer
        episode: Episode number
        logger: Logger
        safety_guard: Safety guard
        
    Returns:
        Episode metrics
    """
    state, _ = env.reset()
    done = False
    episode_reward = 0
    episode_loss = 0
    step_count = 0
    
    states = []
    actions = []
    next_states = []
    rewards = []
    
    while not done and not safety_guard.check_step_limit(step_count):
        # Select action (random for data collection)
        action = env.action_space.sample()
        
        # Check safety
        if not safety_guard.check_safety(np.array([action])):
            action = 0  # Safe default action
        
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
        
        # Update state
        state = next_state
        episode_reward += reward
        step_count += 1
        
        # Train agent if buffer has enough samples
        if len(buffer) >= args.batch_size and step_count % args.update_frequency == 0:
            batch = buffer.sample(args.batch_size)
            
            if args.algorithm == "predictive":
                loss_dict = agent.train_step(
                    batch['states'], 
                    batch['actions'], 
                    batch['next_states']
                )
            elif args.algorithm in ["contrastive", "curl"]:
                loss_dict = agent.train_step(
                    batch['states'],
                    batch['actions'], 
                    batch['next_states'],
                    batch['rewards']
                )
            
            episode_loss += loss_dict.get('total_loss', loss_dict.get('prediction_loss', 0))
    
    # Convert lists to arrays for final training step
    if len(states) > 0:
        states_array = np.array(states)
        actions_array = np.array(actions)
        next_states_array = np.array(next_states)
        rewards_array = np.array(rewards)
        
        # Final training step
        if args.algorithm == "predictive":
            final_loss = agent.train_step(
                torch.FloatTensor(states_array),
                torch.LongTensor(actions_array) if len(actions_array.shape) == 1 else torch.FloatTensor(actions_array),
                torch.FloatTensor(next_states_array)
            )
        elif args.algorithm in ["contrastive", "curl"]:
            final_loss = agent.train_step(
                torch.FloatTensor(states_array),
                torch.LongTensor(actions_array) if len(actions_array.shape) == 1 else torch.FloatTensor(actions_array),
                torch.FloatTensor(next_states_array),
                torch.FloatTensor(rewards_array)
            )
        
        episode_loss += final_loss.get('total_loss', final_loss.get('prediction_loss', 0))
    
    safety_guard.add_steps(step_count)
    
    return {
        "episode_reward": episode_reward,
        "episode_length": step_count,
        "episode_loss": episode_loss / max(step_count // args.update_frequency, 1),
        "buffer_size": len(buffer)
    }


def evaluate_agent(agent: Any, env: gym.Env, num_episodes: int = 10) -> Dict[str, float]:
    """Evaluate agent performance.
    
    Args:
        agent: RL agent
        env: Environment
        num_episodes: Number of episodes to evaluate
        
    Returns:
        Evaluation metrics
    """
    episode_rewards = []
    episode_lengths = []
    
    for _ in range(num_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0
        
        while not done:
            # Use agent's planning if available, otherwise random
            if hasattr(agent, 'plan_action'):
                action = agent.plan_action(torch.FloatTensor(state).unsqueeze(0)).cpu().numpy()[0]
                # Convert to discrete action if needed
                if hasattr(env.action_space, 'n'):
                    action = int(np.argmax(action))
            else:
                action = env.action_space.sample()
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
    
    return {
        "eval_mean_reward": np.mean(episode_rewards),
        "eval_std_reward": np.std(episode_rewards),
        "eval_mean_length": np.mean(episode_lengths),
        "eval_std_length": np.std(episode_lengths)
    }


def main():
    """Main training function."""
    global args
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create experiment directory
    exp_dir = create_experiment_dir(args.log_dir, args.experiment_name)
    
    # Initialize logging
    logger = Logger(str(exp_dir), "training")
    logger.log(f"Starting experiment: {args.experiment_name}")
    logger.log(f"Algorithm: {args.algorithm}")
    logger.log(f"Environment: {args.env}")
    logger.log(f"Device: {get_device()}")
    
    # Initialize W&B if requested
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=f"{args.experiment_name}_{args.algorithm}",
            config=vars(args)
        )
    
    # Create environment
    env = gym.make(args.env)
    logger.log(f"Environment created: {env}")
    
    # Create agent
    agent = create_agent(args, env)
    logger.log(f"Agent created: {type(agent).__name__}")
    
    # Create replay buffer
    buffer = ReplayBuffer(
        capacity=args.buffer_size,
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
    )
    
    # Create safety guard
    safety_guard = SafetyGuard(
        max_episodes=args.max_episodes,
        max_steps_per_episode=args.max_steps_per_episode,
        max_wall_clock_time=args.max_wall_clock_time,
        safety_threshold=args.safety_threshold
    )
    safety_guard.start_experiment()
    
    # Training loop
    logger.log("Starting training...")
    
    for episode in tqdm(range(args.max_episodes), desc="Training"):
        # Check safety limits
        if safety_guard.check_episode_limit() or safety_guard.check_time_limit():
            logger.log("Safety limits reached, stopping training")
            break
        
        # Train episode
        episode_metrics = train_episode(agent, env, buffer, episode, logger, safety_guard)
        
        # Log metrics
        logger.log_metrics(episode_metrics, episode)
        
        if args.use_wandb:
            wandb.log(episode_metrics, step=episode)
        
        # Evaluate periodically
        if episode % 100 == 0 and episode > 0:
            eval_metrics = evaluate_agent(agent, env)
            logger.log_metrics(eval_metrics, episode)
            
            if args.use_wandb:
                wandb.log(eval_metrics, step=episode)
        
        # Save checkpoint periodically
        if episode % 500 == 0 and episode > 0:
            checkpoint_path = exp_dir / f"checkpoint_episode_{episode}.pt"
            torch.save({
                'agent_state_dict': agent.__dict__,
                'episode': episode,
                'buffer': buffer,
                'args': vars(args)
            }, checkpoint_path)
            logger.log(f"Checkpoint saved: {checkpoint_path}")
        
        safety_guard.increment_episode()
    
    # Final evaluation
    logger.log("Training completed, running final evaluation...")
    final_eval = evaluate_agent(agent, env, num_episodes=50)
    logger.log_metrics(final_eval, episode)
    
    if args.use_wandb:
        wandb.log(final_eval, step=episode)
        wandb.finish()
    
    # Save final model
    final_checkpoint_path = exp_dir / "final_model.pt"
    torch.save({
        'agent_state_dict': agent.__dict__,
        'episode': episode,
        'buffer': buffer,
        'args': vars(args),
        'final_eval': final_eval
    }, final_checkpoint_path)
    
    logger.log(f"Final model saved: {final_checkpoint_path}")
    logger.log("Training completed successfully!")
    
    env.close()


if __name__ == "__main__":
    main()
