# Self-Supervised Reinforcement Learning

A comprehensive implementation of self-supervised reinforcement learning algorithms including contrastive learning, predictive models, and representation learning for RL tasks.

## ⚠️ Safety Notice

**This project is for research and educational purposes only. Not for production control of real-world systems.**

## Overview

Self-supervised reinforcement learning is a technique where agents learn useful representations and skills from the environment through self-generated tasks, such as predicting next states or learning contrastive representations, without relying entirely on external rewards.

This project implements several state-of-the-art self-supervised RL algorithms:

- **Predictive RL**: Learns environment dynamics through state prediction
- **Contrastive RL**: Learns representations through contrastive learning objectives  
- **CURL**: Contrastive Unsupervised Representations for Reinforcement Learning

## Features

- Multiple self-supervised RL algorithms
- Modern PyTorch implementation with type hints
- Comprehensive evaluation and visualization
- Interactive Streamlit demo
- Safety guards and deterministic seeding
- Weights & Biases integration
- Device-agnostic (CUDA/MPS/CPU)
- Extensive documentation and examples

## Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- MPS (optional, for Apple Silicon)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Self-Supervised-Reinforcement-Learning.git
cd Self-Supervised-Reinforcement-Learning
```

2. Install dependencies:
```bash
pip install -e .
```

3. Install development dependencies (optional):
```bash
pip install -e ".[dev]"
```

## Quick Start

### Basic Training

Train a predictive RL agent on CartPole:

```bash
python scripts/train.py --algorithm predictive --env CartPole-v1 --max_episodes 1000
```

### Interactive Demo

Launch the Streamlit demo:

```bash
streamlit run demo/app.py
```

### Configuration-based Training

Use configuration files for reproducible experiments:

```bash
python scripts/train.py --config configs/contrastive.yaml
```

## Project Structure

```
self-supervised-rl/
├── src/self_supervised_rl/          # Main package
│   ├── algorithms/                  # RL algorithms
│   │   ├── contrastive_rl.py       # Contrastive RL implementation
│   │   ├── predictive_rl.py        # Predictive RL implementation
│   │   └── curl.py                 # CURL implementation
│   ├── models/                      # Neural network models
│   │   ├── encoders.py             # Encoder architectures
│   │   └── predictors.py          # Predictive models
│   ├── buffers/                     # Replay buffers
│   ├── utils/                       # Utility functions
│   └── wrappers/                    # Environment wrappers
├── configs/                         # Configuration files
├── scripts/                         # Training and evaluation scripts
├── demo/                            # Interactive demo
├── tests/                           # Unit tests
├── notebooks/                       # Jupyter notebooks
└── assets/                          # Generated assets
```

## Algorithms

### Predictive RL

Learns environment dynamics by predicting next states given current states and actions.

```python
from self_supervised_rl.algorithms import PredictiveRLAgent

agent = PredictiveRLAgent(
    state_dim=4,
    action_dim=2,
    hidden_dim=256,
    learning_rate=1e-3
)

# Train on collected data
loss = agent.train_step(states, actions, next_states)
```

### Contrastive RL

Learns representations through contrastive learning objectives.

```python
from self_supervised_rl.algorithms import ContrastiveRLAgent

agent = ContrastiveRLAgent(
    state_dim=4,
    action_dim=2,
    hidden_dim=256,
    representation_dim=128,
    learning_rate=1e-3
)

# Train with contrastive objectives
loss = agent.train_step(states, actions, next_states, rewards)
```

### CURL

Contrastive Unsupervised Representations for Reinforcement Learning.

```python
from self_supervised_rl.algorithms import CURLAgent

agent = CURLAgent(
    state_dim=4,
    action_dim=2,
    hidden_dim=256,
    representation_dim=128,
    temperature=0.1,
    learning_rate=1e-3
)

# Train with data augmentation
loss = agent.train_step(states, actions, next_states)
```

## Configuration

The project uses YAML configuration files for reproducible experiments:

```yaml
# configs/contrastive.yaml
algorithm: "contrastive"
learning_rate: 0.001
batch_size: 64
hidden_dim: 256
representation_dim: 128
temperature: 0.1

env_name: "CartPole-v1"
max_episodes: 2000
max_steps_per_episode: 500

buffer_size: 100000
update_frequency: 4

seed: 42
device: "auto"
use_wandb: true
```

## Evaluation

The project provides comprehensive evaluation metrics:

- **Learning Curves**: Episode rewards, losses, and episode lengths
- **Sample Efficiency**: Steps to reach performance thresholds
- **Stability**: Reward variance and sensitivity to seeds
- **Representation Quality**: Contrastive loss and prediction accuracy

### Running Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --num_episodes 100
```

## Interactive Demo

The Streamlit demo provides an interactive interface for:

- Algorithm comparison
- Real-time training visualization
- Hyperparameter tuning
- Performance analysis
- Model inspection

Launch with:
```bash
streamlit run demo/app.py
```

## Safety Features

The project includes several safety features for responsible AI research:

- **Safety Guards**: Wall-clock time limits, episode limits, action thresholds
- **Deterministic Seeding**: Reproducible experiments across runs
- **Device Fallback**: Automatic device selection (CUDA → MPS → CPU)
- **Input Validation**: Safety checks for actions and states

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Run the test suite: `pytest`
5. Format code: `black . && ruff check .`
6. Submit a pull request

### Development Setup

```bash
# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest

# Format code
black .
ruff check .
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=src tests/
```

## Documentation

- **API Documentation**: Available in `docs/`
- **Examples**: See `notebooks/` for detailed examples
- **Algorithm Papers**: References in `docs/papers.md`

## Citation

If you use this code in your research, please cite:

```bibtex
@software{self_supervised_rl,
  title={Self-Supervised Reinforcement Learning},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Self-Supervised-Reinforcement-Learning}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- OpenAI Gymnasium for the RL environments
- PyTorch team for the deep learning framework
- The self-supervised learning community for foundational research

## Roadmap

- [ ] Add more environments (Atari, MuJoCo)
- [ ] Implement additional algorithms (SPR, ATC)
- [ ] Add multi-agent support
- [ ] Improve visualization tools
- [ ] Add distributed training support

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **Import errors**: Ensure you've installed the package with `pip install -e .`
3. **Environment not found**: Install gymnasium with `pip install gymnasium`

## Changelog

### v0.1.0 (2024-01-01)
- Initial release
- Predictive RL implementation
- Contrastive RL implementation
- CURL implementation
- Interactive demo
- Comprehensive evaluation tools
# Self-Supervised-Reinforcement-Learning
