<div align="center">

# 🧭 Grid World Navigation with Q-Learning

### Tabular Reinforcement Learning for Autonomous Pathfinding

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)](https://matplotlib.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<br>

*A from-scratch implementation of tabular Q-Learning that trains an agent to navigate a 10×10 grid world — finding optimal paths from start to goal while avoiding randomly placed obstacles.*

<br>

[Getting Started](#-getting-started) · [How It Works](#-how-it-works) · [Results](#-results) · [Project Structure](#-project-structure)

</div>

---

## 📖 Overview

This project implements a **Q-Learning** agent that learns to navigate a configurable grid world environment. The agent starts at the top-left corner and must reach the bottom-right goal while avoiding randomly placed obstacles — all through trial-and-error reinforcement learning.

### The Grid World Problem

| Element | Symbol | Reward |
|---|---|---|
| 🟩 **Start** | `(0, 0)` | — |
| 🟨 **Goal** | `(9, 9)` | `+100` |
| ⬛ **Obstacle** | Random | `-1` (stay in place) |
| ⬜ **Free cell** | — | `-0.1` per step |
| 🧱 **Wall** | Boundary | `-1` (stay in place) |

### Key Features

- 🧠 **Tabular Q-Learning** with epsilon-greedy exploration
- 🗺️ **Custom Grid World** with configurable size and obstacle density
- 📊 **4-panel training visualization** (rewards, episode length, success rate, reward distribution)
- 🧭 **Policy visualization** with directional arrows showing learned strategy
- 💾 **Model persistence** via pickle serialization
- 🧪 **Evaluation pipeline** with 100-episode greedy testing

---

## 🏗 Algorithm

### Q-Learning Update Rule

The agent updates its Q-table using the temporal-difference (TD) learning rule:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \Big]$$

Where:
- **α = 0.1** — learning rate (step size)
- **γ = 0.95** — discount factor (future reward importance)
- **r** — immediate reward from the environment
- **s, a** — current state and action
- **s', a'** — next state and next action

### Exploration Strategy

| Phase | Epsilon | Behavior |
|---|---|---|
| Early training | ε ≈ 1.0 | Almost fully random (exploring) |
| Mid training | ε ≈ 0.1 | Mostly exploiting, some exploration |
| Late training | ε = 0.01 | Nearly greedy (exploiting learned policy) |

> Epsilon decays by **0.995×** per episode, from 1.0 → 0.01

---

## 📊 Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Grid Size | 10 × 10 | Environment dimensions |
| Obstacle Probability | 0.15 | Fraction of cells with obstacles |
| Learning Rate (α) | 0.1 | Q-value update step size |
| Discount Factor (γ) | 0.95 | Future reward weighting |
| Epsilon Start | 1.0 | Initial exploration rate |
| Epsilon Decay | 0.995 | Multiplicative decay per episode |
| Epsilon Min | 0.01 | Minimum exploration rate |
| Training Episodes | 1,000 | Total training episodes |
| Max Steps/Episode | 200 | Step limit per episode |
| Eval Episodes | 100 | Greedy evaluation episodes |

---

## 📈 Results

| Metric | Value |
|---|---|
| **Success Rate** | > 90% |
| **Convergence** | ~500–700 episodes |
| **Training Time** | ~1–2 minutes (CPU) |
| **Memory Usage** | < 100 MB |

### Training Visualizations

The project generates a 4-panel training dashboard:
1. **Episode Rewards** — raw + 100-episode moving average
2. **Episode Length** — steps per episode over time
3. **Success Rate** — 100-episode rolling success window
4. **Reward Distribution** — histogram of final 100 episodes

### Policy Visualization

A grid map showing the learned directional policy (↑ ↓ ← →) for each cell, with obstacles in black, start in green, and goal in gold.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/ahmedgalalxxx/gridworld-qlearning.git
cd gridworld-qlearning

# Create and activate virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Training

```bash
python grid_world_rl.py
```

This will:
1. Create a 10×10 grid world with random obstacles
2. Train the Q-Learning agent for 1,000 episodes
3. Evaluate the trained agent over 100 greedy episodes
4. Generate `training_results.png` and `learned_policy.png`
5. Save the trained Q-table to `q_learning_agent.pkl`

### Explore the Notebook

```bash
jupyter notebook RL_Grid_World_Project.ipynb
```

---

## 📁 Project Structure

```
gridworld-qlearning/
├── grid_world_rl.py              # Main script — environment, agent, training, visualization
├── RL_Grid_World_Project.ipynb   # Interactive notebook with step-by-step walkthrough
├── RL_Project_Report.pdf         # Project report
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
├── .gitignore                    # Git ignore rules
└── README.md                    # This file
```

---

## 🔧 Customization

### Change Grid Size
```python
env = GridWorld(size=15, obstacle_probability=0.2)
```

### Tune Learning Parameters
```python
agent = QLearningAgent(
    n_actions=4,
    learning_rate=0.15,
    discount_factor=0.99,
    epsilon=1.0
)
```

### Extend Training
```python
episode_rewards, episode_lengths, success_rate = train_agent(
    env, agent, n_episodes=2000, max_steps=300
)
```

---

## 🔮 Future Improvements

| Enhancement | Description |
|---|---|
| **SARSA** | Compare with on-policy TD learning |
| **Double Q-Learning** | Reduce maximization bias with two Q-tables |
| **Dyna-Q** | Add model-based planning for sample efficiency |
| **Deep Q-Network** | Scale to continuous/high-dimensional state spaces |
| **A\* Baseline** | Compare RL policy against optimal pathfinding |

---

## 📚 References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Watkins, C. J., & Dayan, P. (1992). *Q-learning.* Machine Learning, 8(3-4), 279–292.
3. [Gymnasium Documentation](https://gymnasium.farama.org/) — Farama Foundation

---

## 👤 Author

**Ahmed Elgebaly** — AI/ML Engineer

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

*Built with NumPy & Matplotlib*

</div>
