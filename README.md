# Grid World Navigation with Q-Learning

A from-scratch implementation of tabular Q-learning in Python. An agent learns, purely from reward feedback, to navigate a 10×10 grid with randomly placed obstacles from the start cell to the goal cell.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Contents

- [Overview](#overview)
- [Environment](#environment)
- [Algorithm](#algorithm)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Customization](#customization)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Author and License](#author-and-license)

## Overview

The project contains three components, all implemented with NumPy only (no RL framework):

| Component | Responsibility |
|---|---|
| `GridWorld` | Environment: state transitions, rewards, obstacle generation |
| `QLearningAgent` | Q-table, epsilon-greedy action selection, temporal-difference update, save/load |
| Training / evaluation loop | Episode runner, metric collection, greedy evaluation, plotting |

A written report is included in [`RL_Project_Report.pdf`](RL_Project_Report.pdf) and a step-by-step walkthrough in [`RL_Grid_World_Project.ipynb`](RL_Grid_World_Project.ipynb).

## Environment

| Property | Value |
|---|---|
| Grid | 10 × 10 (100 discrete states) |
| Start / goal | `(0, 0)` / `(9, 9)` |
| Actions | 4: up, down, left, right |
| Obstacles | Each non-start, non-goal cell is an obstacle with probability 0.15 |
| Episode end | Goal reached, or 200 steps |

**Rewards**

| Event | Reward | Next state |
|---|---|---|
| Reach goal | `+100` | Terminal |
| Move into obstacle or wall | `-1` | Agent stays in place |
| Any other move | `-0.1` | New cell |

## Algorithm

Q-values are updated with the standard Q-learning rule:

```
Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

Actions are chosen epsilon-greedily; ε decays multiplicatively after each episode.

| Hyperparameter | Value |
|---|---|
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.95 |
| Initial / minimum ε | 1.0 / 0.01 |
| ε decay per episode | 0.995 |
| Training episodes | 1,000 |
| Max steps per episode | 200 |
| Evaluation episodes | 100 (greedy, ε = 0) |

## Results

Produced by running `python grid_world_rl.py` with the default seed (`42`):

| Metric | Value |
|---|---|
| Greedy evaluation success rate | 100% (100 / 100 episodes) |
| Greedy evaluation average reward | 98.30 |
| Path length of the greedy policy | 18 steps, the minimum for a 10×10 grid |
| Mean training reward, episodes 101–200 | 93.46 |
| Mean training reward, episodes 901–1000 | 98.26 |

The average reward of 98.30 corresponds to `100 − 0.1 × 17` intermediate steps, so the learned policy follows a shortest path on this layout. Training reward is already near its plateau by episode 200–300; the later gains come from ε decaying toward zero.

<p align="center">
  <img src="assets/training_results.png" alt="Training curves: episode reward, episode length, success rate and reward distribution" width="85%">
</p>

<p align="center">
  <img src="assets/learned_policy.png" alt="Learned policy shown as arrows on the grid; obstacles in black, start in green, goal in gold" width="55%">
</p>

> **Scope of these numbers.** They describe one obstacle layout (one seed), evaluated on the same layout the agent trained on. See [Limitations](#limitations).

## Getting Started

### Installation

```bash
git clone https://github.com/ahmedgalalxxx/gridworld-qlearning.git
cd gridworld-qlearning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python grid_world_rl.py
```

This trains the agent, evaluates it, and writes three files to the working directory:

- `training_results.png`: four-panel training summary
- `learned_policy.png`: policy arrows overlaid on the grid
- `q_learning_agent.pkl`: the trained Q-table

### Notebook

```bash
jupyter notebook RL_Grid_World_Project.ipynb
```

## Project Structure

```
.
├── grid_world_rl.py              # Environment, agent, training, evaluation, plotting
├── RL_Grid_World_Project.ipynb   # Notebook walkthrough
├── RL_Project_Report.pdf         # Written report
├── assets/                       # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

## Customization

```python
from grid_world_rl import GridWorld, QLearningAgent, train_agent, evaluate_agent

env = GridWorld(size=15, obstacle_probability=0.2)
agent = QLearningAgent(n_actions=4, learning_rate=0.15, discount_factor=0.99)
rewards, lengths, success = train_agent(env, agent, n_episodes=2000, max_steps=300)
evaluate_agent(env, agent, n_episodes=100)
```

## Limitations

- **Single fixed layout.** Obstacles are generated once and the agent is trained and tested on that same grid. The Q-table memorizes this map; it does not generalize to new layouts.
- **Solvability is not checked.** A random layout can block every route to the goal. The default seed produces a solvable one.
- **Single run.** Results are from one seed. Reporting mean and spread over several seeds and layouts would be needed to make statistical claims.
- **Tabular method.** The Q-table scales with the number of states, so this approach does not extend to large or continuous state spaces.
- **Pickle persistence.** `q_learning_agent.pkl` should only be loaded from trusted sources.

## Future Work

- Guarantee solvable layouts and evaluate on held-out layouts and multiple seeds
- Compare against an A\* baseline and against SARSA
- Double Q-learning and Dyna-Q
- Deep Q-Network for larger state spaces

## References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.

## Author and License

Ahmed Elgebaly. Released under the [MIT License](LICENSE).
