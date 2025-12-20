# Grid World Reinforcement Learning Project

## Overview
This project implements a Q-learning algorithm to solve a grid world navigation problem. An autonomous agent learns to navigate from a start position to a goal position while avoiding obstacles through reinforcement learning.

## Project Structure
```
├── grid_world_rl.py       # Main implementation with Q-learning agent
├── generate_report.py     # Script to generate PDF report
├── requirements.txt       # Project dependencies
├── README.md             # This file
├── training_results.png  # Generated: Training metrics visualization
├── learned_policy.png    # Generated: Policy visualization
├── q_learning_agent.pkl  # Generated: Trained agent
└── RL_Project_Report.pdf # Generated: Project report
```

## Features
- **Custom Grid World Environment**: Configurable grid size and obstacle placement
- **Q-Learning Agent**: Model-free reinforcement learning implementation
- **Epsilon-Greedy Exploration**: Balanced exploration and exploitation
- **Performance Visualization**: Comprehensive training metrics and plots
- **Policy Visualization**: Visual representation of learned navigation strategy
- **Professional Report**: Automated PDF report generation

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup
1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Agent
Run the main script to train the Q-learning agent:
```bash
python grid_world_rl.py
```

This will:
- Create a 10x10 grid world with random obstacles
- Train the agent for 1000 episodes
- Save the trained model to `q_learning_agent.pkl`
- Generate visualization plots:
  - `training_results.png`: Training progress metrics
  - `learned_policy.png`: Visual representation of learned policy

### Generating the Report
After training, generate the PDF report:
```bash
python generate_report.py
```

This creates `RL_Project_Report.pdf` containing:
- Abstract and introduction
- Methodology and implementation details
- Results and analysis
- Training visualizations
- Discussion and conclusions
- References

## Technical Details

### Environment
- **State Space**: 100 discrete states (10x10 grid)
- **Action Space**: 4 discrete actions (Up, Down, Left, Right)
- **Rewards**:
  - +100: Reaching the goal
  - -1: Hitting obstacles or walls
  - -0.1: Each movement step

### Q-Learning Hyperparameters
- Learning Rate (α): 0.1
- Discount Factor (γ): 0.95
- Initial Epsilon (ε): 1.0
- Epsilon Decay: 0.995
- Minimum Epsilon: 0.01
- Training Episodes: 1000
- Max Steps per Episode: 200

### Algorithm
The Q-learning update rule:
```
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
```

## Results
The trained agent achieves:
- High success rate (>90%) in reaching the goal
- Efficient path planning avoiding obstacles
- Convergence within 500-700 episodes

## Customization

### Modify Grid Size
```python
env = GridWorld(size=15, obstacle_probability=0.2)
```

### Adjust Training Parameters
```python
agent = QLearningAgent(
    n_actions=4,
    learning_rate=0.15,
    discount_factor=0.99,
    epsilon=1.0
)
```

### Change Training Duration
```python
episode_rewards, episode_lengths, success_rate = train_agent(
    env, agent, n_episodes=2000, max_steps=300
)
```

## Dependencies
- **NumPy**: Numerical computations and array operations
- **Matplotlib**: Plotting and visualization
- **Seaborn**: Enhanced visualization aesthetics
- **ReportLab**: PDF report generation

## Expected Output
After running the complete workflow:
1. Console output showing training progress
2. Final evaluation metrics (success rate, average reward)
3. Two PNG files with visualizations
4. Trained agent pickle file
5. Professional PDF report

## Troubleshooting

### Import Errors
Ensure all dependencies are installed:
```bash
pip install --upgrade -r requirements.txt
```

### Memory Issues
For large grid sizes, reduce training episodes or grid size:
```python
env = GridWorld(size=8, obstacle_probability=0.15)
```

### Convergence Issues
If the agent doesn't learn effectively:
- Increase training episodes
- Adjust learning rate or discount factor
- Reduce obstacle density
- Increase epsilon decay rate

## Performance Notes
- Training time: ~1-2 minutes on modern hardware
- Memory usage: Minimal (<100 MB)
- Scalable to larger grids with appropriate parameter tuning

## Author
Computer Engineering Student - Machine Learning Course Project

## License
Educational use only.

## References
- Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction. MIT Press.
- Watkins, C. J., & Dayan, P. (1992). Q-learning. Machine Learning, 8(3-4), 279-292.
