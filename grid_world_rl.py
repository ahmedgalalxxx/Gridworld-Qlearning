"""
Grid World Reinforcement Learning using Q-Learning
Implementation of Q-learning for autonomous navigation in grid environment.

Author: Ahmed Elgebaly
Course: Machine Learning Project
Date: December 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pickle
import os


class GridWorld:
    """
    A grid world environment for reinforcement learning.
    The agent must navigate from start to goal while avoiding obstacles.
    """
    
    def __init__(self, size=10, obstacle_probability=0.2):
        self.size = size
        self.grid = np.zeros((size, size))
        
        # Set start and goal positions
        self.start_pos = (0, 0)
        self.goal_pos = (size-1, size-1)
        
        # Generate random obstacles
        self._generate_obstacles(obstacle_probability)
        
        # Mark start and goal
        self.grid[self.start_pos] = 2  # Start
        self.grid[self.goal_pos] = 3   # Goal
        
        self.current_pos = self.start_pos
        
        # Define actions: up, down, left, right
        self.actions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        self.action_names = ['Right', 'Left', 'Down', 'Up']
        
    def _generate_obstacles(self, probability):
        """Generate random obstacles in the grid"""
        for i in range(self.size):
            for j in range(self.size):
                if (i, j) != self.start_pos and (i, j) != self.goal_pos:
                    if np.random.random() < probability:
                        self.grid[i, j] = 1  # Obstacle
    
    def reset(self):
        """Reset the environment to start position"""
        self.current_pos = self.start_pos
        return self.current_pos
    
    def step(self, action_idx):
        """
        Take an action and return the next state, reward, and done flag
        """
        action = self.actions[action_idx]
        next_pos = (self.current_pos[0] + action[0], 
                   self.current_pos[1] + action[1])
        
        # Check boundaries
        if (next_pos[0] < 0 or next_pos[0] >= self.size or 
            next_pos[1] < 0 or next_pos[1] >= self.size):
            # Hit wall - stay in place
            next_pos = self.current_pos
            reward = -1
            done = False
        # Check obstacle
        elif self.grid[next_pos] == 1:
            # Hit obstacle - stay in place
            next_pos = self.current_pos
            reward = -1
            done = False
        # Check goal
        elif next_pos == self.goal_pos:
            reward = 100
            done = True
        else:
            # Normal move
            reward = -0.1
            done = False
        
        self.current_pos = next_pos
        return next_pos, reward, done
    
    def render(self):
        """Display the grid"""
        display_grid = self.grid.copy()
        display_grid[self.current_pos] = 4  # Current position
        
        plt.figure(figsize=(8, 8))
        sns.heatmap(display_grid, annot=False, cmap='viridis', 
                    cbar=False, square=True, linewidths=0.5)
        plt.title('Grid World Environment')
        plt.show()


class QLearningAgent:
    """
    Q-Learning agent for grid world navigation
    """
    
    def __init__(self, n_actions, learning_rate=0.1, 
                 discount_factor=0.95, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.01):
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table as a dictionary
        self.q_table = defaultdict(lambda: np.zeros(n_actions))
        
    def get_action(self, state):
        """Epsilon-greedy action selection"""
        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.n_actions)
        else:
            # Exploit: best action
            return np.argmax(self.q_table[state])
    
    def update(self, state, action, reward, next_state, done):
        """Update Q-value using Q-learning update rule"""
        current_q = self.q_table[state][action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])
        
        # Q-learning update
        self.q_table[state][action] = current_q + self.lr * (target_q - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filename):
        """Save Q-table to file"""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
    
    def load(self, filename):
        """Load Q-table from file"""
        with open(filename, 'rb') as f:
            self.q_table = defaultdict(lambda: np.zeros(self.n_actions), 
                                      pickle.load(f))


def train_agent(env, agent, n_episodes=1000, max_steps=200):
    """
    Train the Q-learning agent
    """
    episode_rewards = []
    episode_lengths = []
    success_rate = []
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        for step in range(max_steps):
            # Select and perform action
            action = agent.get_action(state)
            next_state, reward, done = env.step(action)
            
            # Update Q-table
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done:
                break
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Record metrics
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        # Calculate success rate over last 100 episodes
        if episode >= 99:
            recent_rewards = episode_rewards[-100:]
            successes = sum(1 for r in recent_rewards if r > 50)
            success_rate.append(successes / 100)
        
        # Print progress
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode + 1}/{n_episodes}, "
                  f"Avg Reward: {avg_reward:.2f}, "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    return episode_rewards, episode_lengths, success_rate


def evaluate_agent(env, agent, n_episodes=100):
    """
    Evaluate the trained agent
    """
    total_rewards = []
    success_count = 0
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        
        for step in range(200):
            # Use greedy policy (no exploration)
            action = np.argmax(agent.q_table[state])
            next_state, reward, done = env.step(action)
            
            state = next_state
            total_reward += reward
            
            if done:
                if reward > 50:  # Reached goal
                    success_count += 1
                break
        
        total_rewards.append(total_reward)
    
    avg_reward = np.mean(total_rewards)
    success_rate = success_count / n_episodes
    
    print(f"\nEvaluation Results:")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Success Rate: {success_rate * 100:.1f}%")
    
    return avg_reward, success_rate


def visualize_results(episode_rewards, episode_lengths, success_rate):
    """
    Visualize training progress
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot episode rewards
    axes[0, 0].plot(episode_rewards, alpha=0.3, color='blue')
    axes[0, 0].plot(np.convolve(episode_rewards, np.ones(100)/100, mode='valid'), 
                    color='red', linewidth=2, label='Moving Average (100)')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Episode Rewards Over Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot episode lengths
    axes[0, 1].plot(episode_lengths, alpha=0.3, color='green')
    axes[0, 1].plot(np.convolve(episode_lengths, np.ones(100)/100, mode='valid'), 
                    color='darkgreen', linewidth=2, label='Moving Average (100)')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].set_title('Episode Length Over Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot success rate
    if success_rate:
        axes[1, 0].plot(range(99, 99 + len(success_rate)), success_rate, 
                       color='purple', linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].set_title('Success Rate (100-episode window)')
        axes[1, 0].set_ylim([0, 1.1])
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot reward distribution (last 100 episodes)
    axes[1, 1].hist(episode_rewards[-100:], bins=30, color='orange', alpha=0.7)
    axes[1, 1].set_xlabel('Total Reward')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Reward Distribution (Last 100 Episodes)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    plt.show()


def visualize_policy(env, agent):
    """
    Visualize the learned policy
    """
    policy_grid = np.zeros((env.size, env.size))
    
    for i in range(env.size):
        for j in range(env.size):
            if env.grid[i, j] == 1:  # Obstacle
                policy_grid[i, j] = -1
            elif (i, j) == env.goal_pos:  # Goal
                policy_grid[i, j] = 4
            else:
                state = (i, j)
                best_action = np.argmax(agent.q_table[state])
                policy_grid[i, j] = best_action
    
    # Create custom colormap
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot grid
    for i in range(env.size):
        for j in range(env.size):
            if env.grid[i, j] == 1:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color='black'))
            elif (i, j) == env.goal_pos:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color='gold'))
            elif (i, j) == env.start_pos:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color='lightgreen'))
            else:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, 
                                          color='white', ec='gray'))
                
                # Draw arrow for policy
                action_idx = int(policy_grid[i, j])
                if action_idx >= 0:
                    arrows = ['→', '←', '↓', '↑']
                    ax.text(j + 0.5, i + 0.5, arrows[action_idx], 
                           ha='center', va='center', fontsize=16)
    
    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xticks(range(env.size))
    ax.set_yticks(range(env.size))
    ax.grid(True, alpha=0.3)
    ax.set_title('Learned Policy\n(Green=Start, Gold=Goal, Black=Obstacle)', 
                fontsize=14)
    
    plt.tight_layout()
    plt.savefig('learned_policy.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    print("=" * 60)
    print("Grid World Q-Learning Project")
    print("=" * 60)
    
    # Create environment
    print("\nInitializing Grid World Environment...")
    env = GridWorld(size=10, obstacle_probability=0.15)
    
    # Create agent
    print("Creating Q-Learning Agent...")
    agent = QLearningAgent(
        n_actions=4,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    # Train agent
    print("\nStarting Training...")
    print("-" * 60)
    episode_rewards, episode_lengths, success_rate = train_agent(
        env, agent, n_episodes=1000, max_steps=200
    )
    
    # Save trained agent
    print("\nSaving trained agent...")
    agent.save('q_learning_agent.pkl')
    
    # Evaluate agent
    print("\nEvaluating trained agent...")
    print("-" * 60)
    avg_reward, success_rate_final = evaluate_agent(env, agent, n_episodes=100)
    
    # Visualize results
    print("\nGenerating visualizations...")
    visualize_results(episode_rewards, episode_lengths, success_rate)
    visualize_policy(env, agent)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final Success Rate: {success_rate_final * 100:.1f}%")
    print(f"Final Average Reward: {avg_reward:.2f}")
    print("\nGenerated files:")
    print("  - training_results.png")
    print("  - learned_policy.png")
    print("  - q_learning_agent.pkl")
    print("=" * 60)
