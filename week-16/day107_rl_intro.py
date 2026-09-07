"""
Day 107: Introduction to Reinforcement Learning
Topic: Agent, environment, reward, policy, value functions
"""
import numpy as np

print("Reinforcement Learning Basics:")
print("=" * 50)

# --- RL Framework ---
print("""
Components:
  Agent: learns to make decisions
  Environment: world the agent interacts with
  State (S): current situation
  Action (A): what the agent can do
  Reward (R): feedback from environment
  Policy (pi): strategy mapping states to actions
  Value (V): expected long-term reward from a state
  Q: expected reward for action a in state s

MDP: Markov Decision Process (S, A, P, R, gamma)
""")

# --- Grid world value iteration ---
grid_size = 4
gamma = 0.9
V = np.zeros((grid_size, grid_size))
rewards = np.zeros((grid_size, grid_size))
rewards[grid_size-1, grid_size-1] = 1
rewards[rewards == 0] = -0.01

for iteration in range(50):
    V_new = np.copy(V)
    for i in range(grid_size):
        for j in range(grid_size):
            if i == grid_size-1 and j == grid_size-1:
                V_new[i, j] = rewards[i, j]
                continue
            actions = []
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = max(0, min(grid_size-1, i+di)), max(0, min(grid_size-1, j+dj))
                actions.append(rewards[i, j] + gamma * V[ni, nj])
            V_new[i, j] = max(actions)
    V = V_new

print(f"Value function after 50 iterations:")
print(V.round(3))

print("\nKey Equations:")
print("  Bellman: V(s) = max_a [R(s,a) + gamma * sum P(s'|s,a) * V(s')]")
print("  Q-Value: Q(s,a) = R(s,a) + gamma * sum P(s'|s,a) * max_a' Q(s',a')")
print("  Return: G_t = sum gamma^k * R_{t+k+1}")

print("\nRL Approaches:")
print("  Value-based  : Learn V or Q, derive policy (Q-learning, DQN)")
print("  Policy-based : Directly optimize policy (REINFORCE, PPO)")
print("  Actor-Critic : Learn both (A2C, A3C, SAC)")
print("  Model-based  : Learn dynamics, plan (Dyna-Q, MCTS)")

print("\nExploration vs Exploitation:")
print("  epsilon-greedy: explore with prob epsilon, exploit with 1-epsilon")
print("  UCB: Upper Confidence Bound balances both")
