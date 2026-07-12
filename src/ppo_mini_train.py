# src/ppo_mini_train.py
"""
Mini PPO-style training demo for CARLA.
Purpose: Demonstrate RL training behavior (exploration, mistakes, resets).
Not intended for long convergence runs.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mini_carla_env import MiniCarlaEnv


# ---------------- PPO MODEL ----------------

class PolicyNet(nn.Module):
    def __init__(self, state_dim=4, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# ---------------- TRAIN LOOP ----------------

def main(episodes=20):
    env = MiniCarlaEnv()
    policy = PolicyNet()
    optimizer = optim.Adam(policy.parameters(), lr=1e-3)

    print("Starting PPO training demo...")

    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        step = 0

        while not done:
            state_t = torch.tensor(state, dtype=torch.float32)
            logits = policy(state_t)
            probs = torch.softmax(logits, dim=0)

            action = torch.multinomial(probs, 1).item()

            next_state, reward, done, info = env.step(action)
            total_reward += reward

            # dummy loss (for demo)
            loss = -torch.log(probs[action]) * reward

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            state = next_state
            step += 1

            time.sleep(0.05)  # slow down for visualization

        print(f"[Episode {ep+1}/{episodes}] reward={total_reward:.2f}, steps={step}")

    env.close()
    print("Training demo finished.")


if __name__ == "__main__":
    main(episodes=20)
