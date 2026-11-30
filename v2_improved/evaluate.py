"""Score the trained Lunar Lander DQN (v2) without retraining.

Usage:
    pip install swig "gymnasium[box2d]" torch numpy
    python evaluate.py                 # the README's test: 100 games, no random moves
    python evaluate.py --games 10      # a quicker check
    python evaluate.py --random        # random agent on the same games

The network and the test games (seeds 20,000 to 20,099) match dqn_lunar_lander_v2.ipynb.
"""
import argparse
import os
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Network(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def main():
    parser = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument('--weights', default=os.path.join(here, 'best_model.pth'))
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20_000)
    parser.add_argument('--random', action='store_true', help='play random moves instead')
    args = parser.parse_args()

    random.seed(args.seed)
    env = gym.make('LunarLander-v3')
    net = None
    if not args.random:
        ckpt = torch.load(args.weights, map_location='cpu', weights_only=True)
        net = Network(env.observation_space.shape[0], env.action_space.n)
        net.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
        net.eval()

    scores, outcomes = [], []
    for g in range(args.games):
        state, _ = env.reset(seed=args.seed + g)
        score, done = 0.0, False
        while not done:
            if args.random:
                action = random.randrange(env.action_space.n)
            else:
                with torch.no_grad():
                    q = net(torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0))
                action = int(q.argmax(1).item())
            state, reward, terminated, truncated, _ = env.step(action)
            score += reward
            done = terminated or truncated
        scores.append(float(score))
        outcomes.append('landed' if terminated and reward == 100 else 'crashed' if terminated else 'timed out')
    env.close()

    who = 'Random agent' if args.random else 'Trained agent (no random moves)'
    print(f'{who}: mean {np.mean(scores):.1f} +/- {np.std(scores):.1f} over {len(scores)} games '
          f'(min {min(scores):.0f}, max {max(scores):.0f})')
    print(f'Landed {outcomes.count("landed")}, crashed {outcomes.count("crashed")}, '
          f'timed out {outcomes.count("timed out")}')


if __name__ == '__main__':
    main()
