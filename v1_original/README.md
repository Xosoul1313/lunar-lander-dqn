# Deep Q-Learning for Lunar Landing

> **This is the original v1 write-up, kept as it was.** The improved version (v2), its tested results and the v1 vs v2 comparison are in the [main README](../README.md). [CHANGES.md](../CHANGES.md) explains every change.

A Deep Q-Network (DQN) agent, written in PyTorch, that learns to land the spacecraft in Gymnasium's `LunarLander-v3` environment from scratch. After 5,000 training episodes it averages **~274 reward over 100 episodes**, well above the standard "solved" score of 200.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/lunar-lander-dqn/blob/main/v1_original/dqn_lunar_lander.ipynb)

![Learning curve](learning_curve.png)

## Results

| Metric | Value |
|---|---|
| Environment | `LunarLander-v3` (8-dimensional state, 4 discrete actions) |
| Training episodes | 5,000 |
| Average reward, last 100 episodes | 273.6 |
| Best 100-episode average | 279.3 |
| First 100-episode average above 200 | by episode 800 |

The agent starts out crashing (about -176 average reward after 100 episodes) and learns to hover, steer and land softly.

## How it works

- **Q-network:** a fully connected network, 8 → 64 → 64 → 4, with ReLU activations. It outputs one Q-value per action.
- **Experience replay:** transitions are stored in a buffer of 100,000 and sampled in random mini-batches of 100, which breaks the correlation between consecutive steps.
- **Target network:** a second copy of the network provides stable learning targets and tracks the main network through soft updates (interpolation parameter 1e-3).
- **Exploration:** epsilon-greedy, decaying from 1.0 to 0.01 by a factor of 0.995 per episode.
- **Training:** the agent learns every 4 environment steps using the Adam optimizer (learning rate 5e-4) and mean-squared-error loss on the Bellman target, with discount factor 0.99.

| Hyperparameter | Value |
|---|---|
| Learning rate | 5e-4 |
| Mini-batch size | 100 |
| Discount factor (gamma) | 0.99 |
| Replay buffer size | 100,000 |
| Soft-update parameter (tau) | 1e-3 |
| Epsilon (start / end / decay) | 1.0 / 0.01 / 0.995 per episode |
| Max steps per episode | 1,000 |

## Run it

The easiest way is the Colab badge above (a GPU is optional). To run it locally:

```bash
pip install gymnasium "gymnasium[box2d]" torch numpy imageio imageio-ffmpeg
jupyter notebook dqn_lunar_lander.ipynb
```

`gymnasium[box2d]` needs `swig` installed first (`apt-get install swig` on Linux, `brew install swig` on macOS).

## Files

- `dqn_lunar_lander.ipynb`: the full implementation (network, replay memory, agent, training loop, video of the trained agent)
- `learning_curve.png`: 100-episode average reward during training

## What I learned

- Why DQN needs a target network and a replay buffer: without them, learning targets shift every step and consecutive samples are too similar.
- How exploration, controlled by epsilon, trades off against exploitation, and how the decay rate changes how fast the agent improves.

## Notes

- This is not 100% my own code I learned this from "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" By Hadelin De Ponteves and Kirill Eremenko located on Udemy.
- The notebook's built-in "solved" check was set to a score of 500, which this environment never reaches (the practical maximum is a little under 300), so the run continued for the full 5,000 episodes.
