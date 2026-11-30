# Deep Q-Learning for Lunar Landing

A Deep Q-Network (DQN) in PyTorch that learns to land the spacecraft in Gymnasium's `LunarLander-v3`. In the current version, **v2**, the saved model plays 100 test games with no random moves. It averages **257 points** and lands **93 of the 100** games. A random agent averages -191 on the same games. The game counts as solved at an average of 200.

v2 keeps my first version's (v1) learning rule. What changed is that the agent is now saved, tested on fixed games and recorded properly. v1 only reported a training average, and its model was never saved.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/lunar-lander-dqn/blob/main/v2_improved/dqn_lunar_lander_v2.ipynb)

<p align="center">
  <img src="v2_improved/agent.gif" width="450" alt="The v2 agent landing between the flags">
  <br>
  <em>v2, best saved model, one test game: 272 points (real-time speed)</em>
</p>

## Results (v2)

| Test | Result |
|---|---|
| **100 test games, no random moves** | **257.1** ± 47.0 average (lowest 13, highest 302) |
| How the 100 games ended | **93 landed**, 2 crashed, 5 ran out of time (1,000 steps) |
| Random agent, same 100 games | -190.6 ± 112.7 |

All of these come from the notebook's final test of the best saved model ([`final_results.json`](v2_improved/final_results.json)). [`evaluate.py`](v2_improved/evaluate.py) reproduces the first two rows exactly from the saved model.

- **Training:** 2,000 episodes (855,210 steps) in 12 minutes on a Colab CPU runtime.
- **Best model:** saved at episode 1,900, where it had its highest test average during training (264.5 over 50 games). The final test uses 100 different games, so that choice doesn't inflate the final score.
- **Training average:** the 100-episode average first reached 200 at episode 674 and ended at 254.9.

![v2 learning curve](v2_improved/learning_curve.png)

Light blue: each training episode. Blue: average of the last 100 episodes. Black: test average with no random moves, every 100 episodes.

## v1 vs v2

<table>
  <tr>
    <th>v2 (improved): 272 points</th>
    <th>v1 (original)</th>
  </tr>
  <tr>
    <td width="50%"><img src="v2_improved/agent.gif" width="300" alt="v2 agent"></td>
    <td width="50%"><img src="v1_original/agent.gif" width="300" alt="v1 agent"></td>
  </tr>
  <tr>
    <td width="50%">Best saved model, no random moves. It lands between the flags in about 5 seconds.</td>
    <td width="50%">The agent at the end of training, no random moves. It also lands between the flags; its score wasn't recorded.</td>
  </tr>
</table>

Both GIFs play at real speed. The v1 GIF is made from the video in the v1 notebook, which was saved at 30 frames per second while the game runs at 50, so that video itself plays at 0.6× speed.

| | v1 (original) | v2 (improved) |
|---|---|---|
| Network, loss, target update, exploration | DQN, 8 → 64 → 64 → 4 | **Same as v1** |
| Reported score | 274: average of the last 100 *training* episodes | **257: saved model, 100 test games** |
| What that score includes | 1% random moves; a different game every episode | No random moves; the same 100 games every time |
| Landings, crashes and time-outs counted | No | **93 / 2 / 5** |
| Random-agent comparison | No | **-191** on the same games |
| Training average at episode 2,000 | 254.5 | 254.9 |
| Training | 5,000 episodes, about 38 min | 2,000 episodes, 12 min |
| Trained model saved | **No:** it only saved at an average of 500, which it never reached | **Yes:** [`best_model.pth`](v2_improved/best_model.pth) |
| Video | Could loop forever if the lander hovered | Stops at the game's 1,000-step limit |

![v1 vs v2 training average](v1_vs_v2_training.png)

**Why 257 isn't worse than 274.** The two numbers measure different things. v1's 274 is the average of its last 100 training episodes. Each was a new game, a few moves were random, and the model behind it was never saved, so it can't be tested. v2's 257 is a saved model playing a fixed set of 100 games that anyone can replay. On the one measure both versions share, the training average, they match: 254.5 for v1 and 254.9 for v2 at episode 2,000. That fits, since they learn the same way. v1's average kept rising slowly to about 274 by episode 5,000, so training v2 longer may add points.

The original v1 notebook, learning curve and write-up are kept unchanged in [`v1_original/`](v1_original/).

## What changed

v1 learned correctly. Its target network was updated, and it reached a training average above 200. The changes in v2 are about measuring and keeping the result:

**1. A real test.** The best saved model plays 100 games with no random moves. The notebook records how each game ended and plays a random agent on the same games.

**2. The model is saved.** v1's only save line ran when the average reached 500:

```python
if np.mean(scores_on_100_episodes)>=500.0:
    ...
    torch.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')
```

The game is solved at 200, and v1's best average was 279, so nothing was ever saved. v2 saves the latest model every 100 episodes and keeps the best one.

**3. Testing during training.** Every 100 episodes the agent plays 50 test games. The best result decides which model to keep.

**4. The video always ends.** v1's video loop waited only for a landing or a crash. It ignored the game's 1,000-step time limit, so a hovering lander would never stop the loop. v2 stops on either.

[CHANGES.md](CHANGES.md) lists every change, including two ideas I tested and dropped because they made results worse.

## How v2 works

- **Game:** `LunarLander-v3`, 8 numbers describing the lander, 4 actions (do nothing, fire the left, main or right engine). An episode ends on a landing, a crash or the 1,000-step limit.
- **Network:** 8 → 64 → 64 → 4, fully connected with ReLU. It outputs one Q-value per action.
- **Learning:** experience replay (100,000 steps), a batch of 100 every 4 steps, mean-squared-error loss, Adam (learning rate 5e-4), discount 0.99.
- **Target network:** a second copy of the network that slowly follows the main one (soft update, tau = 1e-3).
- **Exploration:** epsilon falls from 1.0 to 0.01, multiplied by 0.995 after each episode.
- **Testing:** 50 games with no random moves every 100 episodes; the best model is saved. The final test is 100 different games.

| Hyperparameter | Value |
|---|---|
| Episodes | 2,000 |
| Learning rate | 5e-4 |
| Mini-batch size | 100 |
| Discount factor (gamma) | 0.99 |
| Replay memory | 100,000 steps |
| Learn every | 4 steps |
| Soft update (tau) | 1e-3 |
| Epsilon | 1.0 → 0.01, × 0.995 per episode |
| Test games during training / final test | 50 / 100 |

## Run it

**Train in Colab:** use the badge above. A GPU isn't needed; this small network trained in 12 minutes on a CPU runtime. The notebook saves checkpoints and results to `MyDrive/lunar-lander-dqn` on your Google Drive. If Colab disconnects, rerun the cells above the training cell, set `RESUME = True` and run it to continue.

**Score the trained model without training:**

```bash
pip install swig "gymnasium[box2d]" torch numpy
python v2_improved/evaluate.py             # the 100-game test above
python v2_improved/evaluate.py --random    # random agent on the same games
```

It takes under a minute on a CPU. The random agent's result changes slightly from run to run, because its moves are random.

## Files

```
├── README.md                     this page
├── CHANGES.md                    every change from v1 to v2, and what didn't work
├── v1_vs_v2_training.png         training average, v1 vs v2
├── v2_improved/
│   ├── dqn_lunar_lander_v2.ipynb     the notebook, with the full training log, results and video
│   ├── best_model.pth                trained weights (episode 1,900)
│   ├── evaluate.py                   scores the trained model, or a random agent
│   ├── final_results.json            the 100-game test: every score and how each game ended
│   ├── train_scores.csv              score of every training episode
│   ├── test_scores.csv               test average every 100 episodes
│   ├── learning_curve.png
│   ├── agent.gif                     one test game
│   └── agent.mp4                     the same game as a video
└── v1_original/                  v1, unchanged
    ├── README.md                     the original write-up
    ├── dqn_lunar_lander.ipynb
    ├── learning_curve.png
    ├── agent.mp4                     the video from the v1 notebook
    └── agent.gif                     the same video as a real-speed GIF
```

## What I learned

- A training average isn't a test. Training games are all different and include random moves. A saved model on a fixed set of games gives a number anyone can check.
- RL test scores are noisy. Picking the model from 10 test games chose a weaker one, so v2 uses 50. Even then, the chosen model scored 264.5 on the games used to pick it and 257.1 on 100 new ones. Picking the best of several noisy tests flatters the score, which is why the final test uses different games.
- Not every standard change helps. Huber loss with gradient clipping is common in DQN code, but in a test run it made learning much slower here, so v2 keeps v1's loss.
- Reporting failures matters: 2 crashes and 5 time-outs out of 100 say more about the agent than one average.

## Next steps

1. Train longer. v1's training average rose about 20 points between episodes 2,000 and 5,000.
2. Try Double DQN, which reduces the overestimated Q-values standard DQN is known for.
3. Train with several random seeds and report the spread, since one run can be lucky or unlucky.

## References

- Mnih et al., 2015. [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236). *Nature* 518. The DQN algorithm: experience replay and a target network.
- Patterson, Neumann, White and White, 2023. [Empirical Design in Reinforcement Learning](https://arxiv.org/abs/2304.01315). arXiv:2304.01315. A guide to sound RL experiments. Its Lunar Lander example shows how an untuned DQN baseline can mislead, and why results should be compared with a random agent.
- Gymnasium documentation: [Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/). The rules, including the 200-point "solved" score and the 1,000-step limit.

## Credits

- v1 follows the course "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" by Hadelin de Ponteves and Kirill Eremenko on Udemy.
- I used Claude (Anthropic's AI assistant) to help plan and write v2. I trained v2 in Colab, and every v2 result on this page comes from that run and its saved model.
