# What changed from v1 to v2, and why

[`v1_original/dqn_lunar_lander.ipynb`](v1_original/dqn_lunar_lander.ipynb) is the original notebook from the course (v1). [`v2_improved/dqn_lunar_lander_v2.ipynb`](v2_improved/dqn_lunar_lander_v2.ipynb) is the improved version (v2). v1 is kept unchanged so the two can be compared.

Unlike my Ms. Pac-Man project, v1 here had no broken learning rule: its target network was updated correctly and it learned to land. The network, the loss, the soft target update and the exploration schedule are the same in v2. What changed is how the agent is tested, saved and recorded.

## Did it work?

| | v1 | v2 |
|---|---|---|
| Reported score | 274: average of the last 100 training episodes | 257: best saved model, 100 test games, no random moves |
| How the test games ended | Not recorded | 93 landed, 2 crashed, 5 timed out |
| Random agent on the same games | Not measured | -191 |
| Training average at episode 2,000 | 254.5 | 254.9 |
| Model saved | No | Yes |

The two headline scores measure different things, and the training averages match, as expected for the same learning rule. The [README](README.md) explains this and has both videos and the learning curves.

## The main changes

**1. The score is now a real test.** v1 reported its training average, the mean of the last 100 training episodes. Those games were all different and still had 1% random moves. v2 tests the best saved model on 100 fixed games with no random moves, records how each game ended (landed, crashed or timed out), and plays a random agent on the same 100 games for comparison. Every score is saved in `final_results.json`.

**2. The trained model is saved.** v1 saved the model only when the training average reached 500:

```python
if np.mean(scores_on_100_episodes)>=500.0:
    ...
    torch.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')
```

This game is solved at 200, and v1's training average never got near 500 (its best was 279), so nothing was ever saved. v2 saves the latest model every 100 episodes and keeps the best one, to Google Drive.

**3. Testing during training picks the model to keep.** Every 100 episodes the agent plays 50 test games with no random moves. The final test uses 100 different games, so the final score isn't flattered by that choice.

**4. The video always ends.** v1's video loop stopped only when the game reported a landing or a crash:

```python
state, reward, done, _, _ = env.step(action.item())
```

That `done` is the game's `terminated` flag. The 1,000-step time limit comes back as a separate `truncated` flag, which v1 ignored. A lander that hovers without touching down never terminates, so the loop would never end. v2 stops on `terminated or truncated`.

## Other changes

| Area | v1 | v2 | Why |
|---|---|---|---|
| Replay memory | Python list; `del self.memory[0]` once full | Fixed-size arrays that wrap around | Deleting the first item shifts all 100,000 items on every step |
| Target network at the start | Equal to the main network only because both were built with `seed=42` | Copied from the main network directly | Doesn't depend on a seed trick |
| Seeding | Network only | Python, NumPy, PyTorch and every game reset | Runs can be repeated |
| Episodes | 5,000 (about 38 min) | 2,000 (12 min) | v1's log shows most of the learning happens early: its average was 241 at episode 1,000, 254 at 2,000 and 274 at 5,000. Training longer may add about 20 points |
| Hard-coded values | Batch size `100` and learn-every `4` written inside `Agent` | Taken from the hyperparameters | One place to change them |
| Install cell | Also installed the Atari games | Only `gymnasium[box2d]` | This game doesn't use Atari |
| Unused imports | `autograd`, `Variable`, `namedtuple` | Removed | Not used |
| Score files | None | `train_scores.csv`, `test_scores.csv` | The learning curve can be checked against the raw scores |
| Disconnects | Start over | `RESUME = True` continues from the last checkpoint | Colab sessions can drop |
| Video | Agent at the end of training, saved at 30 fps (0.6× speed), resized with a warning | Best saved model, real speed (50 fps), no resize; a half-size GIF for the README | Shows the model that was tested |

## What I tried that didn't help

I tested two more changes with single 2,000-episode runs on a CPU before the final run. Both were dropped.

- **Huber loss with gradient clipping**, which is common in DQN code. With it, the 100-episode training average was about 160 at episode 1,200. With v1's mean-squared-error loss it was 234. v2 keeps v1's loss.
- **10 test games to pick the best model.** That was too noisy. The model it kept scored 240 on the 100-game final test, while the model at the end of training scored 264. v2 uses 50 test games.

## Testing

v2 was run end to end on a CPU before the full run: every cell, the checkpoints, score files, learning curve and video, and resuming from a checkpoint. The full run's log, results and video are saved in the v2 notebook. `v2_improved/evaluate.py` reproduces the final test exactly from `best_model.pth`.

## How this was done

I used Claude (Anthropic's AI assistant) to help plan the changes and write the v2 notebook. I ran the training in Colab, and the v1 notebook is kept unchanged so the before and after can be compared.
