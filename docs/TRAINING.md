# Rocket: learning to land with PPO

Based on [your project guide](https://docs.google.com/document/d/1ZRb6rnFXx0_B_YsEMk3RJpMctR2w6rzyRJn8D-dL8VY/mobilebasic). This project uses LunarLander-v3, its eight observations and four discrete actions, and Stable-Baselines3 PPO with two 64-unit layers. It runs on CPU. No training runs automatically during setup or checks.

## 1. Setup

Open PowerShell in `D:\Rocket`. Python 3.11 is installed on this machine.

```powershell
cd D:\Rocket
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Calling the virtual environment's Python directly avoids activation and permanent execution-policy changes. Packages, including PyTorch, Box2D and the video encoder, live in `.venv`. Setup disables pip's download cache and puts temporary installation files inside `.venv\tmp`. No global package installation is needed. `requirements.txt` pins the main packages; `requirements-lock.txt`, when present, records all installed versions.

## 2. Watch random actions fail

```powershell
.\.venv\Scripts\python.exe -m backend.cli random --episodes 3
```

Each attempt prints the labeled initial observation: x, height, sideways speed, vertical speed, tilt, spin, and left/right leg contact. To check physics without a window, add `--headless`.

## 3. Train manually

Run these yourself, one at a time. Start with baseline and inspect it before moving through the experiments.

```powershell
.\.venv\Scripts\python.exe -m backend.cli train --mode baseline --steps 1000000 --seed 0
.\.venv\Scripts\python.exe -m backend.cli train --mode time --steps 1000000 --seed 0
.\.venv\Scripts\python.exe -m backend.cli train --mode hover --steps 1000000 --seed 0
.\.venv\Scripts\python.exe -m backend.cli train --mode fixed --steps 1000000 --seed 0
```

Every command trains a fresh policy. Watch `ep_rew_mean`; shaped training scores cannot be compared directly across reward modes. PPO collects complete rollouts, so the final step count can slightly exceed the requested budget. Runtime depends on the CPU; a million steps is a starting budget, not a promise of successful landing.

Models go to `model/runs/<mode>-seed<seed>/model.zip`, episode records to `episodes.monitor.csv`, and learning metrics to `progress.csv`. Checkpoints are saved every 50,000 steps. Ctrl+C saves `interrupted.zip`. Existing run folders are refused to protect results: choose another `--seed` or a new `--output model/runs/my-run`.

## 4. Watch, evaluate, record

```powershell
.\.venv\Scripts\python.exe -m backend.cli watch --model model/runs/baseline-seed0/model.zip
.\.venv\Scripts\python.exe -m backend.cli evaluate --model model/runs/baseline-seed0/model.zip --episodes 20
.\.venv\Scripts\python.exe -m backend.cli record --model model/runs/baseline-seed0/model.zip --episodes 3
```

Repeat with `time-seed0`, `hover-seed0`, and `fixed-seed0`. Recording produces MP4 files under `videos/`. Evaluation writes a JSON report next to the model with mean, standard deviation, individual rewards, episode lengths, and time-limit flags. All playback, recording and evaluation use the original reward with the custom wrapper off. The target is an average of at least 200 over at least 10 episodes; use more episodes for stronger evidence. Report the fraction scoring 200 separately from physical landing success.

Evaluation uses the same default seeds beginning at 10000 for fair comparisons, distinct from the default training seed. Repeat training with `--seed 1` and `--seed 2` before drawing conclusions. Inspect videos: a high shaped training score can hide hovering. The hover exploit is an experiment and is not guaranteed to emerge in every run.

## 5. Reward experiments

Edit `backend/rewards.py` to experiment:

| Mode | Added reward |
| --- | --- |
| baseline | None |
| time | -0.03 each frame |
| hover | +1 each frame when absolute tilt <0.2 and speed magnitude <0.25; deliberately exploitable |
| fixed | -0.03 each frame plus discounted change in a potential based on distance, speed and tilt |

The fixed shaping uses `gamma * potential(next) - potential(previous)` with the same gamma (0.99) as PPO. True terminal states use zero potential; time-limit truncation preserves the potential for value bootstrapping. The small time charge deliberately changes the objective to penalize waiting. This is a proposed correction to validate, not a claim of measured improvement.

## Cleanup

Close running project Python processes, then delete `D:\Rocket\.venv` in File Explorer to recover the dependency space. Source code and results remain. `runs` and `videos` can also grow large; remove them separately only when you no longer want your trained models and clips. Run setup again to recreate the environment. The existing system Python is not part of `.venv` and stays installed.

## References

- [Gymnasium Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- [Stable-Baselines3 installation](https://stable-baselines3.readthedocs.io/en/master/guide/install.html)
- [Stable-Baselines3 examples](https://stable-baselines3.readthedocs.io/en/master/guide/examples.html)
