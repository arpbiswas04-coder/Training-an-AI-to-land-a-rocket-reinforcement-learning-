# RocketLab

A reinforcement learning project that trains a PPO agent to land a rocket in Gymnasium's `LunarLander-v3`, experiments with reward shaping, and presents recorded model flights in a static web dashboard.

The dashboard focuses on playback, telemetry, rewards, and episode outcomes. This README explains the architecture, learning process, experiments, data pipeline, and deployment.

## Contents

- [Clone and run](#clone-and-run)
- [Architecture](#architecture)
- [How the agent works](#how-the-agent-works)
- [Training flow](#training-flow)
- [Reward shaping experiments](#reward-shaping-experiments)
- [Export and playback flow](#export-and-playback-flow)
- [Start the dashboard](#start-the-dashboard)
- [Project structure](#project-structure)
- [What viewers are seeing](#what-viewers-are-seeing)
- [Setup and manual training](#setup-and-manual-training)
- [Manual training and refresh](#manual-training-and-refresh)
- [Deploy to Vercel](#deploy-to-vercel)
- [Deploy to Render](#deploy-to-render)
- [Verification](#verification)
- [Troubleshooting](#troubleshooting)

## Clone and run

### 1. Get the code

Install Git and Python 3.11 or newer, then open a terminal in the folder where you want to keep the project:

```bash
git clone https://github.com/arpbiswas04-coder/Training-an-AI-to-land-a-rocket-reinforcement-learning-.git Rocket
cd Rocket
```

The destination name `Rocket` keeps the local folder name short. Run all following commands from that folder.

### 2. View the included dashboard

The repository includes the 20 exported flight recordings. You can view them immediately without installing the machine-learning libraries or downloading model weights:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory frontend
```

On systems where Python is named `python3`, use `python3` instead. Open **http://127.0.0.1:8000**. Keep the terminal running; press Ctrl+C to stop. The dashboard is a replay of recorded inference, not live training.

### 3. Set up Python for training or exporting new flights

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe -m backend.cli check
```

On macOS/Linux:

```bash
python3 -m venv .venv
mkdir -p .venv/tmp
TMPDIR="$PWD/.venv/tmp" .venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m backend.cli check
```

Use the virtual environment's Python directly; activation is optional. All Python packages are installed in `.venv`, which can be deleted later. Depending on the platform, Box2D may require build tools if a compatible wheel is unavailable. Setup checks imports and environments; it does not start training.

### 4. Train a model manually

Trained weights and checkpoints are intentionally excluded from Git. A fresh clone has the dashboard recordings, but no `model.zip`. To create your own baseline model on Windows:

```powershell
.\.venv\Scripts\python.exe -m backend.cli train --mode baseline --steps 1000000 --seed 0
.\.venv\Scripts\python.exe -m backend.cli evaluate --model model/runs/baseline-seed0/model.zip --episodes 20
.\.venv\Scripts\python.exe -m backend.cli watch --model model/runs/baseline-seed0/model.zip
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. Training time and results depend on hardware and seed. If that run folder already exists, select a new seed or `--output` folder. A million steps is a starting budget, not a guaranteed landing score.

### 5. Publish your model's results to the dashboard

After training finishes:

```powershell
.\.venv\Scripts\python.exe -m backend.export_dashboard --model model/runs/baseline-seed0/model.zip --episodes 20
```

Refresh the browser to load the new exported flights. This command runs inference only. For hosting, follow the [Vercel](#deploy-to-vercel) or [Render](#deploy-to-render) instructions below. Include the refreshed `frontend/data` files in the repository before deployment.

### Get future code updates

```bash
git pull --ff-only
```

Commit or otherwise preserve any local code/export changes before updating. After pulling dependency changes, rerun the setup command for your operating system.

## Architecture

The project has two separate runtimes: Python on the developer's machine for simulation and training, and JavaScript in a viewer's browser for replay. The `backend/` directory contains local tools, not a running HTTP API. Model weights are never needed by the hosted dashboard.

```mermaid
flowchart LR
    subgraph Local[Local Python environment]
        CLI[backend/cli.py] --> ENV[Gymnasium LunarLander-v3]
        ENV --> WRAP[Optional reward wrapper]
        WRAP --> PPO[Stable-Baselines3 PPO]
        PPO --> MODEL[model/runs: weights and checkpoints]
        PPO --> LOGS[Training CSV logs]
        MODEL --> EXPORT[backend/export_dashboard.py]
        LOGS --> EXPORT
        EXPORT --> EVAL[Original-reward simulation]
    end
    EVAL --> ASSETS[frontend/data: MP4, JSON, posters]
    ASSETS --> HOST[Vercel or Render static hosting]
    UI[HTML, CSS, JavaScript] --> HOST
    HOST --> BROWSER[Browser dashboard]
```

| Component | Responsibility |
| --- | --- |
| Gymnasium + Box2D | Rocket physics, observations, actions, original reward, termination |
| Stable-Baselines3 + PyTorch | PPO training, neural networks, saved-policy inference |
| `backend/rewards.py` | Additional training rewards for the four experiments |
| `backend/cli.py` | Explicit commands for training, evaluation, playback, recording, checks |
| `backend/export_dashboard.py` | Deterministic inference, video encoding, telemetry, and dashboard manifest |
| `model/runs/` | Weights, checkpoints, configuration, CSV logs, evaluation reports |
| `frontend/` | Static replay interface and published flight recordings |
| `scripts/validate-site.mjs` | Deployment-time asset and telemetry consistency checks |

The frontend uses plain HTML, CSS, JavaScript, SVG charts, and the browser's video player. No frontend dependencies, database, authentication service, or inference server are required.

## How the agent works

### Observations

Every simulation step provides eight values. The policy does not receive screenshots.

| Index | Observation | Meaning |
| --- | --- | --- |
| 0 | `x` | Horizontal position relative to the landing pad |
| 1 | `height` | Vertical position relative to the pad |
| 2 | `vx` | Horizontal velocity; negative means left |
| 3 | `vy` | Vertical velocity; negative means descending |
| 4 | `tilt` | Angle in radians; zero is upright |
| 5 | `spin` | Angular velocity in the environment's observation scale |
| 6 | `left_leg` | Left leg contact: 0 or 1 |
| 7 | `right_leg` | Right leg contact: 0 or 1 |

Position and velocity values use Gymnasium's observation scales; they should not be interpreted directly as meters or meters per second. The dashboard shows signed numeric values and bars representing their magnitudes.

### Actions

| Action | Engine command |
| --- | --- |
| 0 | Coast; no engine |
| 1 | Fire the left orientation engine |
| 2 | Fire the main engine |
| 3 | Fire the right orientation engine |

The environment advances at 50 simulation steps per second of playback. The default episode time limit is 1,000 steps. An episode can finish earlier because the lander crashes, leaves the permitted area, or comes to rest.

### Neural network

The implementation uses PPO's `MlpPolicy`. It has separate policy and value branches, each with two hidden layers of 64 units. The policy produces a distribution over four actions; the value branch estimates future discounted return and supports training.

```mermaid
flowchart LR
    OBS[Eight observation values] --> PI1[Policy: 64 units]
    PI1 --> PI2[Policy: 64 units]
    PI2 --> DIST[Four action logits]
    DIST --> ACT[Choose one action]
    OBS --> VF1[Value: 64 units]
    VF1 --> VF2[Value: 64 units]
    VF2 --> VALUE[Estimated state value]
```

During training, PPO samples actions from its policy. For watching, evaluation, and export, the code uses `deterministic=True`, selecting the policy's preferred action. Environment seeds still change the initial conditions.

### PPO learning

PPO means Proximal Policy Optimization. It collects experience, estimates which actions performed better or worse than expected, and updates the policy using a clipped objective that discourages excessively large probability changes. A value loss trains the return estimate. Rewards guide the behavior; no hand-written landing controller is provided to the agent.

The configured training settings are CPU execution, a default seed of 0, a default requested budget of 1,000,000 steps, a discount factor of 0.99, and one PyTorch thread by default. Other PPO settings use the installed Stable-Baselines3 version's defaults. Dependencies are recorded in `requirements.txt` and `requirements-lock.txt`.

## Training flow

```mermaid
flowchart TD
    START[Run the train command manually] --> CONFIG[Choose reward mode, seed, and step budget]
    CONFIG --> DIR[Create a new output directory]
    DIR --> RESET[Reset LunarLander]
    RESET --> OBS[Read eight observations]
    OBS --> ACTION[Sample an action from the policy]
    ACTION --> STEP[Advance physics and compute reward]
    STEP --> WRAPPER[Apply the selected reward experiment]
    WRAPPER --> BUFFER[Store transition in the rollout buffer]
    BUFFER --> FULL{Rollout buffer ready?}
    FULL -- Yes --> UPDATE[Estimate advantages and update PPO]
    FULL -- No --> END{Episode finished?}
    UPDATE --> BUDGET{Training budget reached?}
    BUDGET -- No --> END
    END -- Yes --> RESET
    END -- No --> OBS
    BUDGET -- Yes --> SAVE[Save model.zip and logs]
```

The diagram summarizes the loop; Stable-Baselines3 manages rollout collection, episode resets, and optimization internally. PPO finishes complete rollouts, so the final step count can exceed the requested budget slightly.

Every 50,000 steps, the training callback saves a checkpoint. Normal completion saves `model.zip`; Ctrl+C saves `interrupted.zip`. Existing run directories are refused to prevent accidental overwrites. The CLI currently starts fresh training runs; it does not provide a resume-training command.

## Reward shaping experiments

### Original environment reward

The built-in reward measures changes in position quality: distance to the pad, speed, tilt, and leg contact. A useful description of its position score is:

```text
position_score = -100 * sqrt(x² + height²)
                 -100 * sqrt(vx² + vy²)
                 -100 * abs(tilt)
                 +10 * left_leg + 10 * right_leg

ordinary_step_reward = change_in_position_score - engine_cost
```

The main engine costs 0.3 per firing step; a side engine costs 0.03. Terminal reward handling uses +100 for coming to rest and -100 for a crash or leaving bounds. The episode score is the sum of step rewards. The actual implementation is supplied by Gymnasium; the project adds wrappers without modifying its physics.

### Custom modes

| Mode | Added reward | Purpose |
| --- | --- | --- |
| `baseline` | None; wrapper bypassed | Establish original-reward performance |
| `time` | -0.03 each step | Make waiting slightly costly |
| `hover` | +1 when `abs(tilt) < 0.2` and `sqrt(vx² + vy²) < 0.25` | Deliberately create a repeatable bonus that may reward hovering |
| `fixed` | -0.03 plus a discounted change in potential | Reward progress and penalize delay |

The fixed mode uses:

```text
Phi(s) = -10 * (sqrt(x² + height²) + sqrt(vx² + vy²) + abs(tilt))
added_reward = -0.03 + 0.99 * Phi(next_state) - Phi(current_state)
```

For a true terminal state, the next potential is zero. At a time-limit truncation, the wrapper retains the next-state potential because PPO bootstraps from the final observation. The shaping discount and PPO discount both equal 0.99. The time charge deliberately changes the objective toward shorter episodes.

The hover bonus illustrates **reward hacking**: a policy can earn the reward without accomplishing the intended landing. Hovering is not guaranteed to emerge in every training run. The fixed mode is a proposed correction to test, not a measured improvement in the included baseline results.

### Fair comparison

Always evaluate with the custom wrapper off. Training rewards across modes are not directly comparable because they contain different bonuses and penalties. Use the same evaluation seeds, inspect flight videos, and repeat training with multiple seeds. A score of at least 200 and a physical landing are separate measurements.

## Export and playback flow

```mermaid
flowchart TD
    MODEL[Load an existing model.zip] --> SEED[Reset the original environment with an evaluation seed]
    SEED --> FIRST[Capture initial frame and observation]
    FIRST --> PREDICT[Predict an action without learning]
    PREDICT --> STEP[Advance one physics step]
    STEP --> CAPTURE[Capture frame, observation, action, reward, and total]
    CAPTURE --> DONE{Episode finished?}
    DONE -- No --> PREDICT
    DONE -- Yes --> FILES[Write MP4, telemetry JSON, and poster]
    FILES --> MORE{More episodes?}
    MORE -- Yes --> SEED
    MORE -- No --> MANIFEST[Write manifest with results and training history]
    MANIFEST --> FETCH[Browser loads manifest and selected flight]
    FETCH --> VIDEO[Play or seek the video]
    VIDEO --> FRAME[Map video time to frame index]
    FRAME --> UI[Update observations, action, and cumulative reward]
```

Export never calls `learn()`. Every rollout uses the original reward. Frame zero contains the initial observation, zero reward, and `action: null`. Later samples contain the action that produced the displayed state, the reward for that transition, and the cumulative score.

The browser selects a sample using `floor(video.currentTime * fps)`, clamped to the available samples. Changing playback speed changes how fast the recording is shown, not the original simulation or its score. Selecting another flight loads that episode's telemetry and video; it does not generate a new simulation.

### Exported data

| File | Contents |
| --- | --- |
| `frontend/data/manifest.json` | Schema version, export time, FPS, model metadata and SHA-256, aggregate results, episode asset paths, training curve |
| `frontend/data/flights-*/episode-XX.mp4` | Encoded 600 × 400 flight at the environment's frame rate |
| `frontend/data/flights-*/episode-XX.jpg` | Initial-frame poster |
| `frontend/data/flights-*/episode-XX.json` | One telemetry sample per video frame |

A telemetry sample has this structure:

```json
{
  "obs": [0.02, 0.8, -0.1, -0.2, 0.03, 0.01, 0, 0],
  "action": 2,
  "reward": 1.25,
  "total": 18.5
}
```

These values are illustrative. The published JSON files contain measured rollout data. The evaluation chart plots each episode's original return. The training chart reads `rollout/ep_rew_mean` against `time/total_timesteps` from `progress.csv`; that metric summarizes recent training episodes rather than held-out evaluation performance.

## Start the dashboard

From PowerShell:

```powershell
# From the cloned Rocket folder
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1 --directory frontend
```

Open **http://127.0.0.1:8000** in your browser. Keep the terminal open; Ctrl+C stops the server. If that port is occupied, use `8001` in both places. Opening `index.html` directly will not work because the dashboard fetches JSON over HTTP.

The web interface needs no npm packages. The Python packages remain inside `.venv`.

## Project structure

```text
Rocket/
├── frontend/                 Website: deploy this folder
│   ├── index.html            Dashboard layout
│   ├── styles.css            Responsive styling
│   ├── app.js                Playback, telemetry, charts, controls
│   ├── icon.svg
│   └── data/                 Exported videos, telemetry, and manifest
├── backend/                  Local Python simulation tools
│   ├── cli.py                Train, watch, evaluate, record, check
│   ├── rewards.py            Baseline/time/hover/fixed reward experiments
│   └── export_dashboard.py   Export model flights for the website
├── model/
│   └── runs/baseline-seed0/   Your existing model, logs, and checkpoints
├── tests/                    Reward tests and model/video smoke check
├── scripts/validate-site.mjs  Validate website recordings before deployment
├── docs/TRAINING.md           Full manual training guide
├── vercel.json               Vercel static deployment settings
├── render.yaml               Render static site blueprint
├── setup.ps1                 Install Python dependencies inside .venv
├── requirements*.txt         Package versions
└── rocket.py                 Compatibility entry point for old commands
```

`rocket.py` is a compatibility entry point that redirects old `--model runs/...` paths to `model/runs/...` when the old path no longer exists. New commands should use `python -m backend.cli` and the paths below.

## What viewers are seeing

- 20 actual policy rollouts, starting at seeds 10000–10019, with no custom reward wrapper.
- Frame-synchronized video, cumulative reward, eight observations, and the engine action that produced each frame. Observations use Gymnasium's units, not meters or meters per second. Bar lengths show magnitudes; numeric signs show direction.
- Play/pause, reset, next flight, episode selection, seeking, and 0.5×/1×/2× playback speed.
- Original evaluation rewards and a separate chart of the actual training log's rolling mean reward.
- Physics-based outcomes: landed, crashed, out of bounds, or time limit. The 200-point score threshold is shown separately from landing outcome.

**This is recorded model inference, not live training or a new simulation in the browser.** Python runs locally to export flights; the browser plays the results. This keeps deployment simple and avoids a hosted PyTorch/Box2D server. There is no public training endpoint, backend service, API key, or database to configure.

The included baseline export has the following measured results:

| Metric | Result |
| --- | --- |
| Evaluation seeds | 10000–10019 |
| Episodes | 20 |
| Mean original reward | 208.84 |
| Population standard deviation | 82.88 |
| Episodes scoring at least 200 | 16 / 20 (80%) |
| Physical landings | 16 |
| Crashes | 3 |
| Time-limit episodes | 1 |

This is a single model evaluated on 20 seeds, not evidence of reliability across training seeds. Only the baseline is represented in the included export; the other reward modes require separate manual training and evaluation. Exact reproducibility can depend on library versions and platform.

## Setup and manual training

Requirements: Python 3.11 or newer supported by the pinned dependencies. Node.js is used only by the static asset validator; no npm install is needed. Run commands from the repository root. On macOS/Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

```powershell
# Windows: create the local environment and install requirements
powershell -ExecutionPolicy Bypass -File .\setup.ps1

# Watch an untrained random-action flight
.\.venv\Scripts\python.exe -m backend.cli random --episodes 3

# Start a NEW baseline run manually; use a seed/output folder not already present
.\.venv\Scripts\python.exe -m backend.cli train --mode baseline --steps 1000000 --seed 1

# Other experiments: each command starts fresh training
.\.venv\Scripts\python.exe -m backend.cli train --mode time --steps 1000000 --seed 1
.\.venv\Scripts\python.exe -m backend.cli train --mode hover --steps 1000000 --seed 1
.\.venv\Scripts\python.exe -m backend.cli train --mode fixed --steps 1000000 --seed 1
```

Setup and checks do not start training. The setup script installs into `.venv`, disables the pip download cache, and places temporary installation files inside `.venv/tmp`. The lock file records the original installed package versions; setup installs the top-level pins in `requirements.txt`.

Each run creates `model/runs/<mode>-seed<seed>/` containing:

| Artifact | Purpose |
| --- | --- |
| `config.json` | Requested CLI settings |
| `episodes.monitor.csv` | Episode rewards, lengths, and timing |
| `progress.csv` | PPO training metrics |
| `checkpoints/ppo_*_steps.zip` | Periodic policy checkpoints |
| `model.zip` | Completed model |
| `interrupted.zip` | Model saved if interrupted with Ctrl+C |

The complete training configuration is stored in the model archive; `config.json` records command arguments rather than every Stable-Baselines3 default. Model weights and checkpoints are excluded from Git by default. A fresh Git clone can display the committed recordings, but requires locally supplied weights or a new training run to export additional flights.

## Manual training and refresh

Training still starts only when you explicitly run `train`:

```powershell
# New experiment, run manually
.\.venv\Scripts\python.exe -m backend.cli train --mode time --steps 1000000 --seed 0

# Watch or evaluate the existing trained model
.\.venv\Scripts\python.exe -m backend.cli watch --model model/runs/baseline-seed0/model.zip
.\.venv\Scripts\python.exe -m backend.cli evaluate --model model/runs/baseline-seed0/model.zip --episodes 20

# Refresh the website from an existing model (inference only, no learning)
.\.venv\Scripts\python.exe -m backend.export_dashboard --model model/runs/baseline-seed0/model.zip --episodes 20
```

The export updates `frontend/data/manifest.json` after all flights have completed. Each export creates a new `flights-*` directory, so partial exports do not replace the currently working manifest. Old export directories can be removed manually once they are no longer referenced by the manifest or in use by viewers. Commit the refreshed frontend data and redeploy to update the public website. Export uses trusted, locally generated Stable-Baselines3 model files only.

See [the training guide](docs/TRAINING.md) for all four reward experiments and recording commands.

## Deploy to Vercel

1. Put this project in a Git repository and push it to your chosen Git host. Keep `.venv` and `model/runs` excluded; `frontend/data` **must be included**.
2. Import the repository in Vercel. Use the repository root as the Root Directory, and select the **Other** framework preset.
3. The included `vercel.json` sets the build command to `node scripts/validate-site.mjs`, the output directory to `frontend`, and skips dependency installation. No environment variables are needed.
4. Deploy. The build check rejects missing recordings or inconsistent telemetry.

Vercel serves the exported static files; it does not run the Python scripts. `.vercelignore` excludes local Python packages and models from CLI uploads too. See [Vercel build configuration](https://vercel.com/docs/builds/configure-a-build).

## Deploy to Render

Use **New → Blueprint**, connect the repository, and select the included `render.yaml`. It declares a static site named `rocket-lab`.

Alternatively, create a **Static Site** with these settings:

| Setting | Value |
| --- | --- |
| Root directory | Repository root (leave blank) |
| Build command | `node scripts/validate-site.mjs` |
| Publish directory | `frontend` |

Do not create a Python web service for this version. See [Render's Blueprint reference](https://render.com/docs/blueprint-spec). The hosting files are prepared; no public deployment or account changes have been made.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m backend.cli check
.\.venv\Scripts\python.exe -m tests.smoke_check
node --check frontend/app.js
node scripts/validate-site.mjs
```

The smoke check uses an untrained policy for save/load and video checks; it never calls learning. Browser checks cover playback, pause, reset, speed, flight selection, reward chart tabs, completed-flight outcomes, and mobile layout.

## Recover disk space

Delete `.venv` after closing project Python processes to remove all installed Python dependencies. The exported website keeps working independently. Keep `model/runs` if you want to retain your trained weights and checkpoints. Run `setup.ps1` to recreate the environment later.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Dashboard cannot load recordings | Serve `frontend` over HTTP, not `file://`; include `frontend/data` in deployment |
| Video missing but page loads | Check that every manifest-referenced MP4 was committed and published |
| Existing run directory error | Choose a new `--seed` or `--output` path; avoid overwriting earlier experiments |
| Model file missing after cloning | Model files are ignored by Git; supply trusted weights or train manually |
| No training curve | Keep the model's `progress.csv` beside its weights before exporting |
| Port already in use | Choose another port for the local HTTP server |
| Box2D or rendering import fails | Recreate `.venv` with a supported Python version, then run setup and `backend.cli check` |
| High training reward but poor landings | Evaluate original rewards, inspect recordings, and compare multiple training seeds |

## References

- [Project guide: training an AI to land a rocket](https://docs.google.com/document/d/1ZRb6rnFXx0_B_YsEMk3RJpMctR2w6rzyRJn8D-dL8VY/mobilebasic)
- [Gymnasium Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [Stable-Baselines3 examples](https://stable-baselines3.readthedocs.io/en/master/guide/examples.html)
