"""Export real policy rollouts as a portable, static dashboard. Never trains."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(Path(sys.prefix) / 'cache' / 'matplotlib'))
import imageio_ffmpeg
import numpy as np
from PIL import Image
from stable_baselines3 import PPO
import torch
from backend.rewards import make_env

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False), encoding='utf-8')


def export(model_path, output, episodes=20, seed=10000):
    torch.set_num_threads(1)
    model = PPO.load(model_path, device='cpu')
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    # New export directory: old assets remain valid if a viewer is playing them.
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix='flights-', dir=output))
    env = make_env(render_mode='rgb_array')
    fps = env.metadata['render_fps']
    flights = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            samples = [dict(obs=[round(float(v), 5) for v in obs], action=None, reward=0, total=0)]
            total = 0.0
            video_name = f'episode-{episode + 1:02}.mp4'
            writer = imageio_ffmpeg.write_frames(str(batch / video_name), (600, 400), fps=fps,
                codec='libx264', quality=7, macro_block_size=1,
                output_params=['-movflags', '+faststart'])
            writer.send(None)
            try:
                frame = env.render()
                writer.send(frame)
                Image.fromarray(frame).save(batch / f'episode-{episode + 1:02}.jpg')
                while True:
                    action = int(model.predict(obs, deterministic=True)[0])
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    samples.append(dict(obs=[round(float(v), 5) for v in obs], action=action,
                                        reward=round(float(reward), 5), total=round(float(total), 5)))
                    writer.send(env.render())
                    if terminated or truncated:
                        break
            finally:
                writer.close()
            # Physics-based outcome, distinct from the >=200 reward criterion.
            lander = env.unwrapped
            outcome = ('Time limit' if truncated else 'Crashed' if lander.game_over
                       else 'Out of bounds' if abs(float(obs[0])) >= 1
                       else 'Landed' if not lander.lander.awake else 'Ended')
            data_name = f'episode-{episode + 1:02}.json'
            write_json(batch / data_name, samples)
            flights.append(dict(id=episode + 1, seed=seed + episode, reward=round(float(total), 5),
                                steps=len(samples)-1, outcome=outcome, solved=bool(total >= 200),
                                video=f'data/{batch.name}/{video_name}',
                                poster=f'data/{batch.name}/episode-{episode + 1:02}.jpg',
                                telemetry=f'data/{batch.name}/{data_name}'))
            print(f'Exported episode {episode + 1}/{episodes}: {total:.2f} / {outcome}', flush=True)
    finally:
        env.close()
    history = []
    progress = model_path.parent / 'progress.csv'
    if progress.exists():
        with progress.open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                if row.get('time/total_timesteps') and row.get('rollout/ep_rew_mean'):
                    history.append(dict(step=int(float(row['time/total_timesteps'])),
                                        reward=round(float(row['rollout/ep_rew_mean']), 3)))
    config_file = model_path.parent / 'config.json'
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    scores = [flight['reward'] for flight in flights]
    manifest = dict(schema=1, generatedAt=datetime.now(timezone.utc).isoformat(), fps=fps,
                    model=dict(name=model_path.parent.name, sha256=digest, algorithm='PPO',
                               rewardMode=config.get('mode', 'unknown'), trainingSteps=config.get('steps'),
                               device='CPU', network='8 → 64 → 64 → 4'),
                    evaluation=dict(count=len(scores), mean=round(float(np.mean(scores)), 2),
                                    std=round(float(np.std(scores)), 2),
                                    solvedRate=round(sum(score >= 200 for score in scores)/len(scores)*100, 1)),
                    episodes=flights, training=history)
    temporary = output / 'manifest.next.json'
    write_json(temporary, manifest)
    temporary.replace(output / 'manifest.json')
    print(f'Dashboard ready: {output / "manifest.json"}. No training performed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'model/runs/baseline-seed0/model.zip')
    parser.add_argument('--output', type=Path, default=ROOT / 'frontend/data')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=10000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    export(args.model, args.output, args.episodes, args.seed)
