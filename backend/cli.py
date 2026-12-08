"""Run `python rocket.py --help`. Training only occurs in the train command."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

# Keep package runtime caches inside the disposable virtual environment.
os.environ.setdefault('MPLCONFIGDIR', str(Path(sys.prefix) / 'cache' / 'matplotlib'))
os.environ.setdefault('TORCH_HOME', str(Path(sys.prefix) / 'cache' / 'torch'))
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import numpy as np
from backend.rewards import MODES, make_env

LABELS = ('x', 'height', 'vx', 'vy', 'tilt', 'spin', 'left_leg', 'right_leg')


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Must be at least 1')
    return number


def check():
    import gymnasium
    import torch
    import stable_baselines3
    import moviepy
    from stable_baselines3.common.env_checker import check_env
    for mode in MODES:
        env = make_env(mode)
        try:
            check_env(env, warn=True)
        finally:
            env.close()
    env = make_env(render_mode='rgb_array')
    try:
        env.reset(seed=0)
        assert env.render().shape == (400, 600, 3)
    finally:
        env.close()
    print(f'OK: Gymnasium {gymnasium.__version__}, PyTorch {torch.__version__}, '
          f'SB3 {stable_baselines3.__version__}, MoviePy {moviepy.__version__}')
    print('All reward modes and RGB rendering passed. No training was run.')


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    import torch
    torch.set_num_threads(args.threads)
    folder = Path(args.output or f'model/runs/{args.mode}-seed{args.seed}')
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    env = Monitor(make_env(args.mode), str(folder / 'episodes'))
    model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=1,
                gamma=0.99, policy_kwargs={'net_arch': dict(pi=[64, 64], vf=[64, 64])})
    model.set_logger(configure(str(folder), ['stdout', 'csv']))
    callback = CheckpointCallback(save_freq=50_000, save_path=str(folder / 'checkpoints'), name_prefix='ppo')
    started = time.perf_counter()
    try:
        model.learn(total_timesteps=args.steps, callback=callback)
        model.save(folder / 'model')
    except KeyboardInterrupt:
        model.save(folder / 'interrupted')
        print('Interrupted model saved; training did not complete.')
    finally:
        env.close()
        print(f'Elapsed: {(time.perf_counter() - started) / 60:.1f} minutes. Outputs: {folder}')


def rollout(args):
    from stable_baselines3 import PPO
    from gymnasium.wrappers import RecordVideo
    evaluating = args.command == 'evaluate'
    if evaluating and args.episodes < 10:
        raise ValueError('Use at least 10 episodes for evaluation.')
    model = PPO.load(args.model, device='cpu') if args.command != 'random' else None
    rendering = 'rgb_array' if args.command == 'record' else ('human' if args.command == 'watch' or (args.command == 'random' and not args.headless) else None)
    # All rollouts use ORIGINAL rewards, including models trained with a wrapper.
    env = make_env(render_mode=rendering)
    if args.command == 'record':
        destination = Path(args.output or f'videos/{Path(args.model).parent.name}-{time.time_ns()}')
        destination.mkdir(parents=True, exist_ok=False)
        env = RecordVideo(env, str(destination), episode_trigger=lambda _: True, disable_logger=True)
    results = []
    try:
        for episode in range(args.episodes):
            seed = args.seed + episode
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            if args.command == 'random':
                print('Observation:', dict(zip(LABELS, map(float, obs))))
            total, frames = 0.0, 0
            while True:
                action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
                obs, reward, terminated, truncated, _ = env.step(action)
                total += reward
                frames += 1
                if terminated or truncated:
                    break
            results.append(dict(seed=seed, reward=float(total), frames=frames, terminated=bool(terminated), truncated=bool(truncated)))
            print(f'Episode {episode + 1}: original reward={total:.2f}, frames={frames}, time_limit={truncated}')
    finally:
        env.close()
    scores = [r['reward'] for r in results]
    report = dict(mean=float(np.mean(scores)), std=float(np.std(scores)), episodes=results)
    print(f'Original reward: {report["mean"]:.2f} +/- {report["std"]:.2f}; fraction >=200: {np.mean(np.array(scores) >= 200):.0%}')
    if evaluating:
        target = Path(args.output or f'{args.model}.evaluation.json')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'Evaluation saved: {target}')
    if args.command == 'record':
        print(f'Videos saved: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='Check imports, environments, and rendering without training')
    training = commands.add_parser('train', help='Explicitly start PPO training')
    training.add_argument('--mode', choices=MODES, default='baseline')
    training.add_argument('--steps', type=positive, default=1_000_000)
    training.add_argument('--seed', type=int, default=0)
    training.add_argument('--threads', type=positive, default=1)
    training.add_argument('--output')
    for name in ('random', 'watch', 'evaluate', 'record'):
        command = commands.add_parser(name)
        if name != 'random':
            command.add_argument('--model', required=True)
        command.add_argument('--episodes', type=positive, default=20 if name == 'evaluate' else 3)
        command.add_argument('--seed', type=int, default=10_000)
        if name == 'random':
            command.add_argument('--headless', action='store_true')
        if name in ('evaluate', 'record'):
            command.add_argument('--output')
    args = parser.parse_args()
    if args.command == 'check':
        check()
    elif args.command == 'train':
        train(args)
    else:
        rollout(args)


if __name__ == '__main__':
    main()
