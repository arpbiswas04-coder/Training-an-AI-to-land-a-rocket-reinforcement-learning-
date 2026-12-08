"""Check model save/load and video encoding with an UNTRAINED policy."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(sys.prefix) / 'cache' / 'matplotlib'))
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo
from backend.rewards import make_env
import imageio_ffmpeg


def main():
    temporary_root = Path(sys.prefix) / 'tmp'
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
        root = Path(directory)
        env = make_env()
        try:
            model = PPO('MlpPolicy', env, device='cpu', seed=0)
            model.save(root / 'untrained')
            model = PPO.load(root / 'untrained', device='cpu')
        finally:
            env.close()
        env = RecordVideo(make_env(render_mode='rgb_array'), str(root / 'video'),
                          episode_trigger=lambda _: True, disable_logger=True)
        try:
            obs, _ = env.reset(seed=0)
            for _ in range(1000):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(int(action))
                if terminated or truncated:
                    break
        finally:
            env.close()
        videos = list((root / 'video').glob('*.mp4'))
        assert len(videos) == 1 and videos[0].stat().st_size > 1000
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i',
                        str(videos[0]), '-f', 'null', '-'], check=True)
    print('PASS: untrained PPO save/load, prediction, complete episode, and MP4 encoding/decoding. No learning performed.')


if __name__ == '__main__':
    main()
