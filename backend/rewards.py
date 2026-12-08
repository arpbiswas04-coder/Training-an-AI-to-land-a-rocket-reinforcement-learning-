"""Reward experiments; the baseline is always available for honest evaluation."""
import gymnasium as gym
import numpy as np

MODES = ('baseline', 'time', 'hover', 'fixed')


class RewardExperiment(gym.Wrapper):
    def __init__(self, env, mode, gamma=0.99, time_cost=0.03):
        super().__init__(env)
        if mode not in MODES:
            raise ValueError(f'Unknown reward mode: {mode}')
        self.mode, self.gamma, self.time_cost = mode, gamma, time_cost
        self.previous = None

    @staticmethod
    def potential(obs):
        # Improvement toward the pad, low velocity, and an upright posture.
        return -10.0 * (np.linalg.norm(obs[:2]) + np.linalg.norm(obs[2:4]) + abs(obs[4]))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        extra = 0.0
        if self.mode in ('time', 'fixed'):
            extra -= self.time_cost
        if self.mode == 'hover':
            # Intentionally flawed: pays repeatedly for being upright and slow.
            if abs(obs[4]) < 0.2 and np.linalg.norm(obs[2:4]) < 0.25:
                extra += 1.0
        current = self.potential(obs)
        if self.mode == 'fixed':
            # Zero potential at true terminal states. Keep it at time limits,
            # where PPO bootstraps the continuing value of the final observation.
            extra += self.gamma * (0.0 if terminated else current) - self.previous
        self.previous = current
        info = dict(info, base_reward=float(reward), shaping_reward=float(extra))
        return obs, float(reward + extra), terminated, truncated, info


def make_env(mode='baseline', render_mode=None, gamma=0.99):
    env = gym.make('LunarLander-v3', render_mode=render_mode)
    return RewardExperiment(env, mode, gamma) if mode != 'baseline' else env
