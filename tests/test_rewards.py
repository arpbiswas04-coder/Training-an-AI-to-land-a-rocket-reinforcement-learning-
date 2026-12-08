import unittest
import gymnasium as gym
import numpy as np
from backend.rewards import RewardExperiment


class Dummy(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, (8,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, terminated=False, truncated=False):
        self.terminated, self.truncated = terminated, truncated
        self.obs = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    def reset(self, **kwargs):
        super().reset(seed=kwargs.get('seed'))
        return self.obs.copy(), {}

    def step(self, action):
        return self.obs.copy(), 2.0, self.terminated, self.truncated, {}


class RewardTests(unittest.TestCase):
    def test_rewards_and_original_score(self):
        for mode, expected in [('baseline', 2), ('time', 1.97), ('hover', 3), ('fixed', 2.07)]:
            env = RewardExperiment(Dummy(), mode)
            env.reset()
            _, reward, _, _, info = env.step(0)
            self.assertAlmostEqual(reward, expected, places=5)
            self.assertEqual(info['base_reward'], 2)

    def test_terminal_and_time_limit_are_distinct(self):
        for terminal, truncated, expected in [(True, False, 11.97), (False, True, 2.07)]:
            env = RewardExperiment(Dummy(terminal, truncated), 'fixed')
            env.reset()
            self.assertAlmostEqual(env.step(0)[1], expected, places=5)

    def test_reset_reinitializes_potential(self):
        env = RewardExperiment(Dummy(), 'fixed')
        env.reset()
        env.previous = 999
        env.reset()
        self.assertAlmostEqual(env.step(0)[1], 2.07, places=5)


if __name__ == '__main__':
    unittest.main()
