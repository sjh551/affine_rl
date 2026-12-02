import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from robot_rl.tasks.formation_navigation.config import EnvironmentConfig
from robot_rl.training.policy import policy_kwargs
from robot_rl.training.runner import _initialize_training_model, _make_training_env


class CurriculumTests(unittest.TestCase):
    def test_cross_stage_load_only_transfers_actor(self):
        settings = EnvironmentConfig(stage=1, followers=False, max_steps=2)
        env = DummyVecEnv([lambda: _make_training_env(settings)])
        self.addCleanup(env.close)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        options = dict(n_steps=4, batch_size=4, n_epochs=1, device="cpu", seed=13)
        source = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs(), **options).learn(4)
        source._formation_training_stage = 1
        self.assertTrue(source.ep_info_buffer)
        self.assertTrue(source.policy.optimizer.state)

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "stage1.zip"
            source.save(checkpoint)
            transferred, reset_steps = _initialize_training_model(PPO, env, options, checkpoint, stage=2)
            resumed, resume_reset_steps = _initialize_training_model(PPO, env, options, checkpoint, stage=1)

        obs = env.reset()
        np.testing.assert_array_equal(transferred.predict(obs, deterministic=True)[0],
                                      source.predict(obs, deterministic=True)[0])
        torch.testing.assert_close(transferred.policy.log_std, source.policy.log_std)
        self.assertFalse(torch.equal(transferred.policy.value_net.weight, source.policy.value_net.weight))
        self.assertFalse(transferred.policy.optimizer.state)
        self.assertIsNone(transferred.ep_info_buffer)
        self.assertEqual(transferred.num_timesteps, 0)
        self.assertTrue(reset_steps)

        self.assertFalse(resume_reset_steps)
        self.assertEqual(resumed.num_timesteps, source.num_timesteps)
        self.assertEqual(resumed.ep_info_buffer, source.ep_info_buffer)
        self.assertTrue(resumed.policy.optimizer.state)
