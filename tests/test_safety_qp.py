import unittest
from unittest.mock import patch

import numpy as np
import torch

from robot_rl.controllers.safety_qp import LeaderSafetyQP
from robot_rl.sim.world import BulletWorld
from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv


class SafetyQPTests(unittest.TestCase):
    def test_active_pair_projection_has_correct_gradient(self):
        qp = LeaderSafetyQP(3, 1.0, 0.7)
        points = np.array([[-0.5, 0], [0.5, 0], [0, 4]])
        context = qp.context(points, np.eye(2), np.array([1.0, 0.0]), np.empty((3, 0)), np.empty((3, 0, 2)))
        nominal = torch.tensor([[0.6, 0.1, -0.6, 0.1, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        projected = qp.project(nominal.detach().numpy()[0], context)
        self.assertFalse(projected.failed)
        self.assertGreater(projected.slack, 0.0)
        self.assertLess(projected.action[0] - projected.action[2], 0.1)
        np.testing.assert_array_less(context.rows @ projected.action, context.bounds + projected.slack + 1e-6)

        safe = qp.differentiable_projection(nominal, [context])
        np.testing.assert_allclose(safe.detach().numpy()[0], projected.action)
        safe[0, 0].backward()
        eps = 1e-4
        values = nominal.detach().numpy()[0]
        plus = qp.project(values + np.eye(6)[2] * eps, context)
        minus = qp.project(values - np.eye(6)[2] * eps, context)
        self.assertGreater(nominal.grad[0, 2].item(), 0.4)
        self.assertAlmostEqual(nominal.grad[0, 2].item(), (plus.action[0] - minus.action[0]) / (2 * eps), places=5)

    def test_signed_obstacle_geometry_has_outward_normals(self):
        world = object.__new__(BulletWorld)
        world._box_centers = np.array([[0, 0]])
        world._box_half_extents = np.array([[2, 1]])
        world._circle_centers = np.array([[5, 0]])
        world._circle_radii = np.array([1])
        world._wall_extents = np.array([10, 8])
        distances, normals = world.obstacle_barriers(np.array([[0, 0.75], [3, 2], [7, 0]]))
        np.testing.assert_allclose(distances[:2, 0], [-0.25, np.sqrt(2)])
        np.testing.assert_allclose(normals[:2, 0], [[0, 1], [np.sqrt(0.5), np.sqrt(0.5)]])
        self.assertAlmostEqual(distances[2, 1], 1)
        np.testing.assert_array_equal(normals[2, 1], [1, 0])
        self.assertAlmostEqual(distances[2, 2], 3)
        np.testing.assert_array_equal(normals[2, 2], [-1, 0])

    def test_qp_switch_changes_leader_commands_without_changing_observation(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                env = FormationPyBulletEnv(enable_obstacles=False, enable_walls=False, enable_followers=False,
                                           cbf_qp=enabled)
                self.addCleanup(env.close)
                env.reset(seed=0)
                center = env.world.robot_states()[0].mean(axis=0)
                frame = env._action_frame(center)
                positions = center + np.array([[-0.5, -1.5], [0.5, -1.5], [0.0, 3.0]]) @ frame
                states = (positions, np.zeros((3, 2)), np.zeros(3), np.zeros(3))
                with (patch.object(env.world, "robot_states", return_value=states),
                      patch.object(env.world, "command_robots") as command,
                      patch.object(env.world, "advance", return_value=None)):
                    obs, _, _, _, info = env.step([0.6, 0.0, -0.6, 0.0, 0.0, 0.0])
                self.assertEqual(obs["kinematics"].shape, (33,))
                speeds = command.call_args.args[1] @ frame.T
                self.assertEqual("cbf_context" in info, enabled)
                self.assertEqual(info["reward_terms"]["cbf_action_violation"], 0.0)
                self.assertEqual(info["reward_terms"]["cbf_clearance"], 0.0)
                if enabled:
                    self.assertLess(speeds[0, 0] - speeds[1, 0], 0.1)
                    self.assertGreater(info["cbf_correction"], 0.5)
                else:
                    self.assertAlmostEqual(speeds[0, 0] - speeds[1, 0], 1.2, places=6)

    def test_stage_two_rewards_penalize_nominal_violation_and_post_step_margin(self):
        env = FormationPyBulletEnv(enable_followers=False, cbf_qp=True)
        self.addCleanup(env.close)
        env.reset(seed=0)
        states = env.world.robot_states()
        forward = env._action_frame(states[0].mean(axis=0))[0]
        normals = np.tile(-forward, (3, 1, 1))
        before = np.array([[0.58], [2.0], [2.0]])
        after = np.array([[0.50], [2.0], [2.0]])
        with (patch.object(env.world, "robot_states", return_value=states),
              patch.object(env.world, "obstacle_barriers", side_effect=[(before, normals), (after, normals)]),
              patch.object(env.world, "command_robots") as command,
              patch.object(env.world, "advance", return_value=None)):
            _, _, terminated, _, info = env.step([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertFalse(terminated)
        self.assertEqual(info["reward_terms"]["collision"], 0.0)
        self.assertLess(command.call_args.args[1][0] @ forward, 0.12)
        self.assertAlmostEqual(info["reward_terms"]["cbf_action_violation"], -0.25 * 0.9 ** 2)
        self.assertAlmostEqual(info["reward_terms"]["cbf_clearance"], -0.1 * (0.28 / 0.25) ** 2)
