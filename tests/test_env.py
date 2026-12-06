import unittest
from unittest.mock import patch

from gymnasium.error import ResetNeeded
import numpy as np
import pybullet as p

from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv
from robot_rl.tasks.formation_navigation.config import ParkingConfig


class EnvironmentTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = FormationPyBulletEnv(**kwargs)
        self.addCleanup(env.close)
        return env

    def test_observations_and_seeded_reset(self):
        env = self.make_env(obstacle_map="forest", follower_control_mode="distributed",
                            neighbor_velocity_source="command")
        first, info = env.reset(seed=13)
        self.assertEqual(info, {})
        self.assertEqual(env.action_space.shape, (6,))
        self.assertEqual(first["kinematics"].shape, (33,))
        self.assertEqual(first["lidar"].shape, (3, 5, 60))
        for key, value in env.reset(seed=13)[0].items():
            np.testing.assert_array_equal(first[key], value)
        action = np.full(6, 0.15, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["reason"], "")
        np.testing.assert_array_equal(obs["kinematics"][23:29], action)

    def test_randomized_car_like_layout_changes_between_resets_and_replays_seed(self):
        env = self.make_env(obstacle_map="car-like-random")

        def obstacle_bounds():
            return np.array([p.getAABB(body, physicsClientId=env.physics_client_id)
                             for body in sorted(env.world.obstacle_ids)])[:, :, :2]

        obs, _ = env.reset(seed=13)
        first = obstacle_bounds()
        self.assertEqual(first.shape, (23, 2, 2))
        self.assertTrue(np.all(np.abs(first) <= [19.001, 13.001]))
        i, j = np.triu_indices(len(first), k=1)
        separation = np.maximum(first[i, 0] - first[j, 1], first[j, 0] - first[i, 1])
        self.assertTrue(np.all(np.max(separation, axis=1) >= 0.999))
        self.assertIsNone(env.world.contact_reason())

        env.reset()
        self.assertFalse(np.array_equal(obstacle_bounds(), first))
        replay, _ = env.reset(seed=13)
        np.testing.assert_array_equal(obstacle_bounds(), first)
        for key in obs:
            np.testing.assert_array_equal(replay[key], obs[key])

    def test_leaders_only_keeps_initial_leader_positions_and_uses_their_centroid(self):
        env = self.make_env(enable_obstacles=False, enable_followers=False)
        full_team = self.make_env(enable_obstacles=False)
        obs, _ = env.reset(seed=13)
        full_team.reset(seed=13)
        leaders = env.world.robot_states()[0]
        self.assertEqual(len(env.world.robot_ids), 3)
        np.testing.assert_allclose(leaders, full_team.world.robot_states()[0][:3], atol=2e-5)
        center = leaders.mean(axis=0)
        expected_goal = (env._goal - center) @ env._action_frame(center).T / env.course.half_extents
        np.testing.assert_allclose(obs["kinematics"][:2], expected_goal, atol=1e-6)
        self.assertEqual(env.action_space, full_team.action_space)
        self.assertEqual(env.observation_space, full_team.observation_space)

        obs, _, terminated, truncated, info = env.step(np.tile([0.4, 0.0], 3))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["formation_error"], 0.0)
        self.assertLess(info["shape_error"], 0.01)

    def test_requires_reset_and_truncates_at_horizon(self):
        env = self.make_env(enable_obstacles=False, max_steps=1)
        with self.assertRaises(ResetNeeded):
            env.step(np.zeros(6))
        env.reset(seed=2)
        _, _, terminated, truncated, info = env.step(np.zeros(6))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["reason"], "Timeout")
        for key in ("tracking_error", "predicted_clearance", "obstacle_proximity"):
            self.assertEqual(info["reward_terms"][key], 0.0)
        with self.assertRaises(ResetNeeded):
            env.step(np.zeros(6))

    def test_actions_and_observations_share_virtual_goal_frame(self):
        for followers in (False, True):
            with self.subTest(followers=followers):
                env = self.make_env(enable_obstacles=False, enable_followers=followers)
                env.reset(seed=13)
                positions, velocities, yaws, yaw_rates = env.world.robot_states()
                fixed_frame = env._frame.copy()
                np.testing.assert_allclose(env._virtual_goal - env._goal, 4.0 * fixed_frame[0], atol=1e-12)
                shifted = positions + 3.0 * fixed_frame[1]
                shifted[3:] += fixed_frame[1]  # Actual and affine-reference centroids differ.
                shifted[1] += 0.5 * fixed_frame[1]  # Deform a measured edge without moving the reference.
                center = shifted.mean(axis=0)
                direction = env._virtual_goal - center
                forward = direction / np.linalg.norm(direction)
                frame = np.array([forward, [-forward[1], forward[0]]])
                velocities[:3] = forward
                with (
                    patch.object(env.world, "robot_states", return_value=(shifted, velocities, yaws, yaw_rates)),
                    patch.object(env.world, "command_robots") as command,
                    patch.object(env.world, "advance", return_value=None),
                    patch.object(env.world, "ray_fractions", side_effect=lambda origins, _: np.ones(
                        len(origins), dtype=np.float32)) as rays,
                ):
                    obs, _, _, _, info = env.step(np.tile([1.0, 0.0], 3))

                np.testing.assert_allclose(command.call_args.args[1], np.tile(forward, (3, 1)), atol=1e-12)
                goal_vector = env._goal - center
                kinematics = obs["kinematics"]
                np.testing.assert_allclose(kinematics[:2], goal_vector @ frame.T / env.course.half_extents, atol=1e-6)
                offsets = (shifted[:3] - center) @ frame.T / env.formation.scale
                np.testing.assert_allclose(kinematics[2:8], offsets.ravel(), atol=1e-6)
                nominal_edges = np.array([[1, -1], [1, 1]]) @ fixed_frame @ frame.T
                np.testing.assert_allclose(kinematics[29:33], nominal_edges.ravel(), atol=1e-6)
                self.assertGreater(np.linalg.norm(nominal_edges[0] - (offsets[0] - offsets[1])), 0.3)
                np.testing.assert_allclose(kinematics[8:14], [1, 0] * 3, atol=1e-6)
                yaw_error = np.arctan2(forward[1], forward[0]) - yaws[:3]
                attitudes = np.column_stack((np.sin(yaw_error), np.cos(yaw_error), yaw_rates[:3]))
                np.testing.assert_allclose(kinematics[14:23], attitudes.ravel(), atol=1e-6)
                origins, ends = rays.call_args.args
                np.testing.assert_allclose(ends[90, :2] - origins[90, :2], 7.0 * forward, atol=1e-12)

                expected_alignment = -3 * env.task.reward.velocity_alignment * (
                    1 - forward @ goal_vector / np.linalg.norm(goal_vector)
                )
                self.assertAlmostEqual(info["reward_terms"]["velocity_alignment"], expected_alignment)
                np.testing.assert_array_equal(env._frame, fixed_frame)
                np.testing.assert_array_equal(env._action_frame(env._virtual_goal), fixed_frame)

    def test_success_requires_every_robot_to_hold_still(self):
        env = self.make_env(enable_obstacles=False)
        env.reset(seed=2)
        positions, velocities, yaws, yaw_rates = env.world.robot_states()
        goal = positions.mean(axis=0) + [1.0, 0.0]
        action = np.zeros(6)
        with (patch.object(env, "_goal", goal), patch.object(env, "_advance_control", return_value=None),
              patch.object(env.world, "robot_states", return_value=(positions, velocities, yaws, yaw_rates))):
            velocities.fill(0.0)
            velocities[0, 0], velocities[-1, 0] = 0.4, -0.4
            _, _, terminated, _, info = env.step(action)
            self.assertFalse(terminated)
            self.assertAlmostEqual(info["max_robot_speed"], 0.4)
            self.assertLess(info["reward_terms"]["goal_speed"], 0.0)

            velocities.fill(0.0)
            for count in (1, 2):
                _, _, terminated, _, info = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual(info["goal_hold_steps"], count)

            velocities[-1, 0] = 0.2  # A moving follower breaks the whole team's dwell.
            _, _, terminated, _, info = env.step(action)
            self.assertFalse(terminated)
            self.assertEqual(info["goal_hold_steps"], 0)

            velocities.fill(0.0)
            for _ in range(env.task.goal_hold_steps - 1):
                _, _, terminated, _, info = env.step(action)
                self.assertFalse(terminated)
                self.assertEqual(info["reward_terms"]["success"], 0.0)
            _, _, terminated, truncated, info = env.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["is_success"])
        self.assertEqual(info["reason"], "Success")
        self.assertEqual(info["reward_terms"]["success"], env.task.reward.success_bonus)

    def test_obstacle_contact_terminates(self):
        env = self.make_env()
        env.reset(seed=0)
        client = env.physics_client_id
        obstacle = min(env.world.obstacle_ids)
        center, _ = p.getBasePositionAndOrientation(obstacle, physicsClientId=client)
        body = env.world.robots[0].body
        robot_position, rotation = p.getBasePositionAndOrientation(body, physicsClientId=client)
        p.resetBasePositionAndOrientation(body, (*center[:2], robot_position[2]), rotation, physicsClientId=client)
        _, _, terminated, truncated, info = env.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["reason"], "Crash_Obstacle")
        self.assertEqual(info["reward_terms"]["collision"], -50.0)

    def test_parking_scales_small_and_large_commands_with_or_without_qp(self):
        for cbf_qp in (False, True):
            with self.subTest(cbf_qp=cbf_qp):
                env = self.make_env(enable_obstacles=False, enable_walls=False, enable_followers=False,
                                    cbf_qp=cbf_qp, parking=ParkingConfig())
                env.reset(seed=13)
                center = env.world.robot_states()[0].mean(axis=0)
                env._goal = center + np.array([1.0, 0.0])
                with (patch.object(env.world, "command_robots") as command,
                      patch.object(env.world, "advance", return_value=None)):
                    env.step(np.array([0.1, 0.0, 0.4, 0.0, 1.0, 1.0]))
                speeds = np.linalg.norm(command.call_args.args[1], axis=1)
                np.testing.assert_allclose(speeds[:2], [0.025, 0.1])
                self.assertGreater(speeds[2], 0.24)
                self.assertLessEqual(speeds[2], 0.250001)

    def test_parking_timeout_counts_from_first_entry_even_after_leaving(self):
        env = self.make_env(enable_obstacles=False, enable_followers=False,
                            parking=ParkingConfig(stop_speed=0.15, hold_steps=2, approach_steps=2))
        env.reset(seed=13)
        positions, velocities, yaws, yaw_rates = env.world.robot_states()
        velocities[:, 0] = 0.2
        env._goal = positions.mean(axis=0) + [1.0, 0.0]
        with (patch.object(env, "_advance_control", return_value=None),
              patch.object(env.world, "robot_states", return_value=(positions, velocities, yaws, yaw_rates))):
            self.assertFalse(env.step(np.zeros(6))[3])
            env._goal = env._goal + [2.0, 0.0]
            self.assertFalse(env.step(np.zeros(6))[3])
            _, _, terminated, truncated, info = env.step(np.zeros(6))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(info["reason"], "Parking_Timeout")
            self.assertEqual(info["longest_goal_hold"], 0)
            self.assertAlmostEqual(info["goal_entry_speed"], 0.2)

    def test_approaching_obstacle_costs_reward_without_ending_episode(self):
        env = self.make_env(enable_followers=False)
        env.reset(seed=0)
        client = env.physics_client_id
        p.resetBasePositionAndOrientation(env.world.robots[0].body, (1.6, -1.5, 0.315), (0, 0, 0, 1),
                                          physicsClientId=client)
        p.performCollisionDetection(physicsClientId=client)
        with (
            patch.object(env, "_advance_control", return_value=None),
            patch.object(env.world, "point_clearances", side_effect=AssertionError("Unexpected follower prediction")),
        ):
            _, reward, terminated, truncated, info = env.step(np.zeros(6))
        self.assertFalse(terminated or truncated)
        self.assertLess(info["reward_terms"]["obstacle_proximity"], 0.0)
        self.assertEqual(info["reward_terms"]["predicted_clearance"], 0.0)
        self.assertEqual(info["reward_terms"]["tracking_error"], 0.0)
        self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))

    def test_prediction_uses_affine_map_and_obstacle_footprints(self):
        env = self.make_env()
        env.reset(seed=0)
        points = np.array([[0.0, -1.5], [1.2, -1.5], [2.0, -1.5], [env.course.half_extents[0] - 0.2, 0.0]])
        np.testing.assert_allclose(env.world.point_clearances(points), [0.0, 0.2, 1.0, 0.2], atol=1e-10)
        positions, velocities, yaws, yaw_rates = env.world.robot_states()
        velocities[:3] = [[0.5, 0.1], [0.1, -0.3], [0.7, 0.1]]
        expected = env.formation.follower_map @ (positions[:3] + 0.5 * velocities[:3])
        with patch.object(env.world, "point_clearances", return_value=np.zeros(4)) as clearance:
            terms = env._reward_terms((positions, velocities, yaws, yaw_rates), env._measure_formation(positions),
                                      success=False, collided=True, max_robot_speed=np.linalg.norm(velocities, axis=1).max())
        np.testing.assert_allclose(clearance.call_args.args[0], expected)
        self.assertAlmostEqual(terms.predicted_clearance, -28.0)
