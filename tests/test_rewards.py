import unittest
from dataclasses import replace

import numpy as np

from robot_rl.tasks.formation_navigation.config import CBFRewardWeights, ParkingConfig
from robot_rl.tasks.formation_navigation.rewards import RewardInputs, compute_reward, reward_terms


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.step = RewardInputs(
            previous_goal_distance=7.5, goal_vector=np.array([7.0, 0.0]),
            leader_velocities=np.array([[0.5, 0.0], [0.0, 0.5], [-0.05, 0.0]]),
            shape_error=0.5, follower_errors=np.array([0.75, 0.5, 0.4, 0.6]),
            predicted_clearances=np.array([0.7, 0.5, 1.0, np.inf]),
            obstacle_surface_distances=np.array([0.5, 0.25, 1.0]),
            success=False, collided=False,
        )

    def test_progress_alignment_tracking_and_clearance(self):
        terms = reward_terms(self.step)
        self.assertEqual(terms.progress, 5.0)
        self.assertEqual(terms.step_cost, -0.1)
        self.assertEqual(terms.velocity_alignment, -0.1)
        self.assertAlmostEqual(terms.tracking_error, -1.75)
        self.assertAlmostEqual(terms.predicted_clearance, -2.0)
        self.assertAlmostEqual(terms.obstacle_proximity, -0.2)
        self.assertEqual(terms.shape_error, 0.0)
        self.assertAlmostEqual(compute_reward(self.step), 0.85)

    def test_near_goal_shape_and_tracking_deadband(self):
        step = replace(self.step, goal_vector=np.array([8.0, 0.0]), shape_error=3.0,
                       follower_errors=np.full(4, 0.5))
        self.assertEqual(reward_terms(step).shape_error, 0.0)
        step = replace(step, goal_vector=np.array([7.99, 0.0]))
        self.assertEqual(reward_terms(replace(step, shape_error=0.5)).shape_error, 0.0)
        # Only the excess over the tolerance is penalized, so the penalty is continuous.
        self.assertAlmostEqual(reward_terms(replace(step, shape_error=0.6)).shape_error, -0.1)
        terms = reward_terms(step)
        self.assertAlmostEqual(terms.shape_error, -2.5)
        self.assertEqual(terms.tracking_error, 0.0)

    def test_alignment_is_disabled_at_the_goal_and_repulsion_is_bounded(self):
        step = replace(self.step, goal_vector=np.zeros(2), obstacle_surface_distances=np.array([0.0]))
        terms = reward_terms(step)
        self.assertEqual(terms.velocity_alignment, 0.0)
        self.assertAlmostEqual(terms.obstacle_proximity, -0.1 * (1 / 0.03 - 1 / 0.5))
        self.assertTrue(np.isfinite(terms.total))

    def test_terminal_bonus_and_penalty(self):
        reward = compute_reward(self.step)
        self.assertAlmostEqual(compute_reward(replace(self.step, success=True)) - reward, 150.0)
        self.assertAlmostEqual(compute_reward(replace(self.step, collided=True)) - reward, -50.0)

    def test_goal_speed_penalty_ramps_up_and_ignores_settled_speed(self):
        moving = replace(self.step, max_robot_speed=0.85)
        self.assertEqual(reward_terms(replace(moving, goal_vector=np.array([4.0, 0.0]))).goal_speed, 0.0)
        self.assertAlmostEqual(reward_terms(replace(moving, goal_vector=np.array([3.0, 0.0]))).goal_speed, -0.16)
        near = replace(moving, goal_vector=np.array([1.0, 0.0]))
        self.assertAlmostEqual(reward_terms(near).goal_speed, -0.32)
        self.assertEqual(reward_terms(replace(near, max_robot_speed=0.05)).goal_speed, 0.0)

    def test_cbf_rewards_are_bounded_and_can_be_disabled(self):
        near = replace(self.step, cbf_nominal_violation=0.5, cbf_min_h=0.125)
        self.assertAlmostEqual(reward_terms(near).cbf_action_violation, -0.0625)
        self.assertAlmostEqual(reward_terms(near).cbf_clearance, -0.025)
        self.assertAlmostEqual(reward_terms(replace(near, cbf_min_h=0.0)).cbf_clearance, -0.10)
        inside = replace(near, cbf_nominal_violation=3.0, cbf_min_h=-1.0)
        self.assertAlmostEqual(reward_terms(inside).cbf_action_violation, -0.25)
        self.assertAlmostEqual(reward_terms(inside).cbf_clearance, -0.40)
        weights = CBFRewardWeights(action_violation=0.0, clearance=0.0)
        self.assertEqual(compute_reward(inside, cbf=weights), compute_reward(self.step))

    def test_parking_reward_gives_partial_credit_for_slowing_down(self):
        parking = ParkingConfig()
        near = replace(self.step, goal_vector=np.array([1.0, 0.0]), max_robot_speed=0.15)
        self.assertAlmostEqual(reward_terms(near, parking=parking).goal_hold, 0.2)
        self.assertEqual(reward_terms(near, parking=parking).goal_speed, 0.0)
        for step in (replace(near, max_robot_speed=0.4), replace(near, collided=True),
                     replace(near, goal_vector=np.array([2.0, 0.0]))):
            self.assertEqual(reward_terms(step, parking=parking).goal_hold, 0.0)
