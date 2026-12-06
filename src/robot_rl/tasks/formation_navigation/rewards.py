"""Reward contributions for one formation navigation step."""

from dataclasses import dataclass

import numpy as np

from .config import CBFRewardWeights, DEFAULT_TASK, ParkingConfig, RewardWeights, TaskConfig


@dataclass(frozen=True, slots=True)
class RewardInputs:
    previous_goal_distance: float
    goal_vector: np.ndarray
    leader_velocities: np.ndarray
    shape_error: float
    follower_errors: np.ndarray
    predicted_clearances: np.ndarray
    obstacle_surface_distances: np.ndarray
    success: bool
    collided: bool
    cbf_nominal_violation: float = 0.0
    cbf_min_h: float = np.inf
    max_robot_speed: float = 0.0


@dataclass(frozen=True, slots=True)
class RewardTerms:
    progress: float
    step_cost: float
    goal_speed: float
    velocity_alignment: float
    tracking_error: float
    shape_error: float
    predicted_clearance: float
    obstacle_proximity: float
    success: float
    collision: float
    cbf_action_violation: float
    cbf_clearance: float
    goal_hold: float = 0.0

    @property
    def total(self):
        return (self.progress + self.step_cost + self.goal_speed + self.velocity_alignment
                + self.tracking_error + self.shape_error
                + self.predicted_clearance + self.obstacle_proximity + self.success + self.collision
                + self.cbf_action_violation + self.cbf_clearance + self.goal_hold)


def reward_terms(step: RewardInputs, weights: RewardWeights = DEFAULT_TASK.reward,
                 cbf: CBFRewardWeights = CBFRewardWeights(), *, task: TaskConfig = DEFAULT_TASK,
                 parking: ParkingConfig | None = None) -> RewardTerms:
    """Return the signed, weighted contribution of each reward term."""
    distance = float(np.linalg.norm(step.goal_vector))
    alignment = 0.0
    if distance > weights.alignment_goal_distance:  # 距离大于预设阈值
        speeds = np.linalg.norm(step.leader_velocities, axis=1)
        moving = speeds > weights.alignment_min_speed   # 判断是否在运动
        direction_cosines = (step.leader_velocities[moving] @ (step.goal_vector / distance)) / speeds[moving]
        alignment = float(np.sum(1.0 - np.clip(direction_cosines, -1.0, 1.0)))
    tracking_excess = np.maximum(step.follower_errors - weights.tracking_tolerance, 0.0)
    predicted_shortfall = np.maximum(weights.predicted_warning_distance - step.predicted_clearances, 0.0)
    surface_distances = np.clip(step.obstacle_surface_distances,
                                weights.surface_distance_floor, weights.surface_warning_distance)
    proximity = 1.0 / surface_distances - 1.0 / weights.surface_warning_distance
    # Near the goal, penalize only the leader shape error beyond the tolerance so the
    # penalty grows continuously and starts before the success threshold.
    shape_excess = max(step.shape_error - weights.shape_tolerance, 0.0)
    violation = min(max(step.cbf_nominal_violation, 0.0), 1.0)
    clearance_shortfall = min(max((cbf.warning_margin - step.cbf_min_h) / cbf.warning_margin, 0.0), 2.0)
    goal_speed = goal_hold = 0.0
    if parking is None:
        slowdown_weight = task.goal_slowdown_weight(distance)
        speed_excess = max(step.max_robot_speed - task.goal_stop_speed, 0.0)
        goal_speed = -weights.goal_speed * slowdown_weight * speed_excess ** 2
    elif distance < task.goal_tolerance and not step.collided:
        goal_hold = parking.hold_reward * max(1.0 - step.max_robot_speed / parking.reward_speed_reference, 0.0)
    return RewardTerms(
        progress=weights.progress * (step.previous_goal_distance - distance),
        step_cost=-weights.step_cost,
        goal_speed=goal_speed,
        goal_hold=goal_hold,
        velocity_alignment=-weights.velocity_alignment * alignment,
        tracking_error=-weights.tracking_error * float(np.sum(tracking_excess)),
        shape_error=-weights.shape_error * shape_excess if distance < weights.shape_penalty_radius else 0.0,
        predicted_clearance=-weights.predicted_clearance * float(np.sum(predicted_shortfall)),
        obstacle_proximity=-weights.obstacle_proximity * float(np.sum(proximity)),
        success=weights.success_bonus if step.success else 0.0,
        collision=-weights.collision_cost if step.collided else 0.0,
        cbf_action_violation=-cbf.action_violation * violation ** 2,
        cbf_clearance=-cbf.clearance * clearance_shortfall ** 2,
    )


def compute_reward(step: RewardInputs, weights: RewardWeights = DEFAULT_TASK.reward,
                   cbf: CBFRewardWeights = CBFRewardWeights(), *, task: TaskConfig = DEFAULT_TASK,
                   parking: ParkingConfig | None = None) -> float:
    return reward_terms(step, weights, cbf, task=task, parking=parking).total
