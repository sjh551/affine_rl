"""Gymnasium interface and episode state for affine formation navigation."""

from dataclasses import asdict, dataclass

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from robot_rl.controllers.formation import AffineFormation, FollowerController, limit_speed
from robot_rl.controllers.safety_qp import LeaderSafetyQP
from robot_rl.maps.layouts import DEFAULT_OBSTACLE_MAP, OBSTACLE_COURSES, OPEN_COURSE
from robot_rl.sim.world import BulletWorld

from .config import CBFRewardWeights, DEFAULT_TASK, EnvironmentConfig
from .observations import ObservationEncoder
from .rewards import RewardInputs, reward_terms


@dataclass(frozen=True, slots=True)
class FormationMeasurements:
    goal_vector: np.ndarray
    goal_distance: float
    follower_errors: np.ndarray
    tracking_error: float
    shape_error: float
    triangle_error: float


class FormationPyBulletEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, render_mode=None, enable_obstacles=True, max_steps=DEFAULT_TASK.max_steps, enable_walls=True,
                 *, follower_control_mode="centralized", neighbor_velocity_source="measured",
                 obstacle_map=DEFAULT_OBSTACLE_MAP, enable_followers=True, cbf_qp=False,
                 cbf_reward=CBFRewardWeights(), parking=None, parking_practice_probability=0.0):
        super().__init__()
        if isinstance(render_mode, bool):
            render_mode = "human" if render_mode else None
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'.")
        if not isinstance(max_steps, (int, np.integer)) or isinstance(max_steps, bool):
            raise ValueError("max_steps must be a positive integer.")
        settings = EnvironmentConfig(
            stage=2 if enable_obstacles else 1, map=obstacle_map, walls=bool(enable_walls),
            follower_control=follower_control_mode, neighbor_velocity=neighbor_velocity_source, max_steps=int(max_steps),
            followers=enable_followers, cbf_qp=cbf_qp, cbf_reward=cbf_reward, parking=parking,
        )
        settings.validate()
        self.task = DEFAULT_TASK
        self.parking = parking
        self._parking_practice_probability = parking_practice_probability
        self._stop_speed = parking.stop_speed if parking is not None else self.task.goal_stop_speed
        self._hold_required = parking.hold_steps if parking is not None else self.task.goal_hold_steps
        self.render_mode = render_mode
        self.enable_obstacles = enable_obstacles
        self.obstacle_map = obstacle_map if enable_obstacles else None
        self.course = OBSTACLE_COURSES[obstacle_map] if enable_obstacles else OPEN_COURSE
        self.enable_walls = enable_walls
        self.enable_followers = enable_followers
        self.max_steps = settings.max_steps
        self.follower_control_mode = follower_control_mode
        self.neighbor_velocity_source = neighbor_velocity_source

        self.formation = AffineFormation()
        self.n_leaders = self.formation.n_leaders
        self.num_robots = self.formation.n_agents if enable_followers else self.n_leaders
        self._nominal_leader_offsets = self.formation.nominal[:self.n_leaders]
        self._follower_control = None
        if enable_followers:
            self._follower_control = FollowerController(
                self.formation, follower_control_mode, neighbor_velocity_source, self.task.follower_speed,
            )
        else:
            self._nominal_leader_offsets = self._nominal_leader_offsets - self._nominal_leader_offsets.mean(axis=0)
        self._control_stride = (self.task.distributed_substeps
                                if enable_followers and follower_control_mode == "distributed"
                                else self.task.physics_substeps)
        self._active_edges = tuple(edge for edge in self.formation.edges if max(edge) < self.num_robots)
        self._pair_indices = np.triu_indices(self.num_robots, k=1)
        self._leader_pairs = np.triu_indices(self.n_leaders, k=1)
        self._cbf = (LeaderSafetyQP(self.n_leaders, self.task.leader_speed, self.task.minimum_team_distance)
                     if cbf_qp else None)
        self._cbf_info = {}
        self._cbf_reward = settings.cbf_reward
        self.world = BulletWorld(render_mode, self.task.physics_time_step)
        self.observations = ObservationEncoder(
            self.formation, self.world, self.course.half_extents, self.task.leader_speed,
        )
        self.action_space = spaces.Box(-1.0, 1.0, (2 * self.n_leaders,), dtype=np.float32)
        self.observation_space = self.observations.space
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._needs_reset = True
        start, goal = self.course.sample_endpoints(self.np_random)
        start, self._goal = np.asarray(start), np.asarray(goal) # in the world sys
        direction = self._goal - start
        self._heading = np.arctan2(direction[1], direction[0])  # theta
        forward = direction / np.linalg.norm(direction) # c,s
        self._frame = np.array([forward, [-forward[1], forward[0]]])
        self._virtual_goal = self._goal + self.task.virtual_goal_offset * forward
        initial = self.formation.nominal[:self.num_robots] @ self._frame + start
        self._parking_practice = (not self.enable_obstacles and self._parking_practice_probability > 0.0
                                  and self.np_random.random() < self._parking_practice_probability)
        if self._parking_practice:
            target_distance = self.np_random.uniform(0.9, 6.0)
            initial += self._goal - target_distance * forward - initial.mean(axis=0)

        obstacle_seed = int(self.np_random.integers(2**32)) if self.enable_obstacles else None
        self.world.reset_scene(self.course, self._goal, walls=self.enable_walls, obstacle_seed=obstacle_seed)
        self.world.spawn_robots(initial, self._heading, self.n_leaders)
        self._steps = 0
        self._goal_hold_steps = 0
        self._longest_goal_hold = 0
        self._goal_entry_step = None
        self._goal_entry_speed = None
        self._previous_action = np.zeros(self.action_space.shape, dtype=np.float32)
        if self._follower_control is not None:
            self._follower_control.reset()
        self.observations.reset()
        states = self.world.robot_states()
        center = states[0].mean(axis=0)
        self._goal_distance = float(np.linalg.norm(self._goal - center))
        self.world.focus(center)
        obs = self._observe(states)
        self._needs_reset = False
        return obs, {}

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping the environment.")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError("Expected six finite action components in leader order.")
        action = np.clip(action, -1, 1)
        self._previous_action = action
        self._steps += 1

        contact = self._advance_control(action.reshape(self.n_leaders, 2))
        states = self.world.robot_states()
        positions = states[0]
        formation = self._measure_formation(positions)
        collision = contact or self._geometry_violation(positions)
        max_robot_speed = float(np.linalg.norm(states[1], axis=1).max())
        in_goal = formation.goal_distance < self.task.goal_tolerance
        if in_goal and self._goal_entry_step is None:
            self._goal_entry_step = self._steps
            self._goal_entry_speed = max_robot_speed
        holding_goal = (
            collision is None
            and in_goal
            and formation.shape_error <= self.task.success_shape_error
            and formation.tracking_error <= self.task.success_tracking_error
            and max_robot_speed <= self._stop_speed
        )
        self._goal_hold_steps = self._goal_hold_steps + 1 if holding_goal else 0
        self._longest_goal_hold = max(self._longest_goal_hold, self._goal_hold_steps)
        success = self._goal_hold_steps >= self._hold_required
        terms = self._reward_terms(states, formation, success, bool(collision), max_robot_speed=max_robot_speed)
        self._goal_distance = formation.goal_distance
        terminated = bool(success or collision)
        parking_timeout = (self.parking is not None and self._goal_entry_step is not None
                           and self._steps - self._goal_entry_step >= self.parking.approach_steps)
        truncated = not terminated and (parking_timeout or self._steps >= self.max_steps)
        self._needs_reset = terminated or truncated
        info = {
            "is_success": bool(success),
            "goal_distance": formation.goal_distance,
            "max_robot_speed": max_robot_speed,
            "goal_hold_steps": self._goal_hold_steps,
            "formation_error": formation.tracking_error,
            "shape_error": formation.shape_error,
            "reward_terms": asdict(terms),
            "reason": collision or ("Success" if success else "Parking_Timeout" if truncated and parking_timeout
                                    else "Timeout" if truncated else ""),
        }
        if terminated or truncated:
            info["longest_goal_hold"] = self._longest_goal_hold
            info["goal_entry_speed"] = self._goal_entry_speed
            info["parking_practice"] = self._parking_practice
        info.update(self._cbf_info)
        return self._observe(states), terms.total, terminated, truncated, info

    def _advance_control(self, local_actions):
        initial = self.world.robot_states()
        center = initial[0].mean(axis=0)
        frame = self._action_frame(center)
        goal_vector = self._goal - center
        speed_scale = self.parking.speed_scale(np.linalg.norm(goal_vector)) if self.parking is not None else 1.0
        # Scaling after the unit-disk bound preserves the policy's relative speed command.
        nominal = speed_scale * limit_speed(local_actions, self.task.leader_speed)
        if self._cbf is None:
            leader_velocities = nominal @ frame
        else:
            leaders = initial[0][:self.n_leaders]
            distances, normals = self.world.obstacle_barriers(leaders)
            context = self._cbf.context(leaders, frame, goal_vector, distances, normals, speed_scale=speed_scale)
            nominal = nominal.ravel()
            result = self._cbf.project(nominal, context)
            leader_velocities = result.action.reshape(self.n_leaders, 2) @ frame
            self._cbf_info = {
                "cbf_context": context,
                "cbf_nominal_violation": float(np.max(context.rows @ nominal - context.bounds, initial=0.0)),
                "cbf_correction": float(np.linalg.norm(result.action - nominal)),
                "cbf_slack": result.slack,
                "cbf_solver_failed": result.failed,
            }
        self.world.command_robots(0, leader_velocities, initial[2], self._heading)
        if self._follower_control is None:
            return self.world.advance(self.task.physics_substeps, self._control_stride, None)

        def update_followers(substep):
            positions, measured, yaws, _ = self.world.robot_states() if substep else initial
            commands = self._follower_control.velocities(positions, measured, leader_velocities)
            self.world.command_robots(self.n_leaders, commands, yaws, self._heading)

        return self.world.advance(self.task.physics_substeps, self._control_stride, update_followers)

    def _action_frame(self, center):
        """Build the shared action and observation frame for this centroid."""
        direction = self._virtual_goal - center
        distance = np.linalg.norm(direction)
        if distance < 1e-6:
            return self._frame
        forward = direction / distance
        return np.array([forward, [-forward[1], forward[0]]])

    def _measure_formation(self, positions):
        leaders = positions[:self.n_leaders]
        desired = self.formation.desired_positions(leaders) if self.enable_followers else leaders
        distances = np.linalg.norm(positions[self.n_leaders:] - desired[self.n_leaders:], axis=1)
        goal_vector = self._goal - positions.mean(axis=0)
        offsets = (leaders - desired.mean(axis=0)) @ self._frame.T
        errors = offsets - self._nominal_leader_offsets
        i, j = self._leader_pairs
        return FormationMeasurements(
            goal_vector=goal_vector,
            goal_distance=float(np.linalg.norm(goal_vector)),
            follower_errors=distances,
            tracking_error=float(np.sqrt(np.mean(np.square(distances)))) if distances.size else 0.0,
            shape_error=float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))), # only leaders'
            triangle_error=float(np.sqrt(np.mean(np.sum(np.square(errors[i] - errors[j]), axis=1)))),   # rel pos between leaders <=sqrt(3)*shape_error
        )

    def _reward_terms(self, states, formation, success, collided, *, max_robot_speed):
        positions, velocities, _, _ = states
        leaders = velocities[:self.n_leaders]
        weights = self.task.reward
        empty = np.empty(0)
        predicted_clearances = surface_distances = empty
        cbf_min_h = np.inf
        cbf_nominal_violation = 0.0
        if self.enable_obstacles:
            if self._cbf is not None:
                cbf_nominal_violation = self._cbf_info["cbf_nominal_violation"]
                if self._cbf_reward.clearance:
                    distances, _ = self.world.obstacle_barriers(positions[:self.n_leaders])
                    cbf_min_h = float(np.min(self._cbf.obstacle_margins(distances), initial=np.inf))
            if self.enable_followers:
                predicted_leaders = positions[:self.n_leaders] + weights.prediction_horizon * leaders
                predicted_followers = self.formation.follower_map @ predicted_leaders
                predicted_clearances = self.world.point_clearances(predicted_followers)
            if not collided:
                surface_distances = self.world.obstacle_surface_distances(weights.surface_warning_distance)
        return reward_terms(RewardInputs(
            previous_goal_distance=self._goal_distance,
            goal_vector=formation.goal_vector,
            leader_velocities=leaders,
            shape_error=formation.shape_error,
            follower_errors=formation.follower_errors if self.enable_obstacles else empty,
            predicted_clearances=predicted_clearances,
            obstacle_surface_distances=surface_distances,
            success=success,
            collided=collided,
            cbf_nominal_violation=cbf_nominal_violation,
            cbf_min_h=cbf_min_h,
            max_robot_speed=max_robot_speed,
        ), weights, self._cbf_reward, task=self.task, parking=self.parking)

    def _geometry_violation(self, positions):
        i, j = self._pair_indices
        if np.any(np.linalg.norm(positions[i] - positions[j], axis=1) < self.task.minimum_team_distance):
            return "Crash_Team"
        if self.enable_walls and np.any(np.abs(positions) >= self.course.half_extents):
            return "Wall_Out"
        return None

    def _observe(self, states):
        positions = states[0]
        self.world.draw_formation(positions, self._active_edges)
        frame = self._action_frame(positions.mean(axis=0))
        return self.observations.encode(states, goal=self._goal, frame=frame, nominal_frame=self._frame,
                                        previous_action=self._previous_action)

    @property
    def goal_position(self):
        return self._goal.copy()

    @property
    def physics_client_id(self):
        return self.world.client_id

    def close(self):
        self.world.close()
        self._needs_reset = True
