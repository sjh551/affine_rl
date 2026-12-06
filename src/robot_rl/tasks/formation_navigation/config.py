"""Task defaults and selectable environment settings."""

from dataclasses import asdict, dataclass
from math import isfinite

from robot_rl.controllers.formation import FOLLOWER_CONTROL_MODES, NEIGHBOR_VELOCITY_SOURCES
from robot_rl.maps.layouts import DEFAULT_OBSTACLE_MAP, OBSTACLE_COURSES


@dataclass(frozen=True, slots=True)
class RewardWeights:
    progress: float = 10.0
    step_cost: float = 0.1
    goal_speed: float = 0.5
    velocity_alignment: float = 0.1
    alignment_goal_distance: float = 2.0
    alignment_min_speed: float = 0.1
    tracking_error: float = 5.0
    tracking_tolerance: float = 0.5
    shape_error: float = 1.0    # the weight of adjusting formation shape
    shape_penalty_radius: float = 8.0
    shape_tolerance: float = 0.5
    prediction_horizon: float = 0.5
    predicted_clearance: float = 10.0
    predicted_warning_distance: float = 0.7
    obstacle_proximity: float = 0.1
    surface_warning_distance: float = 0.5
    surface_distance_floor: float = 0.03
    success_bonus: float = 150.0
    collision_cost: float = 50.0


@dataclass(frozen=True, slots=True)
class TaskConfig:
    max_steps: int = 1500
    goal_tolerance: float = 2.0
    goal_slowdown_radius: float = 4.0
    goal_stop_speed: float = 0.05
    goal_hold_steps: int = 5
    success_shape_error: float = 1.0
    success_tracking_error: float = 0.5
    minimum_team_distance: float = 0.7
    leader_speed: float = 1.0
    follower_speed: float = 1.3
    virtual_goal_offset: float = 4.0
    physics_time_step: float = 1 / 240
    physics_substeps: int = 24  # one action's substeps
    distributed_substeps: int = 4
    reward: RewardWeights = RewardWeights()

    def goal_slowdown_weight(self, distance):
        width = self.goal_slowdown_radius - self.goal_tolerance
        return min(max((self.goal_slowdown_radius - distance) / width, 0.0), 1.0)


DEFAULT_TASK = TaskConfig()


@dataclass(frozen=True, slots=True)
class ParkingConfig:
    slowdown_radius: float = DEFAULT_TASK.goal_slowdown_radius
    minimum_speed_scale: float = 0.02
    speed_exponent: float = 1.0
    stop_speed: float = DEFAULT_TASK.goal_stop_speed
    hold_steps: int = DEFAULT_TASK.goal_hold_steps
    approach_steps: int = 150
    hold_reward: float = 0.4
    reward_speed_reference: float = 0.3

    def validate(self):
        for key in ("slowdown_radius", "minimum_speed_scale", "speed_exponent", "stop_speed",
                    "hold_reward", "reward_speed_reference"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"environment.parking.{key} must be a finite positive number.")
        if self.slowdown_radius < DEFAULT_TASK.goal_tolerance or self.minimum_speed_scale > 1:
            raise ValueError("Parking slowdown radius must cover the goal zone and minimum scale must be <= 1.")
        if type(self.hold_steps) is not int or type(self.approach_steps) is not int or not (
            1 <= self.hold_steps <= self.approach_steps
        ):
            raise ValueError("Parking hold and approach steps must be positive integers with hold <= approach.")

    def speed_scale(self, distance):
        ratio = min(distance / self.slowdown_radius, 1.0)
        return max(ratio ** self.speed_exponent, self.minimum_speed_scale)


@dataclass(frozen=True, slots=True)
class CBFRewardWeights:
    action_violation: float = 0.25
    clearance: float = 0.10
    warning_margin: float = 0.25

    def validate(self):
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"environment.cbf_reward.{name} must be a finite nonnegative number.")
        if self.warning_margin == 0:
            raise ValueError("environment.cbf_reward.warning_margin must be positive.")


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    stage: int = 2
    map: str = DEFAULT_OBSTACLE_MAP
    walls: bool = True
    follower_control: str = "centralized"
    neighbor_velocity: str = "measured"
    max_steps: int = DEFAULT_TASK.max_steps
    followers: bool = True
    cbf_qp: bool = False
    cbf_reward: CBFRewardWeights = CBFRewardWeights()
    parking: ParkingConfig | None = None

    def validate(self):
        if type(self.stage) is not int or self.stage not in (1, 2):
            raise ValueError("environment.stage must be 1 or 2.")
        if not isinstance(self.map, str) or self.map not in OBSTACLE_COURSES:
            raise ValueError(f"Unknown obstacle map {self.map!r}.")
        if type(self.walls) is not bool:
            raise ValueError("environment.walls must be true or false.")
        if type(self.followers) is not bool:
            raise ValueError("environment.followers must be true or false.")
        if type(self.cbf_qp) is not bool:
            raise ValueError("environment.cbf_qp must be true or false.")
        self.cbf_reward.validate()
        if self.parking is not None:
            self.parking.validate()
        if self.follower_control not in FOLLOWER_CONTROL_MODES:
            raise ValueError(f"Unknown follower control mode {self.follower_control!r}.")
        if self.neighbor_velocity not in NEIGHBOR_VELOCITY_SOURCES:
            raise ValueError(f"Unknown neighbor velocity source {self.neighbor_velocity!r}.")
        if self.neighbor_velocity == "command" and self.follower_control != "distributed":
            raise ValueError("Neighbor velocity commands require distributed follower control.")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("environment.max_steps must be a positive integer.")

    @property
    def map_name(self):
        return self.map if self.stage == 2 else "open"

    def env_kwargs(self):
        return dict(enable_obstacles=self.stage == 2, obstacle_map=self.map, enable_walls=self.walls,
                    follower_control_mode=self.follower_control, neighbor_velocity_source=self.neighbor_velocity,
                    max_steps=self.max_steps, enable_followers=self.followers, cbf_qp=self.cbf_qp,
                    cbf_reward=self.cbf_reward, parking=self.parking)

    def run_settings(self):
        settings = dict(stage=self.stage, map=self.map_name, walls=self.walls,
                        follower_control=self.follower_control, neighbor_velocity=self.neighbor_velocity,
                        virtual_goal_offset=DEFAULT_TASK.virtual_goal_offset,
                        observation_frame="virtual_goal",
                        nominal_leader_reference="episode_start",
                        goal_tolerance=DEFAULT_TASK.goal_tolerance,
                        goal_slowdown_radius=DEFAULT_TASK.goal_slowdown_radius,
                        goal_stop_speed=DEFAULT_TASK.goal_stop_speed,
                        goal_hold_steps=DEFAULT_TASK.goal_hold_steps,
                        reward_weights=asdict(DEFAULT_TASK.reward))
        if self.max_steps != DEFAULT_TASK.max_steps:
            settings["max_steps"] = self.max_steps
        if self.parking is not None:
            settings["parking"] = asdict(self.parking)
            settings["goal_slowdown_radius"] = self.parking.slowdown_radius
            settings["goal_stop_speed"] = self.parking.stop_speed
            settings["goal_hold_steps"] = self.parking.hold_steps
        if not self.followers:
            settings["followers"] = False
        if self.cbf_qp:
            settings["cbf_qp"] = True
            if self.stage == 2 and (self.cbf_reward.action_violation or self.cbf_reward.clearance):
                settings["cbf_reward"] = asdict(self.cbf_reward)
        return settings
