"""Load an experiment and apply command-line overrides."""

from argparse import BooleanOptionalAction
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import yaml

from robot_rl.controllers.formation import FOLLOWER_CONTROL_MODES, NEIGHBOR_VELOCITY_SOURCES
from robot_rl.maps.layouts import OBSTACLE_COURSES
from robot_rl.tasks.formation_navigation.config import CBFRewardWeights, EnvironmentConfig, ParkingConfig


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 0
    device: str = "cuda"
    num_envs: int = 8
    timesteps: int | None = None
    open_timesteps: int = 1_000_000
    obstacle_timesteps: int = 5_000_000
    checkpoint_steps: int = 1_000_000
    output_dir: str = "outputs"
    reset_action_std: float | None = None
    parking_practice_probability: float = 0.0


@dataclass(frozen=True, slots=True)
class PPOConfig:
    rollout_steps: int = 4096
    batch_size: int = 256
    n_epochs: int = 5
    gamma: float = 0.995
    clip_range: float = 0.1
    target_kl: float = 0.03
    learning_rate: float = 3e-5
    open_learning_rate: float = 1e-4
    ent_coef: float = 0.001
    open_ent_coef: float = 5e-4
    normalize_reward: bool = False
    cbf_aux_coef: float = 0.02
    parking_action_std: float | None = None


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    seeds: tuple[int, ...] = tuple(range(1000, 1100))


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    environment: EnvironmentConfig = EnvironmentConfig()
    training: TrainingConfig = TrainingConfig()
    ppo: PPOConfig = PPOConfig()
    evaluation: EvaluationConfig = EvaluationConfig()

    def validate(self):
        self.environment.validate()
        training = self.training
        if type(training.seed) is not int or training.seed < 0:
            raise ValueError("training.seed must be a nonnegative integer.")
        if not isinstance(training.device, str) or not training.device:
            raise ValueError("training.device must be a nonempty string.")
        if not isinstance(training.output_dir, str) or not training.output_dir:
            raise ValueError("training.output_dir must be a nonempty path.")
        std = training.reset_action_std
        if std is not None and (type(std) not in (int, float) or not isfinite(std) or std <= 0):
            raise ValueError("training.reset_action_std must be a finite positive number.")
        practice = training.parking_practice_probability
        if type(practice) not in (int, float) or not 0 <= practice < 1:
            raise ValueError("training.parking_practice_probability must be in [0, 1).")
        parking_std = self.ppo.parking_action_std
        if parking_std is not None and (type(parking_std) not in (int, float) or not isfinite(parking_std)
                                        or parking_std <= 0):
            raise ValueError("ppo.parking_action_std must be a finite positive number.")
        if (practice or parking_std is not None) and self.environment.parking is None:
            raise ValueError("Parking training options require environment.parking.")
        for key in ("num_envs", "open_timesteps", "obstacle_timesteps", "checkpoint_steps", "timesteps"):
            value = getattr(training, key)
            if key == "timesteps" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"training.{key} must be a positive integer.")
        for key, minimum in (("rollout_steps", 1), ("batch_size", 2), ("n_epochs", 1)):
            value = getattr(self.ppo, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"ppo.{key} must be an integer >= {minimum}.")
        if type(self.ppo.gamma) not in (int, float) or not isfinite(self.ppo.gamma) or not (0.0 < self.ppo.gamma <= 1.0):
            raise ValueError("ppo.gamma must be in (0, 1].")
        if type(self.ppo.normalize_reward) is not bool:
            raise ValueError("ppo.normalize_reward must be true or false.")
        cbf_aux_coef = self.ppo.cbf_aux_coef
        if type(cbf_aux_coef) not in (int, float) or not isfinite(cbf_aux_coef) or cbf_aux_coef < 0:
            raise ValueError("ppo.cbf_aux_coef must be a finite nonnegative number.")
        for key in ("clip_range", "target_kl", "learning_rate", "open_learning_rate", "ent_coef", "open_ent_coef"):
            value = getattr(self.ppo, key)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"ppo.{key} must be finite.")
            if value < 0 or (value == 0 and key not in ("ent_coef", "open_ent_coef")):
                raise ValueError(f"Invalid ppo.{key} value.")
        if not self.evaluation.seeds or any(type(seed) is not int or seed < 0 for seed in self.evaluation.seeds):
            raise ValueError("evaluation.seeds must contain nonnegative integers.")


def load_experiment(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("An experiment YAML must be a mapping.")
    sections = {
        "environment": EnvironmentConfig,
        "training": TrainingConfig,
        "ppo": PPOConfig,
        "evaluation": EvaluationConfig,
    }
    unknown = set(raw) - sections.keys()
    if unknown:
        raise ValueError(f"Unknown experiment sections: {', '.join(map(str, unknown))}.")
    options = {}
    for name, config_class in sections.items():
        values = raw.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"{name} must be a mapping.")
        if name == "evaluation" and "seeds" in values:
            if not isinstance(values["seeds"], list):
                raise ValueError("evaluation.seeds must be a YAML list.")
            values = {**values, "seeds": tuple(values["seeds"])}
        try:
            if name == "environment" and "cbf_reward" in values:
                if not isinstance(values["cbf_reward"], dict):
                    raise ValueError("environment.cbf_reward must be a YAML mapping.")
                values = {**values, "cbf_reward": CBFRewardWeights(**values["cbf_reward"])}
            if name == "environment" and values.get("parking") is not None:
                if not isinstance(values["parking"], dict):
                    raise ValueError("environment.parking must be a YAML mapping.")
                values = {**values, "parking": ParkingConfig(**values["parking"])}
            options[name] = config_class(**values)
        except TypeError as exc:
            raise ValueError(f"Invalid {name} settings: {exc}") from exc
    return ExperimentConfig(**options)


def model_run_dir(checkpoint):
    directory = Path(checkpoint).resolve().parent
    return directory.parent if directory.name == "checkpoints" else directory


def add_environment_arguments(parser):
    parser.add_argument("--config", type=Path, help="Experiment YAML path.")
    parser.add_argument("--stage", type=int, choices=(1, 2), help="1: open course. 2: obstacle course.")
    parser.add_argument("--map", choices=OBSTACLE_COURSES, help="Obstacle course for stage 2.")
    parser.add_argument("--no-walls", dest="walls", action="store_false", default=None)
    parser.add_argument("--followers", action=BooleanOptionalAction, default=None,
                        help="Spawn the four followers (enabled by default).")
    parser.add_argument("--cbf-qp", action=BooleanOptionalAction, default=None,
                        help="Filter the three leaders' velocity commands with CBF-QP.")
    parser.add_argument("--follower-control", choices=FOLLOWER_CONTROL_MODES)
    parser.add_argument("--neighbor-velocity", choices=NEIGHBOR_VELOCITY_SOURCES)
    parser.add_argument("--parking-stop-speed", type=float, help="Override parking speed threshold in m/s.")
    parser.add_argument("--parking-hold-steps", type=int, help="Override the consecutive steps required to park.")


def experiment_from_args(parser, args, default_config, model=None):
    try:
        config_path = args.config
        using_snapshot = False
        if config_path is None and model is not None:
            saved_config = model_run_dir(model) / "experiment.yaml"
            if saved_config.is_file():
                config_path = saved_config
                using_snapshot = True
        experiment = load_experiment(config_path or default_config)
        if using_snapshot:
            experiment = replace(experiment, training=replace(experiment.training, reset_action_std=None))
        environment = {
            name: getattr(args, name, None)
            for name in ("stage", "map", "walls", "followers", "cbf_qp", "follower_control", "neighbor_velocity")
        }
        parking = {key: getattr(args, f"parking_{key}", None) for key in ("stop_speed", "hold_steps")}
        if any(value is not None for value in parking.values()):
            if experiment.environment.parking is None:
                raise ValueError("Parking overrides require an environment.parking configuration.")
            environment["parking"] = replace(experiment.environment.parking,
                                             **{k: v for k, v in parking.items() if v is not None})
        training = {
            name: getattr(args, name, None)
            for name in ("seed", "device", "num_envs", "timesteps", "output_dir", "reset_action_std")
        }
        result = replace(
            experiment,
            environment=replace(experiment.environment, **{k: v for k, v in environment.items() if v is not None}),
            training=replace(experiment.training, **{k: v for k, v in training.items() if v is not None}),
        )
        result.validate()
        return result
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
