"""Start or resume PPO using the configured navigation task."""

from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from math import ceil, log
from pathlib import Path

from filelock import FileLock, Timeout
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import torch

from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv
from robot_rl.maps.layouts import OPEN_COURSE, OBSTACLE_COURSES

from .policy import ParkingActorCriticPolicy, copy_actor, load_policy, policy_kwargs
from .run_logs import (
    check_checkpoint,
    checkpoint_stage,
    make_logger,
    record_experiment,
    record_settings,
    save_model,
    select_run,
)
from .safety_ppo import SafetyPPO


class FormationMetrics(BaseCallback):
    def _on_rollout_start(self):
        if isinstance(self.model, SafetyPPO):
            self.model.cbf_contexts.clear()

    def _on_step(self):
        for info in self.locals["infos"]:
            for key in ("goal_distance", "formation_error", "shape_error"):
                self.logger.record_mean(f"formation/{key}", info[key])
            for key, value in info["reward_terms"].items():
                self.logger.record_mean(f"reward/{key}", value)
            if "longest_goal_hold" in info:
                course = "practice" if info["parking_practice"] else "full_course"
                self.logger.record_mean(f"parking/{course}_success_rate", info["is_success"])
                self.logger.record_mean("parking/longest_hold_steps", info["longest_goal_hold"])
                self.logger.record_mean("parking/timeout_rate", info["reason"] == "Parking_Timeout")
                if info["goal_entry_speed"] is not None:
                    self.logger.record_mean("parking/entry_speed_mps", info["goal_entry_speed"])
            if "cbf_context" in info:
                for key in ("correction", "slack", "solver_failed"):
                    self.logger.record_mean(f"cbf/{key}", info[f"cbf_{key}"])
                if isinstance(self.model, SafetyPPO):
                    self.model.cbf_contexts.append(info["cbf_context"])
        return True


def _make_training_env(environment, practice_probability=0.0):
    return Monitor(FormationPyBulletEnv(**environment.env_kwargs(),
                                      parking_practice_probability=practice_probability))


def _ppo_options(experiment, smoke):
    training, ppo = experiment.training, experiment.ppo
    obstacle_course = experiment.environment.stage == 2
    num_envs = 1 if smoke else training.num_envs
    stage_steps = training.obstacle_timesteps if obstacle_course else training.open_timesteps
    timesteps = 128 if smoke else (training.timesteps or stage_steps)
    batch_size = 64 if smoke else ppo.batch_size
    rollout_size = min(ppo.rollout_steps, timesteps)
    n_steps = 64 if smoke else batch_size * ceil(rollout_size / (num_envs * batch_size))
    options = dict(
        device="cpu" if smoke else training.device, seed=training.seed, verbose=1,
        n_steps=n_steps, batch_size=batch_size, n_epochs=ppo.n_epochs, gamma=ppo.gamma, clip_range=ppo.clip_range,
        target_kl=ppo.target_kl, learning_rate=ppo.learning_rate if obstacle_course else ppo.open_learning_rate,
        ent_coef=ppo.ent_coef if obstacle_course else ppo.open_ent_coef, tensorboard_log=None,
    )
    return num_envs, timesteps, options


def _start_run(resources, experiment, settings, resume_from, new_run):
    environment = experiment.environment
    mode = environment.follower_control
    if mode == "distributed":
        mode += f"_{environment.neighbor_velocity}"
    if not environment.followers:
        mode = "leaders_only"
    prefix = f"stage{environment.stage}_{environment.map_name}_{mode}_"
    run_dir, continuing = select_run(Path(experiment.training.output_dir), prefix, settings, resume_from, new_run)
    try:
        resources.enter_context(FileLock(run_dir / ".training.lock", timeout=0))
    except Timeout as exc:
        raise ValueError(f"Another training process is using {run_dir}.") from exc
    return run_dir, continuing


def _restore_reward_normalization(model, settings):
    normalization = model.get_vec_normalize_env()
    saved = getattr(model, "_formation_reward_statistics", None)
    model._formation_reward_statistics = None
    if normalization is None:
        return
    if saved is not None and saved["settings"] == settings:
        normalization.ret_rms = saved["return_stats"]
        print("Restored reward normalization statistics.")
    # SB3 excludes the environment from the ZIP. Store the live statistics with the model.
    model._formation_reward_statistics = {"settings": settings, "return_stats": normalization.ret_rms}


def _initialize_training_model(algorithm, env, options, resume_from, stage, *, parking_policy=None):
    if resume_from is None:
        policy = ParkingActorCriticPolicy if parking_policy is not None else "MultiInputPolicy"
        return algorithm(policy, env, policy_kwargs={**policy_kwargs(), **(parking_policy or {})}, **options), True

    source = load_policy(resume_from, algorithm=algorithm, env=env, **options)
    previous_stage = checkpoint_stage(source, resume_from)
    if parking_policy is None or isinstance(source.policy, ParkingActorCriticPolicy):
        if parking_policy is not None:
            source.policy_kwargs.update(parking_policy)
            for key, value in parking_policy.items():
                setattr(source.policy, key, value)
        if previous_stage is None or previous_stage == stage:
            return source, False

    if parking_policy is not None:
        model = algorithm(ParkingActorCriticPolicy, env,
                          policy_kwargs={**source.policy_kwargs, **parking_policy}, **options)
    else:
        model = algorithm(source.policy_class, env, policy_kwargs=source.policy_kwargs, **options)
    copy_actor(source.policy, model.policy)
    print(f"Transferred actor from stage {previous_stage} to stage {stage}; starting new value and reward statistics.")
    return model, True


def run_training(experiment, *, resume_from=None, new_run=False, smoke=False):
    experiment.validate()
    resume_from = Path(resume_from) if resume_from is not None else None
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    environment = experiment.environment
    num_envs, timesteps, options = _ppo_options(experiment, smoke)
    practice = experiment.training.parking_practice_probability if environment.stage == 1 else 0.0
    factories = [partial(_make_training_env, environment, practice)] * num_envs
    parking_policy = None
    if experiment.ppo.parking_action_std is not None:
        course = OPEN_COURSE if environment.stage == 1 else OBSTACLE_COURSES[environment.map]
        parking_policy = dict(parking_arena=course.half_extents, parking_noise=experiment.ppo.parking_action_std)
    env = DummyVecEnv(factories) if num_envs == 1 else SubprocVecEnv(factories, start_method="spawn")

    with ExitStack() as resources:
        resources.callback(env.close)
        settings = environment.run_settings()
        if practice:
            settings["parking_practice_probability"] = practice
        if parking_policy is not None:
            settings["parking_action_std"] = experiment.ppo.parking_action_std
        algorithm = PPO
        if environment.cbf_qp:
            settings["cbf_aux_coef"] = experiment.ppo.cbf_aux_coef
            print(f"Leader CBF-QP enabled (auxiliary coefficient={experiment.ppo.cbf_aux_coef}).")
            if experiment.ppo.cbf_aux_coef > 0:
                algorithm = SafetyPPO
                options["cbf_aux_coef"] = experiment.ppo.cbf_aux_coef
        if experiment.ppo.normalize_reward:
            gamma = experiment.ppo.gamma
            settings["reward_normalization"] = {"gamma": gamma}
            env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=float("inf"), gamma=gamma)
            print(f"Reward normalization enabled (gamma={gamma}).")
        print(f"Map: {environment.map_name}")
        if environment.followers:
            print(f"Follower control: {environment.follower_control}")
            if environment.follower_control == "distributed":
                print(f"Neighbor velocity: {environment.neighbor_velocity}")
        else:
            print("Followers disabled (three leaders only).")
        model, reset_num_timesteps = _initialize_training_model(
            algorithm, env, options, resume_from, environment.stage, parking_policy=parking_policy,
        )
        model._formation_training_stage = environment.stage
        if experiment.training.reset_action_std is not None:
            std = experiment.training.reset_action_std
            with torch.no_grad():
                model.policy.log_std.fill_(log(std))
            model.policy.optimizer.state.pop(model.policy.log_std, None)
            print(f"Reset Gaussian action standard deviation to {std:g}.")
        _restore_reward_normalization(model, settings)

        callbacks = [FormationMetrics()]
        run_dir = None
        if not smoke:
            run_dir, continuing = _start_run(resources, experiment, settings, resume_from, new_run or reset_num_timesteps)
            frequency = max(experiment.training.checkpoint_steps // num_envs, 1)
            callbacks.append(CheckpointCallback(frequency, str(run_dir / "checkpoints")))
            if continuing:
                check_checkpoint(run_dir, model.num_timesteps)
            else:
                # SB3 saves the moving averages with the model. A new log needs its own samples.
                model.ep_info_buffer = None
                model.ep_success_buffer = None
            record_settings(run_dir, settings)
            record_experiment(run_dir, experiment, resume_from, model.num_timesteps)
            logger = make_logger(run_dir, resume_step=model.num_timesteps if continuing else None)
            resources.callback(logger.close)
            model.set_logger(logger)
            action = "Continuing log" if continuing else "Logging"
            print(f"{action} at step {model.num_timesteps}: {logger.get_dir()}")

        model.learn(total_timesteps=timesteps, callback=callbacks, reset_num_timesteps=reset_num_timesteps)
        if run_dir is not None:
            model.logger.dump(step=model.num_timesteps)
            destination = save_model(model, run_dir)
            print(f"Saved model: {destination}")
            return destination
    return None


def run_parking_curriculum(experiment, steps, *, resume_from=None):
    parking = experiment.environment.parking
    if parking is None:
        raise ValueError("A parking curriculum requires an environment.parking configuration.")
    thresholds = ((0.30, 2), (0.15, 3), (parking.stop_speed, parking.hold_steps))
    if parking.stop_speed > 0.15 or parking.hold_steps < 3:
        raise ValueError("The final parking criterion must be at least as strict as 0.15 m/s for 3 steps.")
    for (speed, hold_steps), timesteps in zip(thresholds, steps, strict=True):
        phase = replace(
            experiment,
            environment=replace(experiment.environment, parking=replace(parking, stop_speed=speed, hold_steps=hold_steps)),
            training=replace(experiment.training, timesteps=timesteps),
        )
        print(f"Parking curriculum: {speed:g} m/s for {hold_steps} steps, training for {timesteps} transitions.")
        resume_from = run_training(phase, resume_from=resume_from, new_run=True)
    return resume_from
