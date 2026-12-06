"""Rollouts and summary statistics for held-out seeds."""

from collections import Counter
from multiprocessing import get_context
from statistics import fmean

import torch

from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv

from .policy import load_policy


def _run_episode(env, model, seed, *, sample_actions=False):
    if sample_actions:
        torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    episode_return = tracking_sum = 0.0
    qp_corrections = qp_slack_steps = qp_solver_failures = 0
    qp_correction_sum = 0.0
    steps = 0
    while True:
        action, _ = model.predict(obs, deterministic=not sample_actions)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        tracking_sum += info["formation_error"]
        if "cbf_context" in info:
            correction = info["cbf_correction"]
            qp_correction_sum += correction
            qp_corrections += correction > 1e-4
            qp_slack_steps += info["cbf_slack"] > 1e-4
            qp_solver_failures += info["cbf_solver_failed"]
        steps += 1
        if terminated or truncated:
            episode = {
                "seed": seed,
                "steps": steps,
                "return": episode_return,
                "success": info["is_success"],
                "reason": info["reason"],
                "mean_tracking_error_m": tracking_sum / steps,
                "final_goal_distance_m": info["goal_distance"],
                "final_max_speed_mps": info["max_robot_speed"],
                "goal_entry_speed_mps": info["goal_entry_speed"],
                "longest_goal_hold_steps": info["longest_goal_hold"],
            }
            if "cbf_context" in info:
                episode.update(cbf_intervention_rate=qp_corrections / steps, cbf_mean_correction=qp_correction_sum / steps,
                               cbf_slack_rate=qp_slack_steps / steps, cbf_solver_failures=qp_solver_failures)
            return episode


def _evaluate_chunk(args):
    checkpoint, environment, seeds, device, threads, sample_actions = args
    torch.set_num_threads(threads)
    model = load_policy(checkpoint, device=device)
    env = FormationPyBulletEnv(**environment.env_kwargs())
    try:
        return [_run_episode(env, model, seed, sample_actions=sample_actions) for seed in seeds]
    finally:
        env.close()


def evaluate_policy(checkpoint, environment, seeds, device="cpu", num_envs=1, *, sample_actions=False):
    if num_envs < 1:
        raise ValueError("num_envs must be a positive integer.")
    seeds = list(seeds)
    workers = min(num_envs, len(seeds))
    if workers <= 1:
        episodes = _evaluate_chunk((checkpoint, environment, seeds, device,
                                    min(torch.get_num_threads(), 4), sample_actions))
    else:
        chunks = [seeds[i * len(seeds) // workers:(i + 1) * len(seeds) // workers] for i in range(workers)]
        with get_context("spawn").Pool(workers) as pool:
            batches = pool.map(_evaluate_chunk, [(checkpoint, environment, chunk, device, 1, sample_actions)
                                                 for chunk in chunks])
        episodes = [episode for batch in batches for episode in batch]
    reasons = Counter(episode["reason"] for episode in episodes)
    collisions = sum(reasons[key] for key in ("Crash_Obstacle", "Crash_Team", "Wall_Out"))
    entered = [episode["goal_entry_speed_mps"] for episode in episodes if episode["goal_entry_speed_mps"] is not None]
    report = {
        "task": environment.run_settings(),
        "deterministic": not sample_actions,
        "episodes": episodes,
        "summary": {
            "episodes": len(episodes),
            "success_rate": fmean(episode["success"] for episode in episodes),
            "collision_rate": collisions / len(episodes),
            "timeout_rate": (reasons["Timeout"] + reasons["Parking_Timeout"]) / len(episodes),
            "goal_entry_rate": len(entered) / len(episodes),
            "mean_goal_entry_speed_mps": fmean(entered) if entered else None,
            "mean_longest_goal_hold_steps": fmean(episode["longest_goal_hold_steps"] for episode in episodes),
            "mean_final_max_speed_mps": fmean(episode["final_max_speed_mps"] for episode in episodes),
            "mean_return": fmean(episode["return"] for episode in episodes),
            "mean_steps": fmean(episode["steps"] for episode in episodes),
            "mean_tracking_error_m": fmean(episode["mean_tracking_error_m"] for episode in episodes),
            "mean_final_goal_distance_m": fmean(episode["final_goal_distance_m"] for episode in episodes),
            "termination_counts": dict(reasons),
        },
    }
    if environment.cbf_qp:
        for key in ("cbf_intervention_rate", "cbf_mean_correction", "cbf_slack_rate"):
            report["summary"][key] = fmean(episode[key] for episode in episodes)
        report["summary"]["cbf_solver_failures"] = sum(episode["cbf_solver_failures"] for episode in episodes)
    return report
