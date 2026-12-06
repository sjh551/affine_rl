"""Keep the PPO likelihood update and backpropagate a CBF action objective separately."""

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import obs_as_tensor

from robot_rl.controllers.safety_qp import LeaderSafetyQP
from robot_rl.tasks.formation_navigation.config import DEFAULT_TASK


class SafetyPPO(PPO):
    def __init__(self, *args, cbf_aux_coef=0.02, **kwargs):
        self.cbf_aux_coef = cbf_aux_coef
        self.cbf_contexts = []
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        self._cbf = LeaderSafetyQP(self.action_space.shape[0] // 2, DEFAULT_TASK.leader_speed,
                                   DEFAULT_TASK.minimum_team_distance)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["cbf_contexts", "_cbf"]

    def train(self):
        buffer = self.rollout_buffer
        # The environment callback and the unflattened buffer share time-major order.
        count = buffer.buffer_size * buffer.n_envs
        if len(self.cbf_contexts) != count:
            raise RuntimeError("CBF contexts do not match the PPO rollout buffer.")
        indices = np.random.choice(count, min(self.batch_size, count), replace=False)
        steps, environments = np.divmod(indices, buffer.n_envs)
        observations = obs_as_tensor({key: values[steps, environments] for key, values in buffer.observations.items()},
                                     self.device)
        contexts = [self.cbf_contexts[index] for index in indices]
        super().train()

        nominal = self.policy.get_distribution(observations).mode().clamp(-1.0, 1.0).reshape(len(contexts), -1, 2)
        limit = self._cbf.speed_limit
        speeds = torch.linalg.vector_norm(nominal, dim=-1, keepdim=True)
        nominal = (nominal * (limit / speeds.clamp_min(limit))).flatten(start_dim=1)
        nominal = nominal * nominal.new_tensor([context.speed_scale for context in contexts])[:, None]
        safe = self._cbf.differentiable_projection(nominal, contexts)
        directions = nominal.new_tensor(np.stack([context.goal_direction for context in contexts]))
        goal_weights = nominal.new_tensor([1.0 - DEFAULT_TASK.goal_slowdown_weight(context.goal_distance)
                                           for context in contexts])
        centroid_velocities = safe.reshape(len(contexts), -1, 2).mean(dim=1)
        loss = -self.cbf_aux_coef * ((centroid_velocities * directions).sum(dim=1) * goal_weights).mean()
        optimizer = self.policy.optimizer
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        optimizer.step()
        self.logger.record("cbf/aux_loss", loss.item())
        self.logger.record("cbf/aux_grad_norm", grad_norm.item())
