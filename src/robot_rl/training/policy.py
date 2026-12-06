"""PPO feature extraction for the ordered three-leader observation."""

import sys

import torch as th
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class FormationFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        n_leaders, n_frames, n_bins = observation_space["lidar"].shape
        n_features = observation_space["kinematics"].shape[0]
        super().__init__(observation_space, features_dim=n_features + 64 * n_leaders)

        convolution = nn.Sequential(
            nn.Conv1d(n_frames, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            n_flatten = convolution(th.zeros(1, n_frames, n_bins)).shape[1]
        self.lidar_encoder = nn.Sequential(convolution, nn.Linear(n_flatten, 64), nn.ReLU())

    def forward(self, observations):
        lidar = observations["lidar"]
        batch, _, n_frames, n_bins = lidar.shape
        # The leaders share a CNN; their encoded features keep their node order.
        lidar_features = self.lidar_encoder(lidar.reshape(-1, n_frames, n_bins)).reshape(batch, -1)
        return th.cat((observations["kinematics"], lidar_features), dim=1)


class ParkingActorCriticPolicy(MultiInputActorCriticPolicy):
    """Use the same distance-conditioned Gaussian for sampling and PPO likelihoods."""

    def __init__(self, *args, parking_arena, parking_noise, **kwargs):
        self.parking_arena = parking_arena
        self.parking_noise = parking_noise
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(),
                    parking_arena=self.parking_arena, parking_noise=self.parking_noise)

    def _parking_distribution(self, obs, latent_pi):
        goal = obs["kinematics"][:, :2]
        distance = th.linalg.vector_norm(goal * goal.new_tensor(self.parking_arena), dim=1, keepdim=True)
        cruise_weight = ((distance - 2.0) / 2.0).clamp(0.0, 1.0)
        cruise_std = self.log_std.exp()
        parking_std = cruise_std.clamp(max=self.parking_noise)
        std = th.lerp(parking_std, cruise_std, cruise_weight)
        return self.action_dist.proba_distribution(self.action_net(latent_pi), std.log())

    def _latents(self, obs):
        features = self.extract_features(obs)
        if self.share_features_extractor:
            return self.mlp_extractor(features)
        pi_features, vf_features = features
        return self.mlp_extractor.forward_actor(pi_features), self.mlp_extractor.forward_critic(vf_features)

    def forward(self, obs, deterministic=False):
        latent_pi, latent_vf = self._latents(obs)
        distribution = self._parking_distribution(obs, latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.value_net(latent_vf), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        latent_pi, latent_vf = self._latents(obs)
        distribution = self._parking_distribution(obs, latent_pi)
        return self.value_net(latent_vf), distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs):
        features = self.extract_features(obs, self.pi_features_extractor)
        return self._parking_distribution(obs, self.mlp_extractor.forward_actor(features))


def policy_kwargs():
    return {
        "features_extractor_class": FormationFeaturesExtractor,
        "activation_fn": nn.ReLU,
        "net_arch": {"pi": [128, 128], "vf": [128, 128]},
    }


def load_policy(path, *, algorithm=PPO, **kwargs):
    # Existing SB3 archives refer to the former top-level extractor module.
    sys.modules.setdefault("training_common", sys.modules[__name__])
    return algorithm.load(path, **kwargs)


def copy_actor(source, target):
    """Transfer action selection, including the actor's feature encoder and exploration scale."""
    target.pi_features_extractor.load_state_dict(source.pi_features_extractor.state_dict())
    target.mlp_extractor.policy_net.load_state_dict(source.mlp_extractor.policy_net.state_dict())
    target.action_net.load_state_dict(source.action_net.state_dict())
    with th.no_grad():
        target.log_std.copy_(source.log_std)
