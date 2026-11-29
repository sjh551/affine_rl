"""Leader kinematics and LiDAR scans aligned with the virtual target."""

from collections import deque

from gymnasium import spaces
import numpy as np


class ObservationEncoder:
    _lidar_range = 7.0
    _lidar_bins = 60
    _history_indices = (0, 4, 9, 14, 19)

    def __init__(self, formation, world, arena, leader_speed):
        self.formation = formation
        self.world = world
        self.arena = arena  # 场地的半长和半宽
        self.leader_speed = leader_speed
        count = formation.n_leaders
        # Edges from the other leaders to leader 0 determine the full reference triangle.
        nominal_leaders = formation.nominal[:count]
        self._nominal_leader_edges = (nominal_leaders[0] - nominal_leaders[1:]) / formation.scale
        kinematics_size = 2 + 9 * count + self._nominal_leader_edges.size
        self.space = spaces.Dict({
            "kinematics": spaces.Box(-np.inf, np.inf, (kinematics_size,), dtype=np.float32),
            "lidar": spaces.Box(0.0, 1.0, (count, len(self._history_indices), self._lidar_bins), dtype=np.float32),
        })
        self._history = deque(maxlen=self._history_indices[-1] + 1)
        angles = np.linspace(-np.pi, np.pi, 3 * self._lidar_bins, endpoint=False)
        self._ray_vectors = np.column_stack((np.cos(angles), np.sin(angles))) * self._lidar_range

    def reset(self):
        self._history.clear()

    def encode(self, states, *, goal, frame, nominal_frame, previous_action):
        positions, velocities, yaws, yaw_rates = states
        count = self.formation.n_leaders
        leaders = positions[:count]
        center = positions.mean(axis=0)
        relative_goal = (goal - center) @ frame.T / self.arena  # transform to target sys
        offsets = (leaders - center) @ frame.T / self.formation.scale
        leader_velocities = velocities[:count] @ frame.T / self.leader_speed
        heading = np.arctan2(frame[0, 1], frame[0, 0])
        yaw_error = heading - yaws[:count]
        attitudes = np.column_stack((np.sin(yaw_error), np.cos(yaw_error), yaw_rates[:count]))
        nominal_edges = self._nominal_leader_edges @ nominal_frame @ frame.T
        kinematics = np.concatenate((relative_goal, offsets.ravel(), leader_velocities.ravel(),
                                     attitudes.ravel(), previous_action, nominal_edges.ravel())).astype(np.float32)
        scan = self._scan_lidar(leaders, frame)
        if not self._history:
            self._history.extend([scan] * self._history.maxlen)
        else:
            self._history.append(scan)
        lidar = np.stack([self._history[i] for i in self._history_indices], axis=1)
        return {"kinematics": kinematics, "lidar": lidar}

    def _scan_lidar(self, leaders, frame):
        origins = np.repeat(leaders, len(self._ray_vectors), axis=0)
        rays = self._ray_vectors @ frame
        ends = origins + np.tile(rays, (len(leaders), 1))
        height = np.full(len(origins), 0.32)
        fractions = self.world.ray_fractions(np.column_stack((origins, height)),
                                             np.column_stack((ends, height)))
        return fractions.reshape(len(leaders), self._lidar_bins, 3).min(axis=2)
