"""Leader velocity projection and its fixed-active-set derivative."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True, slots=True)
class SafetyContext:
    rows: np.ndarray
    bounds: np.ndarray
    goal_direction: np.ndarray
    goal_distance: float = np.inf
    speed_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class Projection:
    action: np.ndarray
    slack: float
    failed: bool = False
    jacobian: np.ndarray | None = None


class LeaderSafetyQP:
    gain = 2.0
    margin = 0.10
    robot_radius = 0.43
    slack_weight = 100.0
    speed_faces = 16

    def __init__(self, count, speed_limit, minimum_team_distance):
        try:
            from osqp import OSQP
            from scipy.sparse import csc_matrix, eye
        except ImportError as exc:
            raise ValueError(
                "CBF-QP requires OSQP and SciPy. Install the project dependencies with pip install -e ."
            ) from exc
        self._solver = OSQP
        self._csc_matrix = csc_matrix
        self.count = count
        self.speed_limit = speed_limit
        self.pair_clearance = max(minimum_team_distance, 2 * self.robot_radius) + self.margin
        self._pairs = tuple(combinations(range(count), 2))
        angles = np.arange(self.speed_faces) * (2 * np.pi / self.speed_faces)
        normals = np.column_stack((np.cos(angles), np.sin(angles)))
        self._speed_rows = np.kron(np.eye(count), normals)
        self._speed_bound = speed_limit * np.cos(np.pi / self.speed_faces)
        self._inverse_sqrt_hessian = np.r_[np.ones(2 * count), 1 / np.sqrt(self.slack_weight)]
        self._hessian = eye(2 * count + 1, format="csc")

    def obstacle_margins(self, distances):
        """Signed CBF margins for static obstacles and walls, in metres."""
        return distances - (self.robot_radius + self.margin)

    def context(self, positions, frame, goal_vector, distances, normals, *, speed_scale=1.0):
        """Express the current barrier inequalities in the policy's velocity frame."""
        rows, bounds = [], []
        obstacle_bounds = self.gain * self.obstacle_margins(distances)
        for leader, obstacle in zip(*np.nonzero(obstacle_bounds < self.speed_limit)):
            row = np.zeros((self.count, 2))
            row[leader] = -(normals[leader, obstacle] @ frame.T)
            rows.append(row.ravel())
            bounds.append(obstacle_bounds[leader, obstacle])

        for first, second in self._pairs:
            delta = positions[first] - positions[second]
            distance = np.linalg.norm(delta)
            bound = self.gain * (distance - self.pair_clearance)
            if bound >= 2 * self.speed_limit:
                continue
            row = np.zeros((self.count, 2))
            row[first] = -(delta @ frame.T) / max(distance, 1e-8)
            row[second] = -row[first]
            rows.append(row.ravel())
            bounds.append(bound)

        goal_distance = float(np.linalg.norm(goal_vector))
        goal_direction = (goal_vector @ frame.T) / max(goal_distance, 1e-8)
        return SafetyContext(np.asarray(rows).reshape(-1, 2 * self.count), np.asarray(bounds),
                             goal_direction, goal_distance, speed_scale)

    def project(self, nominal, context, *, differentiate=False):
        """Minimize velocity correction with hard speed limits and one soft CBF slack."""
        speed_bound = self._speed_bound * context.speed_scale
        speed_residual = self._speed_rows @ nominal - speed_bound
        if np.all(speed_residual < -1e-7) and np.all(context.rows @ nominal < context.bounds - 1e-7):
            jacobian = np.eye(nominal.size) if differentiate else None
            return Projection(nominal, 0.0, jacobian=jacobian)

        # Solve in variables whitened by the objective Hessian. Only barrier rows may use slack.
        rows = np.vstack((
            np.column_stack((context.rows, -np.ones(len(context.bounds)))),
            np.column_stack((self._speed_rows, np.zeros(len(self._speed_rows)))),
            np.r_[np.zeros(nominal.size), -1.0],
        )) * self._inverse_sqrt_hessian
        bounds = np.r_[context.bounds, np.full(len(self._speed_rows), speed_bound), 0.0]
        solver = self._solver()
        solver.setup(P=self._hessian, q=np.r_[-nominal, 0.0], A=self._csc_matrix(rows),
                     l=np.full_like(bounds, -np.inf), u=bounds, verbose=False, eps_abs=1e-7, eps_rel=1e-7)
        result = solver.solve(raise_error=False)
        if result.info.status_val != 1 or not np.all(np.isfinite(result.x)):
            jacobian = np.zeros((nominal.size, nominal.size)) if differentiate else None
            slack = max(0.0, float(np.max(-context.bounds, initial=0.0)))
            return Projection(np.zeros_like(nominal), slack, failed=True, jacobian=jacobian)

        jacobian = None
        if differentiate:
            # For fixed state and active rows C, dy/dy_nom is the projector onto null(C).
            active = rows[result.y > 1e-6]
            tangent = np.eye(nominal.size + 1) - np.linalg.pinv(active) @ active
            jacobian = tangent[:-1, :-1]
        return Projection(result.x[:-1], max(0.0, result.x[-1] * self._inverse_sqrt_hessian[-1]), jacobian=jacobian)

    def differentiable_projection(self, nominal, contexts):
        """Attach the implicit derivative with respect to nominal actions to the QP solutions."""
        projections = [self.project(action, context, differentiate=True)
                       for action, context in zip(nominal.detach().cpu().numpy(), contexts, strict=True)]
        safe = nominal.new_tensor(np.stack([projection.action for projection in projections]))
        jacobian = nominal.new_tensor(np.stack([projection.jacobian for projection in projections]))
        return safe + (jacobian @ (nominal - nominal.detach()).unsqueeze(-1)).squeeze(-1)
