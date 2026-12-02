"""PyBullet connection, scene building, sensor queries and physical stepping."""

import numpy as np
import pybullet as p
import pybullet_data

from robot_rl.maps.layouts import Box
from robot_rl.robots.ranger import Ranger


class BulletWorld:
    def __init__(self, render_mode, time_step):
        self.render = render_mode == "human"
        self.time_step = time_step
        self.client_id = p.connect(p.GUI if self.render else p.DIRECT)
        if self.client_id < 0:
            raise RuntimeError("Unable to connect to PyBullet.")

    def reset_scene(self, course, goal, *, walls, obstacle_seed):
        client = self.client_id
        if client is None:
            raise RuntimeError("The PyBullet environment is closed.")
        p.resetSimulation(physicsClientId=client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.setGravity(0, 0, -9.81, physicsClientId=client)
        p.setTimeStep(self.time_step, physicsClientId=client)
        p.setPhysicsEngineParameter(numSolverIterations=100, deterministicOverlappingPairs=1,
                                    physicsClientId=client)
        p.loadURDF("plane.urdf", physicsClientId=client)
        self.wall_ids = self._add_walls(course.half_extents) if walls else set()
        self._wall_extents = np.asarray(course.half_extents) if walls else None
        obstacles = course.obstacles(obstacle_seed) if course.obstacles is not None else ()
        self.obstacles = obstacles  # Scene primitives in the course's pre-scale coordinates.
        self.obstacle_ids = self._add_obstacles(obstacles, course.scale)
        boxes = [obstacle for obstacle in obstacles if isinstance(obstacle, Box)]
        circles = [obstacle for obstacle in obstacles if not isinstance(obstacle, Box)]
        self._box_centers = course.scale * np.array([box.center[:2] for box in boxes]).reshape(-1, 2)
        self._box_half_extents = (course.scale / 2) * np.array([box.size[:2] for box in boxes]).reshape(-1, 2)
        self._circle_centers = course.scale * np.array([circle.center[:2] for circle in circles]).reshape(-1, 2)
        self._circle_radii = course.scale * np.array([circle.radius for circle in circles])
        if self.render:
            marker = p.createVisualShape(p.GEOM_SPHERE, radius=0.2, rgbaColor=(0, 1, 0, 1),
                                         physicsClientId=client)
            p.createMultiBody(baseVisualShapeIndex=marker, basePosition=(*goal, 0.2), physicsClientId=client)
        self._debug_lines = {}

    def spawn_robots(self, positions, heading, leader_count):
        self.robots = [Ranger(self.client_id, xy, heading, i < leader_count)
                       for i, xy in enumerate(positions)]
        self.robot_ids = {robot.body for robot in self.robots}
        for _ in range(round(0.5 / self.time_step)):
            p.stepSimulation(physicsClientId=self.client_id)

    def robot_states(self):
        return tuple(np.asarray(values) for values in zip(*(robot.state() for robot in self.robots)))

    def command_robots(self, start, velocities, yaws, heading):
        for i, velocity in enumerate(velocities, start=start):
            self.robots[i].command(velocity, yaws[i], heading)

    def advance(self, substeps, control_stride, update_control):    
        """
        推进一段 PyBullet 仿真，在指定时刻更新控制，并在检测到碰撞时提前停止
        update_control 用于传 update_followers 函数, 更新跟随者指令
        """
        for substep in range(substeps):
            if update_control is not None and substep % control_stride == 0:
                update_control(substep)
            p.stepSimulation(physicsClientId=self.client_id)
            collision = self.contact_reason()
            if collision:
                return collision
        return None

    def contact_reason(self):
        for contact in p.getContactPoints(physicsClientId=self.client_id):
            a, b = contact[1:3]
            if a in self.robot_ids:
                other = b
            elif b in self.robot_ids:
                other = a
            else:
                continue
            if other in self.robot_ids and a != b:
                return "Crash_Team"
            if other in self.wall_ids:
                return "Wall_Out"
            if other in self.obstacle_ids:
                return "Crash_Obstacle"
        return None

    def ray_fractions(self, origins, ends):
        hits = p.rayTestBatch(origins.tolist(), ends.tolist(), collisionFilterMask=2, physicsClientId=self.client_id)
        return np.asarray([hit[2] for hit in hits], dtype=np.float32)

    def point_clearances(self, points):
        """Planar distances to obstacle footprints or walls, zero inside an obstacle."""
        clearance = np.full(len(points), np.inf)
        if len(self._box_centers):
            offsets = np.abs(points[:, None] - self._box_centers) - self._box_half_extents
            distances = np.linalg.norm(np.maximum(offsets, 0.0), axis=2)
            clearance = np.minimum(clearance, distances.min(axis=1))
        if len(self._circle_centers):
            radii = np.linalg.norm(points[:, None] - self._circle_centers, axis=2)
            clearance = np.minimum(clearance, (radii - self._circle_radii).min(axis=1))
        if self._wall_extents is not None:
            clearance = np.minimum(clearance, (self._wall_extents - np.abs(points)).min(axis=1))
        return np.maximum(clearance, 0.0)

    def obstacle_barriers(self, points):
        """Signed distances and outward normals for each obstacle footprint and wall."""
        delta = points[:, None] - self._box_centers
        offsets = np.abs(delta) - self._box_half_extents
        outside = delta - np.clip(delta, -self._box_half_extents, self._box_half_extents)
        outside_length = np.linalg.norm(outside, axis=-1)
        closest_axis = offsets.argmax(axis=-1)
        inside_normal = np.eye(2)[closest_axis] * np.where(delta < 0, -1, 1)
        box_normals = np.where(outside_length[..., None] > 0,
                               outside / np.maximum(outside_length[..., None], 1e-12), inside_normal)
        box_distances = outside_length + np.minimum(offsets.max(axis=-1), 0)

        circle_delta = points[:, None] - self._circle_centers
        circle_length = np.linalg.norm(circle_delta, axis=-1)
        circle_normals = np.where(circle_length[..., None] > 0,
                                  circle_delta / np.maximum(circle_length[..., None], 1e-12), [1.0, 0.0])
        distances = [box_distances, circle_length - self._circle_radii]
        normals = [box_normals, circle_normals]
        if self._wall_extents is not None:
            distances.append(np.tile(self._wall_extents, 2) + np.hstack((-points, points)))
            normals.append(np.broadcast_to(np.vstack((-np.eye(2), np.eye(2))), (len(points), 4, 2)))
        return np.concatenate(distances, axis=1), np.concatenate(normals, axis=1)

    def obstacle_surface_distances(self, search_distance):
        """Return the closest surface distance of each nearby robot–obstacle pair."""
        distances = []
        for robot in self.robots:
            lower, upper = robot.bounds()
            overlaps = p.getOverlappingObjects(lower - search_distance, upper + search_distance,
                                               physicsClientId=self.client_id) or ()
            candidates = self.obstacle_ids.intersection(body for body, _ in overlaps)
            for obstacle in sorted(candidates):
                contacts = p.getClosestPoints(robot.body, obstacle, search_distance, physicsClientId=self.client_id)
                if contacts:
                    distances.append(min(contact[8] for contact in contacts))
        return np.asarray(distances, dtype=float)

    def focus(self, center):
        if self.render:
            p.resetDebugVisualizerCamera(cameraDistance=15, cameraYaw=0, cameraPitch=-60,
                                         cameraTargetPosition=(*center, 0.2), physicsClientId=self.client_id)

    def draw_formation(self, positions, edges):
        if self.render:
            for i, j in edges:
                self._debug_lines[i, j] = p.addUserDebugLine(
                    (*positions[i], 0.35), (*positions[j], 0.35), (0.2, 0.6, 1.0),
                    replaceItemUniqueId=self._debug_lines.get((i, j), -1), physicsClientId=self.client_id,
                )

    def _add_walls(self, half_extents):
        x_limit, y_limit = half_extents
        ids = set()
        for sign in (-1, 1):
            for position, extents in (
                ((sign * (x_limit + 0.15), 0, 0.5), (0.15, y_limit + 0.3, 0.5)),
                ((0, sign * (y_limit + 0.15), 0.5), (x_limit, 0.15, 0.5)),
            ):
                dimensions = {"halfExtents": extents}
                shapes = self._make_shapes(p.GEOM_BOX, dimensions, dimensions, (0.6, 0.6, 0.6, 1))
                ids.add(self._place_barrier(position, shapes))
        return ids

    def _add_obstacles(self, obstacles, scale):
        ids, shapes = set(), {}
        for obstacle in obstacles:
            if isinstance(obstacle, Box):
                extents = tuple(scale * value / 2 for value in obstacle.size)
                key = (p.GEOM_BOX, *extents)
                collision = visual = {"halfExtents": extents}
            else:
                radius, height = scale * obstacle.radius, scale * obstacle.height
                key = (p.GEOM_CYLINDER, radius, height)
                collision = {"radius": radius, "height": height}
                visual = {"radius": radius, "length": height}
            if key not in shapes:
                shapes[key] = self._make_shapes(key[0], collision, visual, (0.25, 0.32, 0.29, 1.0))
            center = tuple(scale * value for value in obstacle.center)
            ids.add(self._place_barrier(center, shapes[key]))
        return ids

    def _make_shapes(self, geometry, collision, visual, color):
        return (
            p.createCollisionShape(geometry, **collision, physicsClientId=self.client_id),
            p.createVisualShape(geometry, **visual, rgbaColor=color, physicsClientId=self.client_id),
        )

    def _place_barrier(self, position, shapes):
        collision, visual = shapes
        body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
                                 basePosition=position, physicsClientId=self.client_id)
        p.setCollisionFilterGroupMask(body, -1, 2, 3, physicsClientId=self.client_id)
        return body

    def close(self):
        if self.client_id is not None and p.isConnected(physicsClientId=self.client_id):
            p.disconnect(physicsClientId=self.client_id)
        self.client_id = None
