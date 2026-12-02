"""Record playback positions and draw a top-down trajectory after the episode."""

from datetime import datetime

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

from robot_rl.maps.layouts import Box


class TrajectoryRecorder:
    def __init__(self, output_dir, seed):
        self.output_dir = output_dir
        self.seed = seed
        self._positions = []

    def start(self, env):
        self._positions = [env.world.robot_states()[0]]
        self._map = env.obstacle_map or "open"
        self._n_leaders = env.n_leaders
        self._goal = env.goal_position
        self._obstacles = env.world.obstacles
        self._scale = env.course.scale
        self._walls = env.course.half_extents if env.enable_walls else None

    def record(self, positions):
        self._positions.append(positions.copy())

    def save(self, reason):
        if len(self._positions) < 2:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = self.output_dir / f"{self._map}_seed{self.seed}_{stamp}.png"
        self._plot(reason).savefig(path, dpi=180)
        self._positions.clear()
        return path.resolve()

    def _plot(self, reason):
        figure = Figure(figsize=(10, 6.2), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        axes.set(aspect="equal", xlabel="World x (m)", ylabel="World y (m)")
        axes.set_axisbelow(True)
        axes.grid(color="0.89")

        if self._walls is not None:
            x, y = self._walls
            axes.add_patch(Rectangle((-x, -y), 2 * x, 2 * y, fill=False, edgecolor="0.35", linewidth=1.1))
        for obstacle in self._obstacles:
            center = self._scale * np.asarray(obstacle.center[:2])
            style = {"facecolor": "0.78", "edgecolor": "0.45", "linewidth": 0.8, "zorder": 1}
            if isinstance(obstacle, Box):
                size = self._scale * np.asarray(obstacle.size[:2])
                axes.add_patch(Rectangle(center - size / 2, *size, **style))
            else:
                axes.add_patch(Circle(center, self._scale * obstacle.radius, **style))

        positions = np.stack(self._positions)
        for i, track in enumerate(positions.transpose(1, 0, 2)):
            leader = i < self._n_leaders
            label = f"L{i + 1}" if leader else f"F{i - self._n_leaders + 1}"
            line, = axes.plot(*track.T, "-" if leader else "--", linewidth=1.5, label=label)
            color = line.get_color()
            axes.plot(*track[0], "o", color=color, markerfacecolor="white", markersize=4, zorder=4)
            axes.plot(*track[-1], "x", color=color, markersize=5, zorder=4)

        axes.plot(*self._goal, "*", color="#12705e", markeredgecolor="white", markersize=13, label="Goal", zorder=5)
        handles, labels = axes.get_legend_handles_labels()
        handles.extend((Line2D([], [], marker="o", markerfacecolor="white", color="0.25", linestyle="none"),
                        Line2D([], [], marker="x", color="0.25", linestyle="none")))
        axes.legend(handles, [*labels, "Start", "Last position"], loc="upper center", bbox_to_anchor=(0.5, -0.13),
                    ncols=5, frameon=False)
        axes.set_title(f"{self._map}  |  seed {self.seed}  |  {len(positions) - 1} steps  |  {reason}")
        return figure
