import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from dataclasses import dataclass
import numpy.typing as npt
from matplotlib.collections import PatchCollection
from matplotlib import patches
from matplotlib.axes import Axes


from cobelspike.mazes_perimeters import (
    _setup_square,
    _setup_l,
    _setup_m,
    _setup_rectangular,
    _setup_t,
    _setup_plus,
)


@dataclass
class EnvConfig:
    type: str
    params: float
    size: float
    obstacles: list
    goals: list


class Environment:
    """
    A 2D spatial navigation environment managing walls, obstacles, and goals.

    This class provides geometric utilities for reinforcement learning agents,
    including collision detection, visibility-masked raycasting, and reward
    attribution based on spatial goals.
    """

    def __init__(self, config: dict) -> None:
        """
        Initialize the environment, generate boundaries, and place objects.

        This constructor parses the configuration, builds the perimeter walls
        based on the maze type, and iterates through obstacle and goal lists
        to populate the environment.

        Parameters
        ----------
        config : dict
            Dictionary containing 'type', 'params', 'size', 'obstacles', and 'goals'.
        """
        self.walls: npt.NDArray[np.float64] = np.empty((0, 2, 2))
        self.wall_dirs: npt.NDArray[int] = np.empty((0,), dtype=int)
        
        config["size"] = config.get("size", 1.0)
        self.env_size = config["size"]
        
        cfg = EnvConfig(**{k: v for k, v in config.items()})

        if cfg.type == "Square":
            self._add_wall_batch(*_setup_square(cfg.size))
        if cfg.type == "M":
            self._add_wall_batch(*_setup_m(cfg.params, cfg.size))
        if cfg.type == "L":
            self._add_wall_batch(*_setup_l(cfg.params, cfg.size))
        if cfg.type == "T":
            self._add_wall_batch(*_setup_t(cfg.params, cfg.size))
        if cfg.type == "Rectangular":
            self._add_wall_batch(*_setup_rectangular(cfg.params, cfg.size))
        if cfg.type == "Plus":
            self._add_wall_batch(*_setup_plus(cfg.params, cfg.size))

        self.perimeter_wall_number = len(self.walls)

        if cfg.obstacles:
            self.num_obstacles = len(cfg.obstacles)
            for obs in cfg.obstacles:
                self._add_rect_obstacle(*obs)
        else:
            self.num_obstacles = 0

        # Handle goals
        self.num_goals = len(cfg.goals) if cfg.goals is not None else 0
        self.goals: npt.NDArray[np.float64] = np.empty((0, 4))
        if cfg.goals:
            for goal in cfg.goals:
                self._add_goal(*goal)

    def get_env(self) -> dict:
        """
        Return a serializable dictionary of the current environment geometry.

        Returns
        -------
        dict
            A dictionary containing 'walls' (NDArray), 'perimeter_count' (int),
            'obstacles_count' (int), and 'goals' (NDArray).
        """
        return {
            "walls": self.walls.copy(),
            "perimeter_count": self.perimeter_wall_number,
            "obstacles_count": self.num_obstacles,
            "goals": self.goals.copy() if self.goals is not None else np.empty((0, 4)),
        }

    def get_goal_center(
        self, agent_pos: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        Find the center of the goal currently occupied by the agent.

        Parameters
        ----------
        agent_pos : npt.NDArray[np.float64]
            The current [x, y] coordinates of the agent.

        Returns
        -------
        npt.NDArray[np.float64]
            The [x, y] coordinates of the center of the triggered goal.
            Returns current agent_pos if no goal is found at that location.
        """
        if self.goals.size == 0:
            return agent_pos

        goal_centers = self.goals[:, 2:]
        distances = np.linalg.norm(goal_centers - agent_pos, axis=1)
        closest_idx = np.argmin(distances)

        if distances[closest_idx] <= self.goals[closest_idx, 1]:
            return goal_centers[closest_idx].copy()

        return agent_pos

    def _change_obstacles(self, new_obstacles: list) -> None:
        """
        Remove all current obstacles and replace them with a new set.

        Parameters
        ----------
        new_obstacles : list
            List of obstacle definitions: [width, height, (cx, cy)].
        """
        self.walls = self.walls[: self.perimeter_wall_number]
        self.wall_dirs = self.wall_dirs[: self.perimeter_wall_number]
        self.num_obstacles = len(new_obstacles) if new_obstacles else 0

        if new_obstacles:
            for obs in new_obstacles:
                self._add_rect_obstacle(*obs)

    def _change_goal(self, new_goals: list) -> None:
        """
        Remove all current goals and replace them with a new set.

        Parameters
        ----------
        new_goals : list
            List of goal definitions: [value, radius, (cx, cy)].
        """
        self.goals = np.empty((0, 4))
        self.num_goals = len(new_goals) if new_goals else 0

        if new_goals:
            for goal in new_goals:
                self._add_goal(*goal)

    def modify_environment(self, new_obstacles: list, new_goals: list) -> None:
        """
        Update both obstacles and goals in a single call.

        Parameters
        ----------
        new_obstacles : list
            List of new obstacle parameters.
        new_goals : list
            List of new goal parameters.
        """
        if len(new_obstacles) != 0:
            self._change_obstacles(new_obstacles)
        if len(new_goals) != 0:
            self._change_goal(new_goals)

    def _add_goal(
        self, value: float, radius: float, center: tuple[float, float]
    ) -> None:
        """
        Append a single goal to the internal goals array.

        Parameters
        ----------
        value : float
            The reward value of the goal.
        radius : float
            The detection radius for the goal.
        center : tuple[float, float]
            The (x, y) coordinates of the goal center.
        """
        self.goals = np.vstack(
            [self.goals, np.array([value, radius, center[0], center[1]])]
        )

    def _add_wall_batch(
        self,
        p1s: npt.NDArray[np.float64],
        p2s: npt.NDArray[np.float64],
        dirs: npt.NDArray[int],
    ) -> None:
        """
        Stack a batch of wall segments into the environment arrays.

        Parameters
        ----------
        p1s : npt.NDArray[np.float64]
            Starting points for each wall segment.
        p2s : npt.NDArray[np.float64]
            Ending points for each wall segment.
        dirs : npt.NDArray[int]
            Direction indices for each wall segment.
        """
        new_walls = np.stack([p1s, p2s], axis=1)
        self.walls = np.vstack([self.walls, new_walls])
        self.wall_dirs = np.append(self.wall_dirs, dirs)

    def _add_rect_obstacle(
        self, w: float, h: float, center: tuple[float, float]
    ) -> None:
        """
        Create a rectangular obstacle composed of four individual wall segments.

        Parameters
        ----------
        w : float
            Width of the rectangle.
        h : float
            Height of the rectangle.
        center : tuple[float, float]
            The (x, y) coordinates of the rectangle center.
        """
        cx, cy = center
        hw, hh = w / 2, h / 2
        p = [
            (cx - hw, cy + hh),
            (cx + hw, cy + hh),
            (cx + hw, cy - hh),
            (cx - hw, cy - hh),
        ]
        self._add_wall_batch(
            np.array([p[0], p[1], p[2], p[3]]),
            np.array([p[1], p[2], p[3], p[0]]),
            np.array([2, 3, 0, 1]),
        )

    def is_inside_perimeter(self, point: np.ndarray) -> bool:
        """
        Check if a point is within the outer perimeter boundary.

        Parameters
        ----------
        point : np.ndarray
            The (x, y) coordinate to check.

        Returns
        -------
        bool
            True if the point is inside the perimeter.
        """
        px, py = point
        
        def point_on_segment(p, a, b, tol=1e-9):
            """Check if point p lies on segment ab."""
            (px, py), (x1, y1), (x2, y2) = p, a, b
    
            # Check collinearity via cross product
            cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
            if abs(cross) > tol:
                return False
    
            # Check if within bounding box
            dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
            return dot <= tol
    
        is_inside = False
        for wall in self.walls[: self.perimeter_wall_number]:
            p1, p2 = wall[0], wall[1]
            # Explicit boundary check
            if point_on_segment((px, py), p1, p2):
                return True
        
            if (p1[1] > py) != (p2[1] > py):
                intersect_x = p1[0] + (py - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])
                if px < intersect_x:
                    is_inside = not is_inside
        return is_inside

    def is_outside_obstacles(self, point: np.ndarray) -> bool:
        """
        Check if a point is outside all defined obstacles.

        Parameters
        ----------
        point : np.ndarray
            The (x, y) coordinate to check.

        Returns
        -------
        bool
            True if the point is NOT inside an obstacle.
        """
        px, py = point
        hit_count = 0
        for wall in self.walls[self.perimeter_wall_number :]:
            p1, p2 = wall[0], wall[1]
            if (p1[1] > py) != (p2[1] > py):
                intersect_x = p1[0] + (py - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])
                if px < intersect_x:
                    hit_count += 1
        return hit_count % 2 == 0

    def is_inside(self, point: np.ndarray) -> bool:
        """
        Check if a point is in valid, navigable space.

        Parameters
        ----------
        point : np.ndarray
            The (x, y) coordinate to check.

        Returns
        -------
        bool
            True if inside perimeter and outside all obstacles.
        """
        return self.is_inside_perimeter(point) and self.is_outside_obstacles(point)

    def get_distance_to_walls(self, point: np.ndarray) -> npt.NDArray[np.float64]:
        """
        Calculate orthogonal distance to every wall segment in the environment.

        Parameters
        ----------
        point : np.ndarray
            The current (x, y) coordinate of the agent.

        Returns
        -------
        npt.NDArray[np.float64]
            Array of distances. Returns np.inf for non-aligned walls.
        """
        px, py = point
        n_walls = len(self.walls)
        distances = np.full(n_walls, np.inf)
        p1, p2 = self.walls[:, 0, :], self.walls[:, 1, :]
        x_min, x_max = np.minimum(p1[:, 0], p2[:, 0]), np.maximum(p1[:, 0], p2[:, 0])
        y_min, y_max = np.minimum(p1[:, 1], p2[:, 1]), np.maximum(p1[:, 1], p2[:, 1])

        for i in range(n_walls):
            d_id = self.wall_dirs[i]
            if d_id == 0:  # Up
                if x_min[i] <= px <= x_max[i] and py <= p1[i, 1]:
                    distances[i] = p1[i, 1] - py
            elif d_id == 1:  # Right
                if y_min[i] <= py <= y_max[i] and px <= p1[i, 0]:
                    distances[i] = p1[i, 0] - px
            elif d_id == 2:  # Down
                if x_min[i] <= px <= x_max[i] and py >= p1[i, 1]:
                    distances[i] = py - p1[i, 1]
            elif d_id == 3:  # Left
                if y_min[i] <= py <= y_max[i] and px >= p1[i, 0]:
                    distances[i] = px - p1[i, 0]
        return distances

    def get_wall_centers(self) -> npt.NDArray[np.float64]:
        """
        Calculate the midpoint of every wall segment in the environment.

        Returns
        -------
        npt.NDArray[np.float64]
            Array of [x, y] coordinates for each wall's center point.
        """
        return self.walls.mean(axis=1)

    def get_goal_value(self, pos: npt.NDArray[np.float64]) -> float:
        """
        Retrieve the reward value of the goal the agent is currently within.

        Parameters
        ----------
        pos : npt.NDArray[np.float64]
            The current (x, y) coordinate of the agent.

        Returns
        -------
        float
            The reward value of the goal, or 0.0 if not inside any goal.
        """
        if self.goals.size == 0:
            return 0.0
        px, py = pos
        sq_distances = (self.goals[:, 2] - px) ** 2 + (self.goals[:, 3] - py) ** 2
        inside_mask = sq_distances <= self.goals[:, 1] ** 2
        if np.any(inside_mask):
            return float(self.goals[inside_mask][0, 0])
        return 0.0

    def _helper_plot(self, ax: Axes) -> None:
        """
        Internal utility for rendering environment geometry on a Matplotlib axis.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis to plot the environment on.
        """
        perimeter_walls = self.walls[: self.perimeter_wall_number]
        lc_perimeter = LineCollection(
            perimeter_walls, colors="black", linewidths=3, zorder=3
        )
        ax.add_collection(lc_perimeter)

        if self.num_obstacles > 0:
            obstacle_patches = []
            for i in range(self.num_obstacles):
                start_idx = self.perimeter_wall_number + (i * 4)
                vertices = self.walls[start_idx : start_idx + 4][:, 0, :]
                rect = patches.Polygon(vertices, closed=True, color="red", alpha=0.5)
                obstacle_patches.append(rect)
            ax.add_collection(
                PatchCollection(obstacle_patches, match_original=True, zorder=2)
            )

        if self.goals.size > 0:
            goal_patches = []
            for goal in self.goals:
                val, radius, cx, cy = goal
                circle = patches.Circle((cx, cy), radius, color="green", alpha=0.3)
                goal_patches.append(circle)
                ax.text(
                    cx,
                    cy,
                    f"v:{val}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="darkgreen",
                )
            ax.add_collection(
                PatchCollection(goal_patches, match_original=True, zorder=2)
            )

    def plot_env(self) -> None:
        """Render the environment geometry and wall orientation vectors."""
        fig, ax = plt.subplots(figsize=(6, 6))
        self._helper_plot(ax)
        mids = self.walls.mean(axis=1)
        dir_vectors = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])[self.wall_dirs]
        ax.quiver(
            mids[:, 0],
            mids[:, 1],
            dir_vectors[:, 0],
            dir_vectors[:, 1],
            color="red",
            pivot="middle",
            scale=25,
        )
        ax.set_aspect("equal")
        plt.grid(True, alpha=0.3)
        plt.show()

    def get_distance_to_visible_walls(
        self, point: np.ndarray
    ) -> npt.NDArray[np.float64]:
        """
        Calculate distances only to the nearest wall in each cardinal direction.

        Parameters
        ----------
        point : np.ndarray
            The current (x, y) coordinate of the agent.

        Returns
        -------
        npt.NDArray[np.float64]
            Filtered array of distances where occluded walls are set to np.inf.
        """
        px, py = point
        n_walls = len(self.walls)
        distances = self.get_distance_to_walls(point)

        for d in range(4):
            mask = self.wall_dirs == d
            if np.any(mask):
                dir_distances = distances[mask]
                min_d = np.min(dir_distances)
                if min_d < np.inf:
                    distances[mask & (distances > min_d + 1e-5)] = np.inf
        return distances

    def plot_wall_distances(self, point: np.ndarray) -> None:
        """
        Visualize the distance rays to the closest visible walls from a point.

        Parameters
        ----------
        point : np.ndarray
            The (x, y) coordinate of the agent.
        """
        distances = self.get_distance_to_visible_walls(point)
        px, py = point
        fig, ax = plt.subplots(figsize=(8, 8))
        for wall in self.walls:
            ax.plot(wall[:, 0], wall[:, 1], "k-", lw=2, alpha=0.8)

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for i, dist in enumerate(distances):
            if np.isinf(dist):
                continue
            d_id = self.wall_dirs[i]
            tx, ty = px, py
            if d_id == 0:
                ty += dist
            elif d_id == 1:
                tx += dist
            elif d_id == 2:
                ty -= dist
            elif d_id == 3:
                tx -= dist

            ax.plot([px, tx], [py, ty], "--", color=colors[d_id], lw=2)
            ax.scatter(tx, ty, color=colors[d_id], s=60, edgecolors="white", zorder=4)

        ax.scatter(px, py, c="black", s=120, marker="*", zorder=6)
        ax.set_aspect("equal")
        plt.show()


if __name__ == "__main__":
    type = {
        "type": "Square",
        "params": 1,
        "obstacles": [
            [0.1, 0.05, (0.1, 0.1)],
            [0.1, 0.05, (0.2, 0.2)],
        ],
        "goals": [
            [1, 0.05, (0.3, 0.3)],
        ],
    }
    E = Environment(type)
    E.plot_env()

    type = {
        "type": "L",
        "params": 0.2,
        "obstacles": [
            [0.1, 0.05, (0.1, 0.1)],
            [0.1, 0.05, (0.2, 0.2)],
        ],
        "goals": [
            [1, 0.05, (0.3, 0.3)],
        ],
    }
    E = Environment(type)
    E.plot_env()

    type = {
        "type": "T",
        "params": 0.2,
        "obstacles": [
            [0.1, 0.05, (0.1, 0.1)],
            [0.1, 0.05, (0.2, 0.2)],
        ],
        "goals": [
            [1, 0.05, (0.3, 0.3)],
        ],
    }
    E = Environment(type)
    E.plot_env()

    type = {
        "type": "Rectangular",
        "params": 0.8,
        "obstacles": [
            [0.1, 0.05, (0.1, 0.1)],
            [0.1, 0.05, (0.2, 0.2)],
        ],
        "goals": [
            [1, 0.05, (0.3, 0.3)],
        ],
    }

    E = Environment(type)
    E.plot_env()

    type = {
        "type": "Plus",
        "params": 0.1,
        "obstacles": [
            [0.1, 0.05, (0.1, 0.1)],
            [0.1, 0.05, (0.2, 0.2)],
        ],
        "goals": [
            [1, 0.05, (0.3, 0.3)],
        ],
    }

    E = Environment(type)
    E.plot_env()

    type = {
        "type": "M",
        "params": 0.3,
        "obstacles": [
            [0.1, 0.05, (0.1, 0.1)],
            [0.1, 0.05, (0.2, 0.2)],
        ],
        "goals": [
            [1, 0.05, (0.3, 0.3)],
        ],
    }

    E = Environment(type)
    E.plot_env()
    print(E.get_distance_to_walls((-0.2, 0.2)))
    print(E.is_inside((0.2, 0.2)))
    print(E.get_goal_value((0.3, 0.1)))
