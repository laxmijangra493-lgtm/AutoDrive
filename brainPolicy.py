from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
from lavelManager import Obstacle


@dataclass
class Perception:
    lookahead_dist: float
    rays: List[float]                  # normalized [0.0, 1.0] distances
    nearest_obs: Optional[Obstacle]
    obs_distance: float                # distance ahead to nearest obstacle (inf if none)
    obs_rel_x: float                   # nearest_obs.x - car_x
    min_left_shift: float              # min lateral shift left to clear obstacle + margin
    min_right_shift: float             # min lateral shift right to clear obstacle + margin


def compute_lookahead(speed: float, base_dist: float = 140.0, speed_gain: float = 8.0) -> float:
    return base_dist + max(0.0, speed) * speed_gain


def compute_target_speed(
    obs_distance: float,
    v_max: float,
    v_min: float = 3.0,
    d_brake: float = 220.0,
    d_stop: float = 45.0,
) -> float:
    """Decrease speed smoothly as an obstacle gets closer; keep v_min above zero to avoid stalling."""
    if not math.isfinite(obs_distance) or obs_distance >= d_brake:
        return v_max
    if obs_distance <= d_stop:
        return v_min
    ratio = (obs_distance - d_stop) / max(1e-6, (d_brake - d_stop))
    return v_min + (v_max - v_min) * ratio


def perceive_obstacles(
    car_x: float,
    car_y: float,
    car_speed: float,
    car_width: float,
    obstacles: List[Obstacle],
    safety_margin: float = 14.0,
    num_rays: int = 7,
) -> Perception:
    lookahead = compute_lookahead(car_speed)

    # Forward fan of rays from -45 deg to +45 deg (0 = straight ahead along +y)
    rays: List[float] = []
    angles = [
        (-math.pi / 4.0) + (math.pi / 2.0) * (i / max(1, num_rays - 1))
        for i in range(num_rays)
    ]
    for ang in angles:
        dx = math.sin(ang)
        dy = math.cos(ang)
        min_hit = lookahead
        steps = 20
        for s in range(1, steps + 1):
            dist = (lookahead * s) / steps
            px = car_x + dx * dist
            py = car_y + dy * dist
            for obs in obstacles:
                if (
                    abs(px - obs.x) <= obs.width * 0.5 + car_width * 0.3
                    and abs(py - obs.y) <= obs.height * 0.5 + car_width * 0.3
                ):
                    if dist < min_hit:
                        min_hit = dist
                    break
        rays.append(max(0.0, min(1.0, min_hit / lookahead)))

    # Find nearest obstacle ahead inside lookahead
    nearest: Optional[Obstacle] = None
    best_dist = float("inf")
    for obs in obstacles:
        dy_ahead = obs.y - car_y
        if 0.0 <= dy_ahead <= lookahead:
            dist = math.hypot(obs.x - car_x, dy_ahead)
            if dist < best_dist:
                best_dist = dist
                nearest = obs

    if nearest is None:
        return Perception(
            lookahead_dist=lookahead,
            rays=rays,
            nearest_obs=None,
            obs_distance=float("inf"),
            obs_rel_x=0.0,
            min_left_shift=0.0,
            min_right_shift=0.0,
        )

    # Required lateral offset (relative to car_x) to clear obstacle's left or right edge
    obs_left_edge = nearest.x - (nearest.width * 0.5 + car_width * 0.5 + safety_margin)
    obs_right_edge = nearest.x + (nearest.width * 0.5 + car_width * 0.5 + safety_margin)

    # Negative delta = shift left, positive delta = shift right
    min_left_shift = min(0.0, obs_left_edge - car_x)
    min_right_shift = max(0.0, obs_right_edge - car_x)

    return Perception(
        lookahead_dist=lookahead,
        rays=rays,
        nearest_obs=nearest,
        obs_distance=best_dist,
        obs_rel_x=nearest.x - car_x,
        min_left_shift=min_left_shift,
        min_right_shift=min_right_shift,
    )


def compute_excess_turn_penalty(
    chosen_shift_x: float,
    min_left_shift: float,
    min_right_shift: float,
    has_obstacle_ahead: bool,
    penalty_weight: float = 0.0025,
) -> Tuple[float, float]:
    """
    Returns (excess_amount, negative_reward).
    Penalizes shifting farther right or left than needed to clear the obstacle.
    """
    if not has_obstacle_ahead:
        # When no obstacle is ahead, any large lateral swerve from straight is excess
        excess = max(0.0, abs(chosen_shift_x) - 10.0)
    elif chosen_shift_x > 0.0:
        # Moving right: needed right shift is min_right_shift
        excess = max(0.0, chosen_shift_x - min_right_shift)
    elif chosen_shift_x < 0.0:
        # Moving left: needed left magnitude is abs(min_left_shift)
        excess = max(0.0, abs(chosen_shift_x) - abs(min_left_shift))
    else:
        excess = 0.0

    reward = -penalty_weight * (excess ** 2)
    return excess, reward