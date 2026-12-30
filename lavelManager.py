from dataclasses import dataclass
import random
from typing import List


@dataclass
class Obstacle:
    x: float
    y: float
    width: float
    height: float
    vx: float = 0.0
    lane: int = 1
    target_x: float = 0.0
    lane_cooldown: int = 0


@dataclass
class LevelConfig:
    level: int
    target_y: float
    obstacles: List[Obstacle]
    speed_cap: float


class LevelManager:
    def __init__(self, road_half_width: float = 200.0, base_target_dist: float = 950.0, num_lanes: int = 4):
        self.road_half_width = road_half_width
        self.base_target_dist = base_target_dist
        self.num_lanes = max(2, num_lanes)
        self.level = 1
        self.max_level = 1

        # Lane centers evenly spaced across usable road width
        usable_half = road_half_width * 0.72
        if self.num_lanes == 1:
            self.lane_centers = [0.0]
        else:
            self.lane_centers = [
                -usable_half + (2.0 * usable_half) * (i / (self.num_lanes - 1))
                for i in range(self.num_lanes)
            ]

    def lane_x(self, lane_idx: int) -> float:
        idx = max(0, min(self.num_lanes - 1, lane_idx))
        return self.lane_centers[idx]

    def build_level(self, level: int, start_y: float = 0.0) -> LevelConfig:
        self.level = max(1, level)
        if self.level > self.max_level:
            self.max_level = self.level

        # Gentler obstacle count and speed cap scaling ("less" intensity/values)
        num_obstacles = min(14, 2 + self.level)
        target_y = start_y + self.base_target_dist + (self.level - 1) * 90.0
        speed_cap = min(16.0, 9.0 + self.level * 0.45)

        obstacles: List[Obstacle] = []
        span = max(300.0, target_y - start_y - 220.0)
        step_y = span / max(1, num_obstacles)

        for i in range(num_obstacles):
            obs_y = start_y + 220.0 + i * step_y + random.uniform(-15.0, 15.0)
            lane = i % self.num_lanes
            obs_x = self.lane_x(lane)
            obs_w = random.uniform(34.0, 44.0)
            obs_h = random.uniform(28.0, 38.0)
            cooldown = random.randint(80, 220)
            obstacles.append(
                Obstacle(
                    x=obs_x,
                    y=obs_y,
                    width=obs_w,
                    height=obs_h,
                    vx=0.0,
                    lane=lane,
                    target_x=obs_x,
                    lane_cooldown=cooldown,
                )
            )

        return LevelConfig(level=self.level, target_y=target_y, obstacles=obstacles, speed_cap=speed_cap)

    def update_obstacles(self, obstacles: List[Obstacle], level: int) -> None:
        """Gentle lane-to-lane motion: obstacles stay in a lane and rarely glide to an adjacent lane."""
        # Very low chance of a gentle lane change starting around level 2+
        change_prob = min(0.012, 0.002 * max(0, level - 1))

        for obs in obstacles:
            if obs.lane_cooldown > 0:
                obs.lane_cooldown -= 1
            elif random.random() < change_prob:
                candidates = [c for c in (obs.lane - 1, obs.lane + 1) if 0 <= c < self.num_lanes]
                if candidates:
                    new_lane = random.choice(candidates)
                    # Only switch if no obstacle is right next to target spot
                    occupied = any(
                        other is not obs
                        and abs(other.x - self.lane_x(new_lane)) < 36.0
                        and abs(other.y - obs.y) < 95.0
                        for other in obstacles
                    )
                    if not occupied:
                        obs.lane = new_lane
                        obs.target_x = self.lane_x(new_lane)
                        obs.lane_cooldown = random.randint(140, 300)

            # Smooth, gentle glide toward target lane X (not erratic bouncing)
            diff_x = obs.target_x - obs.x
            obs.vx = max(-0.65, min(0.65, diff_x * 0.04))
            obs.x += obs.vx
            if abs(diff_x) < 0.5:
                obs.x = obs.target_x
                obs.vx = 0.0

    def advance_level(self, current_y: float) -> LevelConfig:
        return self.build_level(self.level + 1, start_y=current_y)

    def pick_training_start_level(self, frontier_ratio: float = 0.7) -> int:
        if self.max_level <= 1:
            return 1
        if random.random() < frontier_ratio:
            return random.choice([self.max_level, max(1, self.max_level - 1)])
        return random.randint(1, self.max_level - 1)