from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from lavelManager import LevelConfig, LevelManager
from brainPolicy import (
    Perception,
    compute_excess_turn_penalty,
    compute_target_speed,
    perceive_obstacles,
)
from brainValue import ReplayBuffer, ValueBrain


@dataclass
class CrashRecord:
    level: int
    reason: str
    car_x: float
    car_y: float
    speed: float
    step: int


@dataclass
class StepStats:
    reward: float
    level: int
    max_level: int
    crashed: bool
    crash_reason: str
    level_cleared: bool
    excess_turn: float
    target_speed: float


class DrivingSimulation:
    def __init__(
        self,
        road_half_width: float = 200.0,
        car_width: float = 28.0,
        car_height: float = 48.0,
        checkpoint_path: Optional[Union[str, Path]] = "checkpoints/value_brain_latest.npz",
    ):
        self.road_half_width = road_half_width
        self.car_width = car_width
        self.car_height = car_height
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

        self.level_mgr = LevelManager(road_half_width=road_half_width)
        self.state_dim = 13
        self.brain = ValueBrain(state_dim=self.state_dim, num_actions=4, hidden_dim=64, lr=8e-4)
        self.memory = ReplayBuffer(capacity=30000)

        self.car_x = 0.0
        self.car_y = 0.0
        self.speed = 6.0
        self.desired_x = 0.0
        self.current_action = 0
        self.step_count = 0
        self.decision_interval = 4
        self.crash_reason = "none"
        self.crash_history: List[CrashRecord] = []
        self.level_cfg: LevelConfig = self.level_mgr.build_level(1, start_y=0.0)

    def save_brain(self, filepath: Optional[Union[str, Path]] = None) -> Optional[Path]:
        target = Path(filepath) if filepath is not None else self.checkpoint_path
        if target is None:
            return None
        return self.brain.save_weights(target)

    def load_brain(self, filepath: Optional[Union[str, Path]] = None) -> bool:
        target = Path(filepath) if filepath is not None else self.checkpoint_path
        if target is None:
            return False
        return self.brain.load_weights(target)

    def crash_counts(self) -> Dict[str, int]:
        counts = Counter(rec.reason for rec in self.crash_history)
        return {"wall": counts["wall"], "obstacle": counts["obstacle"], "total": len(self.crash_history)}

    def format_crash_summary(self) -> str:
        counts = self.crash_counts()
        last_info = "none"
        if self.crash_history:
            last = self.crash_history[-1]
            last_info = f"{last.reason} at lvl={last.level}, x={last.car_x:.1f}, y={last.car_y:.1f}, v={last.speed:.1f}"
        return (
            f"Crashes -> total={counts['total']} | wall={counts['wall']} | "
            f"obstacle={counts['obstacle']} | last={last_info}"
        )

    def reset_episode(self, start_level: int = 1) -> np.ndarray:
        self.car_x = 0.0
        self.car_y = 0.0
        self.speed = 6.0
        self.desired_x = 0.0
        self.current_action = 0
        self.step_count = 0
        self.crash_reason = "none"
        self.level_cfg = self.level_mgr.build_level(start_level, start_y=0.0)
        perception = perceive_obstacles(self.car_x, self.car_y, self.speed, self.car_width, self.level_cfg.obstacles)
        return self._build_state(perception)

    def _corridor_score(self, target_x: float, lookahead_y: float) -> float:
        """Higher score = more clearance ahead around target_x."""
        min_clearance = lookahead_y
        for obs in self.level_cfg.obstacles:
            dy = obs.y - self.car_y
            if 0.0 <= dy <= lookahead_y:
                dx = abs(target_x - obs.x)
                safe_dx = (self.car_width + obs.width) * 0.5 + 14.0
                if dx < safe_dx:
                    min_clearance = min(min_clearance, dy)
        return min_clearance

    def _apply_path_action(self, action: int, p: Perception) -> float:
        prev_desired = self.desired_x
        bound = self.road_half_width - self.car_width * 0.65

        if action == 0:  # STAY_ALIGN (hold current x if obstacle is near; gently return to 0 only if clear)
            if p.nearest_obs is None and self._corridor_score(0.0, p.lookahead_dist * 0.7) > p.lookahead_dist * 0.5:
                self.desired_x = self.car_x * 0.75
            else:
                self.desired_x = self.car_x
        elif action == 1:  # SHIFT_LEFT
            shift = p.min_left_shift if (p.nearest_obs is not None and abs(p.min_left_shift) >= 12.0) else -45.0
            self.desired_x = float(np.clip(self.car_x + shift, -bound, bound))
        elif action == 2:  # SHIFT_RIGHT
            shift = p.min_right_shift if (p.nearest_obs is not None and abs(p.min_right_shift) >= 12.0) else 45.0
            self.desired_x = float(np.clip(self.car_x + shift, -bound, bound))
        elif action == 3:  # SLOW_HOLD
            self.desired_x = self.car_x

        return self.desired_x - prev_desired

    def _build_state(self, p: Perception) -> np.ndarray:
        obs_dist_norm = 1.0 if not math.isfinite(p.obs_distance) else min(1.0, p.obs_distance / max(1.0, p.lookahead_dist))
        obs_rel_x_norm = float(np.clip(p.obs_rel_x / max(1.0, self.road_half_width), -1.0, 1.0))
        speed_norm = float(np.clip(self.speed / max(1.0, self.level_cfg.speed_cap), 0.0, 1.5))
        car_x_norm = float(np.clip(self.car_x / max(1.0, self.road_half_width), -1.0, 1.0))
        target_dist_norm = float(np.clip((self.level_cfg.target_y - self.car_y) / 1000.0, 0.0, 2.0))
        level_norm = min(1.0, self.level_cfg.level / 20.0)

        vec = p.rays + [obs_dist_norm, obs_rel_x_norm, speed_norm, car_x_norm, target_dist_norm, level_norm]
        return np.array(vec, dtype=np.float32)

    def _corridor_clear(self, candidate_x: float, lookahead_y: float) -> bool:
        """Checks if candidate_x has no obstacle overlapping ahead within lookahead_y."""
        for obs in self.level_cfg.obstacles:
            if 0.0 <= (obs.y - self.car_y) <= lookahead_y:
                if abs(candidate_x - obs.x) < (self.car_width + obs.width) * 0.5 + 10.0:
                    return False
        return True

    def _feasibility_mask(self, p: Perception) -> np.ndarray:
        left_x = self.car_x + p.min_left_shift
        right_x = self.car_x + p.min_right_shift
        can_left = 1.0 if left_x >= -(self.road_half_width - self.car_width * 0.6) else 0.0
        can_right = 1.0 if right_x <= (self.road_half_width - self.car_width * 0.6) else 0.0
        return np.array([1.0, can_left, can_right, 1.0], dtype=np.float32)

    def _detect_crash_reason(self) -> str:
        if abs(self.car_x) + self.car_width * 0.5 >= self.road_half_width:
            return "wall"
        for obs in self.level_cfg.obstacles:
            if (
                abs(self.car_x - obs.x) < (self.car_width + obs.width) * 0.5
                and abs(self.car_y - obs.y) < (self.car_height + obs.height) * 0.5
            ):
                return "obstacle"
        return "none"

    def step(self, state: np.ndarray, temperature: float = 0.35) -> Tuple[np.ndarray, StepStats, bool]:
        self.step_count += 1
        prev_y = self.car_y

        p = perceive_obstacles(self.car_x, self.car_y, self.speed, self.car_width, self.level_cfg.obstacles)

        chosen_shift = 0.0
        if self.step_count % self.decision_interval == 1:
            mask = self._feasibility_mask(p)
            self.current_action, _, _ = self.brain.select_path(state, temperature=temperature, feasibility_mask=mask)
            chosen_shift = self._apply_path_action(self.current_action, p)

        v_cap = self.level_cfg.speed_cap * (0.45 if self.current_action == 3 else 1.0)
        target_speed = compute_target_speed(p.obs_distance, v_max=v_cap, v_min=2.5, d_brake=240.0, d_stop=55.0)
        self.speed += (target_speed - self.speed) * 0.28

        for obs in self.level_cfg.obstacles:
            self.level_mgr.update_obstacles(self.level_cfg.obstacles, self.level_cfg.level)
            if abs(obs.x) + obs.width * 0.5 > self.road_half_width:
                obs.vx *= -1.0

        self.car_x += (self.desired_x - self.car_x) * 0.28
        self.car_y += max(0.5, self.speed)

        progress_reward = (self.car_y - prev_y) * 0.08
        step_cost = -0.2
        excess_amt, excess_penalty = compute_excess_turn_penalty(
            chosen_shift_x=chosen_shift,
            min_left_shift=p.min_left_shift,
            min_right_shift=p.min_right_shift,
            has_obstacle_ahead=(p.nearest_obs is not None),
            penalty_weight=0.0015,
        )

        reward = progress_reward + step_cost + excess_penalty
        reason = self._detect_crash_reason()
        crashed = reason != "none"
        level_cleared = False
        done = False

        if crashed:
            self.crash_reason = reason
            self.crash_history.append(
                CrashRecord(
                    level=self.level_cfg.level,
                    reason=reason,
                    car_x=self.car_x,
                    car_y=self.car_y,
                    speed=self.speed,
                    step=self.step_count,
                )
            )
            reward = -100.0
            done = True
        elif self.car_y >= self.level_cfg.target_y:
            self.crash_reason = "none"
            reward += 50.0 + 10.0 * self.level_cfg.level
            level_cleared = True
            self.level_cfg = self.level_mgr.advance_level(self.car_y)

        next_p = perceive_obstacles(self.car_x, self.car_y, self.speed, self.car_width, self.level_cfg.obstacles)
        next_state = self._build_state(next_p)

        self.memory.push(state, self.current_action, reward, next_state, done)

        if len(self.memory) >= 64 and self.step_count % 2 == 0:
            s_b, a_b, r_b, ns_b, d_b = self.memory.sample(64)
            self.brain.train_batch(s_b, a_b, r_b, ns_b, d_b)

        stats = StepStats(
            reward=reward,
            level=self.level_cfg.level,
            max_level=self.level_mgr.max_level,
            crashed=crashed,
            crash_reason=reason,
            level_cleared=level_cleared,
            excess_turn=excess_amt,
            target_speed=target_speed,
        )
        return next_state, stats, done