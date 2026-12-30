import asyncio
import json
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from brainPolicy import perceive_obstacles
from brainValue import ACTION_NAMES
from training import DrivingSimulation

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CHECKPOINT_FILE = BASE_DIR / "checkpoints" / "value_brain_latest.npz"

app = FastAPI(title="Self-Driving Stage-2 WebApp")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

VEHICLE_COLORS = {
    "car": ["#e63946", "#3a86ff", "#f4a261", "#e9ecef", "#9b5de5", "#2a9d8f"],
    "truck": ["#d97706", "#475569", "#dc2626", "#1d4ed8"],
    "bus": ["#f59e0b", "#0ea5e9", "#10b981", "#f8fafc"],
}


def classify_obstacle(idx: int) -> Dict[str, str]:
    """Assigns a consistent top-down vehicle type and color per obstacle index."""
    if idx % 5 == 0:
        vtype = "bus"
    elif idx % 3 == 0:
        vtype = "truck"
    else:
        vtype = "car"
    palette = VEHICLE_COLORS[vtype]
    return {"type": vtype, "color": palette[idx % len(palette)]}


def build_frame_payload(
    sim: DrivingSimulation,
    state,
    running: bool,
    greedy: bool,
    temperature: float,
    total_reward: float,
    crashed_flash: int,
    level_flash: int,
) -> Dict:
    p = perceive_obstacles(
        sim.car_x, sim.car_y, sim.speed, sim.car_width, sim.level_cfg.obstacles
    )
    mask = sim._feasibility_mask(p)
    q_vals = sim.brain.predict_values(state)
    effective_temp = 0.05 if greedy else temperature
    probs = sim.brain.softmax_probs(q_vals, temperature=effective_temp, feasibility_mask=mask)

    obstacles_payload: List[Dict] = []
    for idx, obs in enumerate(sim.level_cfg.obstacles):
        if -260.0 <= (obs.y - sim.car_y) <= 1100.0:
            meta = classify_obstacle(idx)
            obstacles_payload.append(
                {
                    "x": round(obs.x, 2),
                    "y": round(obs.y, 2),
                    "w": round(obs.width, 2),
                    "h": round(obs.height, 2),
                    "vx": round(obs.vx, 2),
                    "type": meta["type"],
                    "color": meta["color"],
                }
            )

    return {
        "running": running,
        "roadHalfWidth": sim.road_half_width,
        "car": {
            "x": round(sim.car_x, 2),
            "y": round(sim.car_y, 2),
            "w": sim.car_width,
            "h": sim.car_height,
            "desiredX": round(sim.desired_x, 2),
            "speed": round(sim.speed, 2),
            "action": sim.current_action,
            "actionName": ACTION_NAMES[sim.current_action],
        },
        "level": sim.level_cfg.level,
        "maxLevel": sim.level_mgr.max_level,
        "targetY": round(sim.level_cfg.target_y, 2),
        "totalReward": round(total_reward, 1),
        "crashes": sim.crash_counts(),
        "lastCrash": sim.crash_reason,
        "crashedFlash": crashed_flash > 0,
        "levelFlash": level_flash > 0,
        "lookahead": round(p.lookahead_dist, 1),
        "rays": [round(float(r), 3) for r in p.rays],
        "probs": [round(float(pr), 3) for pr in probs],
        "actionNames": ACTION_NAMES,
        "obstacles": obstacles_payload,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.websocket("/ws")
async def simulation_ws(ws: WebSocket) -> None:
    await ws.accept()

    sim = DrivingSimulation(checkpoint_path=CHECKPOINT_FILE)
    sim.load_brain()

    state = sim.reset_episode(start_level=1)
    running = True
    speed_mult = 1
    greedy = False
    temperature = 0.25
    total_reward = 0.0
    crashed_flash = 0
    level_flash = 0

    try:
        while True:
            # Drain any queued UI control messages without blocking the frame loop
            while True:
                try:
                    raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=0.0005)
                except asyncio.TimeoutError:
                    break

                msg = json.loads(raw_msg)
                cmd = msg.get("cmd")
                if cmd == "toggle_run":
                    running = not running
                elif cmd == "set_running":
                    running = bool(msg.get("value", True))
                elif cmd == "reset":
                    start_lvl = int(msg.get("level", 1))
                    state = sim.reset_episode(start_level=start_lvl)
                    total_reward = 0.0
                    crashed_flash = 0
                    level_flash = 0
                elif cmd == "set_speed":
                    speed_mult = max(1, min(6, int(msg.get("value", 1))))
                elif cmd == "set_greedy":
                    greedy = bool(msg.get("value", False))
                elif cmd == "set_temp":
                    temperature = max(0.05, min(1.5, float(msg.get("value", 0.25))))

            if running:
                effective_temp = 0.05 if greedy else temperature
                for _ in range(speed_mult):
                    next_state, stats, done = sim.step(state, temperature=effective_temp)
                    total_reward += stats.reward
                    state = next_state

                    if stats.level_cleared:
                        level_flash = 30
                    if done:
                        crashed_flash = 25
                        sim.save_brain()
                        start_lvl = sim.level_mgr.pick_training_start_level(frontier_ratio=0.6)
                        state = sim.reset_episode(start_level=start_lvl)
                        total_reward = 0.0
                        break

            if crashed_flash > 0:
                crashed_flash -= 1
            if level_flash > 0:
                level_flash -= 1

            payload = build_frame_payload(
                sim=sim,
                state=state,
                running=running,
                greedy=greedy,
                temperature=temperature,
                total_reward=total_reward,
                crashed_flash=crashed_flash,
                level_flash=level_flash,
            )
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(1 / 30)

    except WebSocketDisconnect:
        sim.save_brain()
    except Exception:
        sim.save_brain()
        raise