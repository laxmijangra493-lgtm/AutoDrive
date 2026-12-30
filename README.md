<img width="1800" height="1800" alt="image" src="https://github.com/user-attachments/assets/8266fc3c-32b8-4b0e-91b1-27c838beaae1" />



# Self-Driving Stage-2 WebApp 

A FastAPI + WebSocket web application that streams a real-time reinforcement learning driving simulation to a browser canvas and lets you control playback, speed, exploration temperature, and greedy mode.

## Project Structure

Based on the current repository layout:

- `server.py` — FastAPI app, `/` route serving `static/index.html`, `/static` mount, and `/ws` WebSocket simulation loop.
- `training.py` — `DrivingSimulation` environment, stepping, episode resets, and checkpoint save/load logic.
- `brainPolicy.py` — Obstacle perception (`perceive_obstacles`) and ray/lookahead features.
- `brainValue.py` — Value network predictions, softmax action probabilities, and `ACTION_NAMES`.
- `run_train.py` — Standalone/CLI training entry point.
- `lavelManager.py` — Level configuration and curriculum/frontier sampling (note: check `training.py` imports if renaming).
- `checkpoints/value_brain_latest.npz` — Latest saved value-network checkpoint.
- `static/` — Frontend assets, including `index.html`.

## Prerequisites

- Python 3.10+ (recommended)
- Dependencies used by `server.py` and the simulation modules:
  - `fastapi`
  - `uvicorn[standard]`
  - `numpy`

## Installation

From the `AdvancedRL` directory (activate your virtual environment first if using one):

```bash
pip install fastapi "uvicorn[standard]" numpy
