# Autonomous Vehicle Simulation using Reinforcement Learning

> CARLA 0.9.9 · PPO · PyTorch · Python 3.7 · Academic Mini-Project · BMSCE AY 2025-26

A fully functional autonomous driving simulation built on the [CARLA](https://carla.org/) open-source simulator. The system integrates a custom PPO reinforcement learning agent, POI-based multi-stop navigation, realistic traffic simulation with CARLA's Traffic Manager, and a real-time multi-camera visualization pipeline — all designed to run on standard academic hardware.

**Key results:** 87% reduction in collision rate · 5.4× improvement in average episode reward · 100% success on 2-stop routes · 95% on 3-stop routes · stable 29–30 FPS under full load.

---

## Table of Contents

- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Key Modules](#key-modules)
- [Results](#results)
- [Setup](#setup)
- [Usage](#usage)
- [Tech Stack](#tech-stack)
- [Report](#report)
- [Team](#team)

---

## Architecture

The system is a modular six-component pipeline:

```
CARLA Simulation Environment
        ↓
MiniCarlaEnv Wrapper          ← Gym-style RL interface (reset / step / reward)
        ↓
PPO Reinforcement Learning Agent  ← 4-dim obs (speed, x, y, yaw) → 3 steering actions
        ↓
Vehicle Control Execution     ← Discrete steer + constant throttle
        ↓
Reward Evaluation Module      ← +1 safe step / −50 collision / −5 speed violation
        ↓
Visualization & Logging       ← Dual camera (front + 3rd person) + minimap overlay
```

---

## Project Structure

```
Autonomous-Vehicle-RL-Simulation/
│
├── src/
│   ├── mini_carla_env.py               # MiniCarlaEnv — core RL wrapper
│   ├── ppo_mini_train.py               # PPO training loop (PolicyNet + ValueNet)
│   ├── training_demo.py                # Exploration-phase visualization demo
│   │
│   ├── poi_navigate.py                 # POI-based autonomous navigation (BasicAgent)
│   ├── poi_gui.py                      # Tkinter GUI for POI selection & status
│   ├── capture_poi.py                  # Tool to capture & save POIs to JSON
│   │
│   ├── spawn_traffic_robust_with_minimap.py  # NPC traffic + minimap overlay viewer
│   ├── spawn_traffic_robust.py         # Traffic spawner (no minimap)
│   ├── tm_strict_enforce.py            # Traffic Manager strict rule enforcement
│   ├── tm_enforce_rules.py             # TM rule configuration helper
│   ├── despawn_all_vehicles.py         # Clean up all NPC vehicles
│   │
│   ├── route_navigation_demo.py        # Multi-stop route navigation demo
│   ├── route_navigation_demo_safe.py   # Safe patched version of route navigation
│   ├── minimap_viewer.py               # Standalone minimap viewer
│   │
│   ├── clear_debug.py                  # Clear CARLA debug overlays
│   ├── clear_debug_force.py            # Force-clear persistent debug drawings
│   │
│   ├── manual_drive_wasd.py            # Manual WASD driving with camera
│   ├── behavior_agent.py               # Custom patched BehaviorAgent
│   │
│   ├── data/
│   │   └── pois.json                   # Saved Points of Interest (generated at runtime)
│   │
│   ├── tools/
│   │   ├── flask_dashboard.py          # Flask control dashboard (start/stop all modules)
│   │   └── stream_server.py            # Camera stream server
│   │
│   └── ai_models/
│       ├── traffic_prediction.py       # Traffic flow prediction model
│       └── route_optimization.py       # Route optimization utilities
│
├── report/
│   └── Autonomous_Vehicle_Simulation_Report.pdf
│
├── carla37-env.yml                     # Conda environment (Python 3.7 + dependencies)
├── requirements.txt
├── .gitattributes
└── README.md
```

---

## Key Modules

### `mini_carla_env.py` — RL Environment
Custom Gym-style wrapper around CARLA. Spawns a Tesla Model 3 ego vehicle, attaches a third-person RGB camera and collision sensor, and exposes `reset()` / `step()` for PPO training.

- **Observation:** `[speed, x, y, yaw]` (4-dim normalized vector)
- **Actions:** 3 discrete steering values — LEFT (−0.7), STRAIGHT (0.0), RIGHT (+0.7)
- **Reward:** +1 per safe timestep, −50 on collision/road-exit, −5 on speed violation
- **Episode limit:** 1000 steps; terminates immediately on collision

### `ppo_mini_train.py` — PPO Agent
Implements a compact PPO training loop using PyTorch.

- **PolicyNet:** 4 → 64 → 64 → 3 (softmax output)
- **Optimizer:** Adam, lr = 3×10⁻⁴
- **Hyperparameters:** γ = 0.99, λ = 0.95, ε = 0.2, entropy = 0.01
- Logs reward, step count, and policy loss per episode

### `training_demo.py` — Exploration Visualizer
Standalone demo that visualizes the RL agent's early exploration phase — stochastic steering, episode resets on collision, and real-time OpenCV overlay showing episode/step/speed/steer values. Useful for academic demonstrations and viva discussions.

### `poi_navigate.py` + `poi_gui.py` — POI Navigation
Point-of-Interest driven navigation system. Users save named locations (apartments, carparks, hospitals) to `data/pois.json`, then select a start and destination from the Tkinter GUI. The navigator uses CARLA's `GlobalRoutePlanner` + `BasicAgent` to autonomously drive the route, drawing green waypoint debug overlays and writing live status to `data/nav_status.txt`.

### `spawn_traffic_robust_with_minimap.py` — Traffic + Minimap Viewer
Spawns up to 100 NPC vehicles managed by CARLA's Traffic Manager, and opens an OpenCV viewer with:
- **Third-person chase camera** (1000×600, 90° FOV)
- **Circular minimap overlay** (top-left, top-down camera attached above ego vehicle)

The minimap uses a circular mask to avoid black rectangle artifacts. Falls back to a world-camera approach if sensor attachment fails.

### `tm_strict_enforce.py` — Traffic Manager Enforcement
Binds all spawned vehicles to the Traffic Manager on port 8000 and enforces:
- Traffic signal compliance (0% ignore rate)
- Lane discipline (no forced changes)
- Speed variance within ±5–10% of the speed limit
- Auto-teleport for vehicles stuck off the road network

### `tools/flask_dashboard.py` — Control Dashboard
Flask web app providing centralized Start/Stop control over all system components — traffic spawning, TM enforcement, POI navigation, RL training demo, debug clearing, and vehicle despawning. Real-time stdout logs shown per module.

---

## Results

### Collision Reduction During Training

| Training Phase | Collisions / 10 Episodes | Improvement |
|---|---|---|
| Initial (ep 1–50) | 6.2 | Baseline |
| Early (ep 51–200) | 4.1 | 34% |
| Mid (ep 201–500) | 2.3 | 63% |
| Late (ep 501+) | **0.8** | **87%** |

### Multi-Stop Navigation Success

| Route Type | Distance | Success Rate | Avg Time |
|---|---|---|---|
| Simple (2 stops) | 150 m | 100% | 45 s |
| Moderate (3 stops) | 300 m | 95% | 95 s |
| Complex (5 stops) | 500 m | 88% | 160 s |

### System Performance

| Metric | Before Tuning | After Tuning |
|---|---|---|
| Avg reward / episode | 145 | **782** (5.4×) |
| Training variance | 245 | 42 |
| FPS (GPU) | 26 | **30** |
| RAM usage | 5.2 GB | 4.8 GB |

Lane centering accuracy: **96%** on straight segments, **92%** on curves. Visualization maintained **29–30 FPS** stable under 100+ vehicle load for 2-hour test sessions.

---

## Setup

### Prerequisites

- Windows 10/11 or Ubuntu 18.04+
- [CARLA 0.9.9](https://github.com/carla-simulator/carla/releases/tag/0.9.9) installed separately (not included in this repo)
- Python 3.7 (required for CARLA 0.9.9 Python API)
- NVIDIA GPU recommended (GTX 1060+ / RTX 2080+ for best performance)

### 1. Launch CARLA Server

```bash
# Windows
CARLA_0.9.9\WindowsNoEditor\CarlaUE4.exe

# Linux
./CarlaUE4.sh
```

### 2. Set Up Python Environment

Using the provided conda environment:

```bash
conda env create -f carla37-env.yml
conda activate carla37
```

Or manually:

```bash
pip install torch numpy pygame opencv-python flask matplotlib
```

### 3. Add CARLA Python API to Path

```python
# At the top of any script that imports carla:
import sys
sys.path.append(r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI\carla")
sys.path.append(r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI\carla\agents")
```

Update the path in `poi_navigate.py` and related scripts to match your CARLA installation directory.

---

## Usage

All scripts run from the `src/` directory with the CARLA server already running.

### Train the PPO Agent

```bash
cd src
python ppo_mini_train.py
```

Opens a Pygame window showing the ego vehicle. Prints episode reward and step count to console.

### Run Exploration Demo

```bash
python training_demo.py
```

Shows stochastic driving with real-time HUD overlay — useful for viva demonstrations.

### Launch the Control Dashboard

```bash
python tools/flask_dashboard.py
```

Open `http://localhost:5000` in your browser. Start/stop all modules from one interface.

### POI Navigation

```bash
# Step 1: Capture POIs (drive spectator to locations and press C)
python capture_poi.py

# Step 2: Launch GUI
python poi_gui.py
# Select start POI → click Start → vehicle navigates autonomously
```

### Spawn Traffic with Minimap

```bash
python spawn_traffic_robust_with_minimap.py
```

### Enforce Traffic Rules

```bash
python tm_strict_enforce.py
```

### Clear Debug Overlays

```bash
python clear_debug_force.py
```

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.7-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-5C3EE8?style=flat&logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=flat&logo=flask&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame-2.0-00C8FF?style=flat)
![NumPy](https://img.shields.io/badge/NumPy-1.19+-013243?style=flat&logo=numpy&logoColor=white)

| Component | Technology |
|---|---|
| Simulation | CARLA 0.9.9 (Unreal Engine 4) |
| RL Algorithm | PPO (custom PyTorch implementation) |
| Neural Network | MLP 4→64→64→3 (policy) / 4→64→64→1 (value) |
| Navigation | CARLA GlobalRoutePlanner + BasicAgent |
| Visualization | Pygame + OpenCV |
| Dashboard | Flask |
| Environment | MiniCarlaEnv (custom Gym-style wrapper) |

---

## Report

The full academic project report (52 pages) is available in [`report/`](./report/Autonomous_Vehicle_Simulation_Report.pdf).

Covers: system architecture, literature survey, low-level design, PPO hyperparameter configuration, experimental results, and future work directions.

**Plagiarism score: 12%** (DrillBit, Dec 2025) — within institutional limits.

---

## Team

**Adithya Vipin** — [1BM23AI009](https://github.com/Adithya-Vipin) · [LinkedIn](https://linkedin.com/in/adithya-vipin-7b6a44281)

**Amrith Thejas** — 1BM23AI019

**Aaryan Kumar** — 1BM23AI037

**Guide:** Dr./Prof. Jahnavi S, Dept. of Machine Learning, BMSCE

**Institution:** B.M.S College of Engineering, Bengaluru — AI & ML (B.E.), AY 2025-26

---

> **Note:** CARLA simulator files are not included in this repository. Download CARLA 0.9.9 separately from the [official releases](https://github.com/carla-simulator/carla/releases/tag/0.9.9). This project code runs on top of an existing CARLA installation.