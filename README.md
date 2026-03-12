# VLA Experiment: Hierarchical vs Monolithic Policies Under Spatial Distribution Shift

## Project Goal

Compare two visuomotor policy architectures on the SO101 pick-and-place task under increasing levels of spatial perturbation:

| Architecture | Description |
|---|---|
| **Hierarchical (Gemini VLA)** | Gemini as high-level task planner emitting subgoal descriptions; a fine-tuned SmolVLA as the low-level motor controller |
| **Monolithic (SmolVLA)** | End-to-end SmolVLA fine-tuned directly on (image, state) → action demonstrations |

The core hypothesis: hierarchical decomposition improves robustness to distribution shift (cube position, robot yaw randomization) that a monolithic policy struggles to handle.

---

## Current Status

| Phase | Status | Description |
|---|---|---|
| **Phase 1 — Environment** | Complete | SO101 MuJoCo Gymnasium env, 4 perturbation levels, dual cameras, LeRobot obs keys |
| **Phase 2 — Demo Collection** | In progress | Scripted IK policy for pick-and-place; saving `.npz` episodes in LeRobot format |
| **Phase 3 — Baseline Training** | Not started | Fine-tune SmolVLA on level-0 demos, evaluate on levels 1–3 |
| **Phase 4 — Hierarchical Policy** | Not started | Gemini planner + SmolVLA low-level controller; compare degradation curves |

---

## Project Structure

```
vla_experiment/
├── assets/
│   └── so101_pickplace.xml    # MJCF scene: table, cube, bin, 2 cameras
├── envs/
│   ├── __init__.py            # Registers SO101PickPlace-v0 with gymnasium
│   └── so101_pickplace_env.py # Env implementation (obs, reward, perturbation)
├── collect_demos.py           # Scripted IK demo collector → .npz LeRobot format
├── test_env.py                # Smoke test, saves test_level_{0-3}.png
├── test_level_{0,1,2,3}.png   # Top-cam renders from each perturbation level
├── test_front_cam.png         # Front camera render
└── demos/                     # Output directory for collected episodes
```

**External dependency** (not in repo):
```
/home/kevin/projects/SO-ARM100/Simulation/SO101/
├── so101_new_calib.xml        # SO101 robot MJCF (patched at load time for meshdir)
└── assets/                   # .stl mesh files
```

---

## Environment

### Robot

- **SO101** 6-DOF arm (SO-ARM100 open-source design)
- Joints: `[0]` shoulder_pan · `[1]` shoulder_lift · `[2]` elbow_flex · `[3]` wrist_flex · `[4]` wrist_roll · `[5]` gripper
- Gripper: single moving jaw (`moving_jaw_so101_v1`), open = −0.10 rad, close = 1.20 rad
- Home qpos: `[0, −1.57, 1.57, 1.57, −1.57, 0.0]`
- Actuators: position-controlled, kp ≈ 998, kv ≈ 2.7, torque-limited to ±3.35 Nm

### Scene

- **Table**: top surface at z = 0.04 m
- **Cube**: 4 cm red box, nominal pos `[0.18, 0.05, 0.06]`, free joint
- **Bin**: blue box at `[0.28, −0.08, 0.04]`, inner walls ±0.04 m
- **Cameras**: `top_cam` (overhead, 480×640), `front_cam` (side angle, 480×640)

### Observation Space

| Key | Shape | dtype |
|---|---|---|
| `observation.images.top` | `(480, 640, 3)` | uint8 |
| `observation.images.front` | `(480, 640, 3)` | uint8 |
| `observation.state` | `(6,)` | float32 — joint positions |

### Action Space

`Box(−1, 1, shape=(6,))` — normalized joint position targets, unnormalized internally to physical ranges.

### Perturbation Levels

| Level | `cube_pos_range` | `robot_yaw_range` | Use |
|---|---|---|---|
| 0 | 0.00 m | 0.00 rad | Training distribution |
| 1 | 0.05 m | 0.00 rad | Mild cube shift |
| 2 | 0.10 m | 0.26 rad | Medium shift + yaw |
| 3 | 0.15 m | 0.52 rad | Full eval distribution |

### Reward & Termination

- **Reward**: `−‖cube_xyz − bin_center‖` + 10.0 on success
- **Success**: cube XY within 0.045 m of bin center AND cube Z < 0.12 m
- **Truncated** at 200 steps

---

## How to Run

```bash
conda activate vla_lerobot
cd ~/projects/vla_experiment

# Smoke test (saves test_level_*.png)
python test_env.py

# Collect demonstrations (100 episodes)
python collect_demos.py --n-episodes 100

# Quick smoke test (2 episodes, no image saving)
python collect_demos.py --n-episodes 2 --smoke-test
```

Always use `python` from the `vla_lerobot` conda env — it has mujoco, gymnasium, scipy, imageio.

---

## Demo Dataset Format

Episodes saved as `.npz` files under `demos/`:

```
demos/
├── episode_000000.npz    # arrays: states (T,6), actions (T,6),
│                         #   images_top (T,480,640,3), images_front (T,480,640,3),
│                         #   cube_start (3,), success (bool), perturbation_level (int)
├── episode_000001.npz
├── ...
├── manifest.json         # [{episode_index, success, cube_start, n_frames}, ...]
├── data/
│   └── episode_000000/
│       ├── frame_000000.jpg   # top-cam JPEG q=95
│       └── ...
└── meta/
    ├── episodes.jsonl
    └── stats.json
```

---

## Hardware & Rendering Notes

- **GPU**: GTX 1650 (4 GB VRAM) — sufficient for MuJoCo + inference, not for large training runs
- **No Isaac Sim**: pure MuJoCo + Gymnasium stack
- **Headless rendering**: `MUJOCO_GL=osmesa` set at top of env module — no display required
- **Training**: planned on RunPod (A100 or equivalent) via SSH

---

## Known Issues / Open Problems

**Arm-table collision in IK policy**: The SO101's mesh collision geometry causes arm links to penetrate the table surface when the moving jaw body is targeted below z ≈ 0.125 m. The cube center is at z = 0.060 m (only 20 mm above the table top at z = 0.04 m). The IK solver finds kinematically valid solutions but those configurations put wrist/gripper mesh geoms through the table. Minimum safe jaw-body height is z ≈ 0.125 m, at which the jaw mesh tip is at z ≈ 0.060 m. Grasping strategy is still being worked out.

**Underdamped actuators**: kv ≈ 2.7 with kp ≈ 998 and ±3.35 Nm torque limits means joint errors of ~0.5 rad persist for 2000+ steps. Kinematic arm control (direct qpos assignment) is used instead of ctrl-based interpolation for demo collection.

---

## Next Steps

1. **Resolve grasp strategy** for the table-collision constraint (modify scene or find valid approach trajectory)
2. **Collect 100 level-0 demos** once policy reliably succeeds
3. **Fine-tune SmolVLA** on collected demos (RunPod A100)
4. **Evaluate** across levels 0–3 to quantify distribution shift degradation
5. **Implement hierarchical baseline**: Gemini planner + fine-tuned SmolVLA controller
6. **Compare degradation curves** between monolithic and hierarchical policies
