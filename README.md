# SO101 Pick-and-Place Gymnasium Environment

A MuJoCo-based Gymnasium environment for training and evaluating visuomotor policies on the SO101 robot arm performing a pick-and-place task (cube → bin). Observation keys follow the [LeRobot](https://github.com/huggingface/lerobot) dataset convention.

---

## Project Layout

```
vla_experiment/
├── assets/
│   └── so101_pickplace.xml   # MJCF scene (table, cube, bin, cameras)
├── envs/
│   ├── __init__.py            # Gymnasium registration
│   └── so101_pickplace_env.py # Environment implementation
└── test_env.py                # Smoke test / quick visual check
```

**External dependency (not in this repo):**
```
/home/kevin/projects/SO-ARM100/Simulation/SO101/
├── so101_new_calib.xml        # Robot MJCF (included at load time)
└── assets/                   # Mesh files (.stl)
```

---

## Requirements

| Package | Tested version |
|---------|---------------|
| `mujoco` | 3.3.1 |
| `gymnasium` | 1.2.x |
| `numpy` | any recent |
| `Pillow` | any (test script only) |

**Recommended conda env:** `vla_sim`

```bash
conda activate vla_sim
```

**Headless rendering** is handled automatically via `MUJOCO_GL=osmesa` (set at module import). No display or virtual framebuffer required.

---

## Quick Start

### Run the smoke test

```bash
cd ~/projects/vla_experiment
conda activate vla_sim
python test_env.py
```

Outputs `test_level_{0,1,2,3}.png` — top-camera frames from each perturbation level.

### Use the environment directly

```python
import sys
sys.path.insert(0, "/home/kevin/projects/vla_experiment")

import envs  # registers SO101PickPlace-v0
import gymnasium

env = gymnasium.make("SO101PickPlace-v0")
obs, info = env.reset(seed=0)
for _ in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

### Use with perturbation levels

```python
from envs.so101_pickplace_env import SO101PickPlaceEnv, PERTURBATION_LEVELS

level = 2  # 0–3
env = SO101PickPlaceEnv(**PERTURBATION_LEVELS[level])
```

---

## Observation & Action Spaces

### Observations (`dict`)

| Key | Shape | dtype | Description |
|-----|-------|-------|-------------|
| `observation.images.top` | `(480, 640, 3)` | `uint8` | Top-down camera |
| `observation.images.front` | `(480, 640, 3)` | `uint8` | Front-angle camera |
| `observation.state` | `(6,)` | `float32` | Joint positions (rad) |

Keys use dot notation — the format LeRobot `push_dataset_to_hub` and `train` expect directly.

### Actions

`Box(-1, 1, shape=(6,))` — normalized joint position targets.

Internally unnormalized to physical joint limits:

| Index | Joint | Range (rad) |
|-------|-------|-------------|
| 0 | shoulder_pan (waist) | −1.92 … 1.92 |
| 1 | shoulder_lift | −3.32 … 0.174 |
| 2 | elbow_flex | −0.174 … 3.14 |
| 3 | wrist_flex | −1.66 … 1.66 |
| 4 | wrist_roll | −2.79 … 2.79 |
| 5 | gripper | −0.174 … 1.75 |

---

## Reward & Termination

| Signal | Value |
|--------|-------|
| **Reward** | `−‖cube_xyz − bin_center‖` (shaped) |
| **Success bonus** | `+10.0` (added once, same step as termination) |
| **`terminated=True`** | Cube XY within 0.06 m of bin center **and** cube Z < 0.08 m |
| **`truncated=True`** | Step count ≥ `max_episode_steps` (default 200) |

Bin center: `(−0.2, 0.7, 0.03)` m in world frame.

---

## Perturbation Levels

| Level | `cube_pos_range` | `robot_yaw_range` | Description |
|-------|-----------------|-------------------|-------------|
| 0 | 0.00 m | 0.00 rad | Fixed scene — good for initial BC training |
| 1 | 0.05 m | 0.00 rad | Small cube randomization |
| 2 | 0.10 m | 0.26 rad (~15°) | Medium cube + robot yaw |
| 3 | 0.15 m | 0.52 rad (~30°) | Full randomization for robustness eval |

`cube_pos_range` is a uniform-disk radius around the nominal cube position `(−0.23, 0.4)`.
`robot_yaw_range` perturbs `shoulder_pan` (joint 0) uniformly in `[−range, +range]`.

---

## Scene Description

The MJCF scene ([assets/so101_pickplace.xml](assets/so101_pickplace.xml)) augments the base SO101 model with:

- **Table** — `0.6 × 0.8 × 0.05 m` box, top surface at `z = 0.05 m`
- **Cube** — `4 cm` red box with a free joint; nominal start at `(−0.23, 0.40, 0.07)`
- **Bin** — blue 5-piece box at `(−0.20, 0.70)`; inner opening `≈ 0.12 × 0.12 m`
- **`top_cam`** — overhead at `(0, 0.4, 0.8)`, looking down
- **`front_cam`** — side view at `(0.5, 0.4, 0.3)`, angled toward scene
- **Home keyframe** — `qpos = [0, −1.57, 1.57, 1.57, −1.57, 0]` for the 6 robot joints

### MuJoCo mesh path note

MuJoCo resolves `meshdir` relative to the top-level XML file. Because the SO101 MJCF is loaded via `<include>`, `_load_model()` patches the included file's `meshdir` to an absolute path at runtime before handing off to `MjModel.from_xml_path()`. This is transparent to callers and leaves no permanent files on disk.

---

## Environment Constructor Parameters

```python
SO101PickPlaceEnv(
    obs_type        = "pixels_agent_pos",  # informational tag, not used to filter obs
    render_mode     = "rgb_array",
    image_width     = 640,
    image_height    = 480,
    cube_pos_range  = 0.0,   # meters, disk radius around nominal cube position
    robot_yaw_range = 0.0,   # radians, ±uniform perturbation on shoulder_pan
    max_episode_steps = 200,
)
```

---

## LeRobot Integration

Observation keys are already in the format LeRobot expects for recording and training:

```python
# Record a dataset episode
obs, _ = env.reset()
# obs["observation.images.top"]   → top camera frame
# obs["observation.images.front"] → front camera frame
# obs["observation.state"]        → 6-DOF joint positions
```

When pushing to a LeRobot dataset, set `image_keys=["observation.images.top", "observation.images.front"]` and `state_keys=["observation.state"]`.
