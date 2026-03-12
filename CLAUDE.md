# CLAUDE.md — VLA Experiment Session Context

## Environment
- **Conda env**: `vla_lerobot` (Python 3.10) — has mujoco, gymnasium, scipy, imageio, numpy, torch
- **Always**: `MUJOCO_GL=osmesa` (set at top of every script, already in env module)
- **Run scripts as**: `/home/kevin/miniconda3/envs/vla_lerobot/bin/python` or `conda activate vla_lerobot && python`
- **Working dir**: `/home/kevin/projects/vla_experiment/`

## Key Paths
- Project root: `/home/kevin/projects/vla_experiment/`
- SO101 MJCF: `/home/kevin/projects/SO-ARM100/Simulation/SO101/so101_new_calib.xml`
- SO101 mesh assets: `/home/kevin/projects/SO-ARM100/Simulation/SO101/assets/`
- Scene XML: `/home/kevin/projects/vla_experiment/assets/so101_pickplace.xml`

## What Exists
```
assets/so101_pickplace.xml      # MJCF scene: table, cube, bin, top_cam, front_cam
envs/__init__.py                 # gymnasium.register("SO101PickPlace-v0", ...)
envs/so101_pickplace_env.py     # SO101PickPlaceEnv — full implementation
test_env.py                      # smoke test, outputs test_level_*.png
collect_demos.py                 # scripted IK demo collector (WIP — grasp not working yet)
demos/                           # output dir for .npz episodes
```

## Environment API
```python
import sys; sys.path.insert(0, '/home/kevin/projects/vla_experiment')
import envs  # triggers registration
import gymnasium as gym
env = gym.make("SO101PickPlace-v0", render_mode="rgb_array")
# Also accepts: cube_pos_range=float, robot_yaw_range=float, max_episode_steps=int
obs, info = env.reset()
# Access internals: env.unwrapped.model, env.unwrapped.data
```

## SO101 Joints
| idx | name | range (rad) |
|-----|------|-------------|
| 0 | shoulder_pan (waist) | −1.92 … 1.92 |
| 1 | shoulder_lift | −3.32 … 0.174 |
| 2 | elbow_flex | −0.174 … 3.14 |
| 3 | wrist_flex | −1.66 … 1.66 |
| 4 | wrist_roll | −2.79 … 2.79 |
| 5 | gripper | −0.174 … 1.75 |

- **Home qpos**: `[0, -1.57, 1.57, 1.57, -1.57, 0.0]`
- **Gripper open**: ctrl[5] = −0.10 | **close**: ctrl[5] = 1.20
- **qpos[6:9]** = cube xyz, **qpos[9:13]** = cube quaternion (freejoint)

## Key Body / Site Names
- `data.body("gripper").xpos` — wrist/gripper housing (NOT the jaw tip)
- `data.body("moving_jaw_so101_v1").xpos` — moving jaw body center
- `data.body("cube").xpos` — cube center
- `data.body("bin").xpos` — bin body (pos [0.28, -0.08, 0.04])
- `data.site("gripperframe").xpos` — gripper frame site (odd orientation, avoid for IK)

## Scene Constants
```python
HOME_QPOS      = [0, -1.57, 1.57, 1.57, -1.57, 0.0]
CUBE_NOMINAL   = [0.18, 0.05, 0.06]   # cube center; half-size=0.02 → top at z=0.08
BIN_CENTER     = [0.28, -0.08, 0.05]  # success threshold: xy_dist<0.045 and z<0.12
TABLE_TOP_Z    = 0.04
```

## Perturbation Levels
```python
PERTURBATION_LEVELS = {
    0: {"cube_pos_range": 0.0,  "robot_yaw_range": 0.0},
    1: {"cube_pos_range": 0.05, "robot_yaw_range": 0.0},
    2: {"cube_pos_range": 0.10, "robot_yaw_range": 0.26},
    3: {"cube_pos_range": 0.15, "robot_yaw_range": 0.52},
}
```

## Rendering
```python
renderer_top   = mujoco.Renderer(model, height=480, width=640)
renderer_front = mujoco.Renderer(model, height=480, width=640)
renderer_top.update_scene(data, camera="top_cam")
img = renderer_top.render().copy()   # uint8 (480, 640, 3)
```

## Actuator Physics (critical for scripted policy)
- Position-controlled: force = kp*(ctrl−q) − kv*qvel, kp≈998, kv≈2.7
- Torque-limited: ±3.35 Nm → arm barely moves with ctrl interpolation in ~30 steps
- **Use kinematic arm control** for scripted demos: set `data.qpos[:5] = arm_q` + `data.qvel[:5] = 0` each step, only use physics for gripper/object contact
- DO NOT rely on ctrl-based interpolation to reach target poses — the arm won't arrive in time

## IK — Known Constraint
- IK target body: `moving_jaw_so101_v1` (NOT "gripper" which is the wrist)
- **Minimum safe jaw-body z**: ~0.125 m — below this, arm mesh geoms penetrate the table
- Cube center is at z=0.060; cube top at z=0.080; table top at z=0.040
- Moving jaw mesh tip extends ~65 mm below body center → at body z=0.125, tip is at z≈0.060
- **Grasping strategy is unresolved** — the arm-table collision constraint is the current blocker

## IK Boilerplate
```python
from scipy.optimize import minimize
def solve_ik(model, data, target_pos, init_qpos, joint_ids=[0,1,2,3,4]):
    saved_qpos, saved_qvel = data.qpos.copy(), data.qvel.copy()
    def obj(q):
        data.qpos[joint_ids] = q
        mujoco.mj_forward(model, data)
        return np.sum((data.body("moving_jaw_so101_v1").xpos - target_pos)**2)
    bounds = [(model.jnt_range[i,0], model.jnt_range[i,1]) for i in joint_ids]
    result = minimize(obj, init_qpos[joint_ids], method='L-BFGS-B', bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-10})
    q = result.x
    data.qpos[:] = saved_qpos; data.qvel[:] = saved_qvel
    mujoco.mj_forward(model, data)
    return q
```

## DO NOT
- Re-run `test_env.py` unless asked — it takes time and outputs are already saved
- Reinstall or upgrade packages — `vla_lerobot` env is fully configured
- Use `python` without activating `vla_lerobot` — system python lacks all deps
- Target the "gripper" body for IK — it's the wrist housing, not the jaw tip
- Use ctrl-based interpolation expecting the arm to reach target in <200 steps
