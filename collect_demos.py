import os
os.environ['MUJOCO_GL'] = 'osmesa'

import sys
import argparse
import json
import numpy as np
import mujoco
from scipy.optimize import minimize
from pathlib import Path
import imageio

sys.path.insert(0, '/home/kevin/projects/vla_experiment')
import envs  # triggers gym registration
import gymnasium as gym


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRIPPER_OPEN  = -0.10
GRIPPER_CLOSE =  1.20
HOME_QPOS = np.array([0, -1.57, 1.57, 1.57, -1.57, 0.0])
BIN_POS   = np.array([0.28, -0.08, 0.05])

# Phase table: (target_ee_pos_fn, gripper_val, n_steps)
# target_ee_pos_fn is called with (cx, cy) and returns np.array or None for HOME
PHASES = [
    # 0: HOME
    ("home",  GRIPPER_OPEN,  20),
    # 1: HOVER
    ("hover", GRIPPER_OPEN,  30),
    # 2: DESCEND
    ("descend", GRIPPER_OPEN,  30),
    # 3: GRASP
    ("descend", GRIPPER_CLOSE, 20),
    # 4: LIFT
    ("hover", GRIPPER_CLOSE, 30),
    # 5: CARRY
    ("carry", GRIPPER_CLOSE, 30),
    # 6: PLACE
    ("place", GRIPPER_CLOSE, 20),
    # 7: RELEASE
    ("place", GRIPPER_OPEN,  20),
    # 8: RETREAT
    ("carry", GRIPPER_OPEN,  20),
]


def get_phase_target(phase_name, cx, cy):
    """Return target EE position for the given phase name."""
    if phase_name == "home":
        return None  # use HOME_QPOS directly
    elif phase_name == "hover":
        return np.array([cx, cy, 0.15])
    elif phase_name == "descend":
        return np.array([cx, cy, 0.065])
    elif phase_name == "carry":
        return np.array([BIN_POS[0], BIN_POS[1], 0.15])
    elif phase_name == "place":
        return np.array([BIN_POS[0], BIN_POS[1], 0.08])
    else:
        raise ValueError(f"Unknown phase: {phase_name}")


# ---------------------------------------------------------------------------
# IK solver
# ---------------------------------------------------------------------------

def solve_ik(model, data, target_pos, init_qpos, joint_ids=None):
    """Solve IK for joints 0-4 to place gripper body at target_pos.

    Returns solved q (5 values for joints 0-4).
    Restores data.qpos after solving to avoid side effects.
    """
    if joint_ids is None:
        joint_ids = [0, 1, 2, 3, 4]

    # Save state
    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()

    def objective(q):
        data.qpos[joint_ids] = q
        mujoco.mj_forward(model, data)
        gripper_pos = data.body("gripper").xpos.copy()
        return np.sum((gripper_pos - target_pos) ** 2)

    # Bounds from model joint ranges
    bounds = [
        (model.jnt_range[i, 0], model.jnt_range[i, 1])
        for i in joint_ids
    ]

    x0 = init_qpos[joint_ids]

    result = minimize(
        objective,
        x0,
        method='L-BFGS-B',
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-8},
    )

    solved_q = result.x

    # Restore original state
    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel
    mujoco.mj_forward(model, data)

    return solved_q


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def make_renderers(model, height=480, width=640):
    renderer_top   = mujoco.Renderer(model, height=height, width=width)
    renderer_front = mujoco.Renderer(model, height=height, width=width)
    return renderer_top, renderer_front


def render_both(renderer_top, renderer_front, data):
    renderer_top.update_scene(data, camera="top_cam")
    renderer_front.update_scene(data, camera="front_cam")
    return renderer_top.render().copy(), renderer_front.render().copy()


# ---------------------------------------------------------------------------
# Episode collection
# ---------------------------------------------------------------------------

def run_episode(model, data, renderer_top, renderer_front, smoke_test=False):
    """Run one pick-and-place episode. Returns (frames, cube_start, success)."""

    cx = data.qpos[6]
    cy = data.qpos[7]
    cube_start = data.qpos[6:9].copy()

    frames = []

    current_qpos = data.qpos[:6].copy()

    for phase_idx, (phase_name, gripper_val, n_steps) in enumerate(PHASES):
        target_ee = get_phase_target(phase_name, cx, cy)

        if target_ee is None:
            # HOME phase: drive directly to HOME_QPOS
            target_arm_q = HOME_QPOS[:5]
        else:
            # Solve IK once at phase start
            target_arm_q = solve_ik(model, data, target_ee, current_qpos)

        # Build full 6-dof target (arm + gripper)
        target_q6 = np.concatenate([target_arm_q, [gripper_val]])
        start_q6  = current_qpos.copy()

        for step_i in range(n_steps):
            alpha = (step_i + 1) / n_steps
            interp_q = start_q6 + alpha * (target_q6 - start_q6)

            data.ctrl[:5] = interp_q[:5]
            data.ctrl[5]  = gripper_val
            mujoco.mj_step(model, data)

            if not smoke_test:
                img_top, img_front = render_both(renderer_top, renderer_front, data)
            else:
                img_top   = np.zeros((480, 640, 3), dtype=np.uint8)
                img_front = np.zeros((480, 640, 3), dtype=np.uint8)

            frame = {
                "observation.images.top":   img_top,
                "observation.images.front": img_front,
                "observation.state":        data.qpos[:6].copy(),
                "action":                   data.ctrl[:6].copy(),
            }
            frames.append(frame)

        current_qpos = data.qpos[:6].copy()

    # Check success after phase 7 (release)
    cube_xpos = data.body("cube").xpos.copy()
    xy_dist   = np.linalg.norm(cube_xpos[:2] - BIN_POS[:2])
    success   = (xy_dist < 0.045) and (cube_xpos[2] < 0.12)

    return frames, cube_start, success


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_episode(ep_idx, frames, cube_start, out_dir, smoke_test=False):
    """Save episode as .npz (and per-frame JPEGs if not smoke_test)."""
    states  = np.array([f["observation.state"] for f in frames])        # (T, 6)
    actions = np.array([f["action"] for f in frames])                   # (T, 6)

    save_kwargs = dict(
        states=states,
        actions=actions,
        cube_start=cube_start,
        success=np.array(True),
        perturbation_level=np.array(0),
    )

    if not smoke_test:
        images_top   = np.array([f["observation.images.top"]   for f in frames])  # (T, 480, 640, 3)
        images_front = np.array([f["observation.images.front"] for f in frames])  # (T, 480, 640, 3)
        save_kwargs["images_top"]   = images_top
        save_kwargs["images_front"] = images_front

        # Also save per-frame JPEGs in data/episode_XXXXXX/
        ep_dir = out_dir / "data" / f"episode_{ep_idx:06d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        for t, frame in enumerate(frames):
            imageio.imwrite(
                str(ep_dir / f"frame_{t:06d}.jpg"),
                frame["observation.images.top"],
                quality=95,
            )

    np.savez(str(out_dir / f"episode_{ep_idx:06d}.npz"), **save_kwargs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Collect SO101 pick-and-place demos")
    parser.add_argument("--n-episodes", type=int, default=100,
                        help="Number of successful episodes to collect")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Skip image saving; just validate IK and success logic")
    parser.add_argument("--out-dir", type=str, default="demos",
                        help="Output directory for demos")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke_test:
        (out_dir / "data").mkdir(exist_ok=True)
        (out_dir / "meta").mkdir(exist_ok=True)

    # Create env (perturbation_level 0 = no randomization, which is the default)
    env = gym.make("SO101PickPlace-v0", render_mode="rgb_array")
    model = env.unwrapped.model
    data  = env.unwrapped.data

    renderer_top, renderer_front = make_renderers(model)

    n_episodes = args.n_episodes
    saved      = 0
    attempted  = 0
    manifest   = []

    while saved < n_episodes:
        # Reset env
        env.reset()

        retries = 0
        success = False
        while not success and retries < 3:
            if retries > 0:
                env.reset()

            frames, cube_start, success = run_episode(
                model, data, renderer_top, renderer_front,
                smoke_test=args.smoke_test,
            )
            retries += 1

        attempted += 1

        status = "SUCCESS" if success else "FAIL"
        print(f"Episode {attempted}: {status} | Saved: {saved}/{n_episodes} | "
              f"Cube was at {np.round(cube_start, 3)}")

        if success:
            if not args.smoke_test:
                save_episode(saved, frames, cube_start, out_dir, smoke_test=False)
            else:
                # In smoke test, just verify shapes
                states  = np.array([f["observation.state"] for f in frames])
                actions = np.array([f["action"] for f in frames])
                print(f"  [smoke] states={states.shape}, actions={actions.shape}, "
                      f"n_frames={len(frames)}")

            manifest.append({
                "episode_index": saved,
                "success": True,
                "cube_start": cube_start.tolist(),
                "n_frames": len(frames),
            })
            saved += 1

    renderer_top.close()
    renderer_front.close()
    env.close()

    if not args.smoke_test:
        # Save manifest
        with open(out_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

        # Save meta/episodes.jsonl
        with open(out_dir / "meta" / "episodes.jsonl", "w") as f:
            for entry in manifest:
                f.write(json.dumps(entry) + "\n")

        # Save meta/stats.json
        stats = {
            "n_episodes": saved,
            "n_attempted": attempted,
            "success_rate": saved / attempted,
            "perturbation_level": 0,
        }
        with open(out_dir / "meta" / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)

    print(f"\nDone. {saved} episodes saved. Success rate: {saved/attempted:.1%}")


if __name__ == "__main__":
    main()
