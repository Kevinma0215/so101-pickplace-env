"""
Interactive MuJoCo viewer for SO101 pick-place scene.

Usage:
  python scripts/visualize.py --mode idle
  python scripts/visualize.py --mode scripted
  python scripts/visualize.py --mode random
"""
import sys
sys.path.insert(0, '/home/kevin/projects/vla_experiment')
import os
# No osmesa — we need a real display for the GUI
import mujoco
import mujoco.viewer
import numpy as np
import argparse
import time
from sim.loader import load_model
from sim.ik import solve_ik
from config import HOME_QPOS, CUBE_NOMINAL_POS, BIN_CENTER, GRIPPER_OPEN, GRIPPER_CLOSE


# ---------------------------------------------------------------------------
# Idle
# ---------------------------------------------------------------------------

def run_idle(model, data):
    mujoco.mj_resetDataKeyframe(model, data, 0)
    print("Viewer open. Controls: drag=rotate, scroll=zoom, R=rendering panel, F1=help")
    print("Press Ctrl+C to quit.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.002)


# ---------------------------------------------------------------------------
# Random
# ---------------------------------------------------------------------------

def run_random(model, data):
    import envs
    import gymnasium as gym
    env = gym.make("SO101PickPlace-v0", render_mode="rgb_array")
    env.reset()
    # Use env's model/data so viewer reflects env state
    with mujoco.viewer.launch_passive(env.unwrapped.model, env.unwrapped.data) as viewer:
        print("Running random actions. Close window to stop.")
        while viewer.is_running():
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            viewer.sync()
            time.sleep(0.002)
            if terminated or truncated:
                env.reset()
    env.close()


# ---------------------------------------------------------------------------
# Scripted
# ---------------------------------------------------------------------------

PHASES = [
    ("HOME",    None,                                                    GRIPPER_OPEN,  20),
    ("HOVER",   lambda cx, cy: [cx, cy, 0.16],                          GRIPPER_OPEN,  40),
    ("DESCEND", lambda cx, cy: [cx, cy, 0.125],                         GRIPPER_OPEN,  40),
    ("GRASP",   lambda cx, cy: [cx, cy, 0.125],                         GRIPPER_CLOSE, 30),
    ("LIFT",    lambda cx, cy: [cx, cy, 0.16],                          GRIPPER_CLOSE, 40),
    ("CARRY",   lambda cx, cy: [BIN_CENTER[0], BIN_CENTER[1], 0.16],    GRIPPER_CLOSE, 40),
    ("PLACE",   lambda cx, cy: [BIN_CENTER[0], BIN_CENTER[1], 0.10],    GRIPPER_CLOSE, 30),
    ("RELEASE", lambda cx, cy: [BIN_CENTER[0], BIN_CENTER[1], 0.10],    GRIPPER_OPEN,  30),
    ("RETREAT", lambda cx, cy: [BIN_CENTER[0], BIN_CENTER[1], 0.16],    GRIPPER_OPEN,  30),
]


def run_scripted(model, data):
    def reset():
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = HOME_QPOS
        data.qpos[6:9] = CUBE_NOMINAL_POS
        data.qpos[9:13] = [1, 0, 0, 0]
        data.ctrl[:6] = HOME_QPOS
        # Let physics settle
        for _ in range(50):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
    
    reset()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("Running scripted policy. Close window to stop.")
        while viewer.is_running():
            reset()
            cx, cy = CUBE_NOMINAL_POS[0], CUBE_NOMINAL_POS[1]
            current_q = data.qpos[:6].copy()

            for phase_name, target_fn, gripper_val, n_steps in PHASES:
                if not viewer.is_running():
                    break
                print(f"  Phase: {phase_name}")

                if target_fn is None:
                    target_arm_q = HOME_QPOS[:5]
                else:
                    target_pos = np.array(target_fn(cx, cy))
                    target_arm_q = solve_ik(model, data, target_pos, current_q)

                start_q = current_q.copy()
                target_q6 = np.append(target_arm_q, gripper_val)

                for i in range(n_steps):
                    if not viewer.is_running():
                        break
                    alpha = (i + 1) / n_steps
                    # # Kinematic control: directly set qpos, zero velocity
                    # data.qpos[:5] = start_q[:5] + alpha * (target_q6[:5] - start_q[:5])
                    # data.qpos[5]  = gripper_val
                    # data.qvel[:6] = 0
                    # mujoco.mj_forward(model, data)

                    # Use:
                    data.ctrl[:5] = target_q6[:5]   # physics — respects collisions
                    data.ctrl[5] = gripper_val
                    mujoco.mj_step(model, data)
                    viewer.sync()
                    time.sleep(0.01)  # ~100fps feels natural

                current_q = data.qpos[:6].copy()

            # Brief pause between episodes
            for _ in range(50):
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(0.01)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["idle", "random", "scripted"],
                        default="idle")
    parser.add_argument("--level", type=int, default=0,
                        help="Perturbation level 0-3 (random mode only)")
    args = parser.parse_args()

    model = load_model()
    data = mujoco.MjData(model)

    if args.mode == "idle":
        run_idle(model, data)
    elif args.mode == "random":
        run_random(model, data)
    elif args.mode == "scripted":
        run_scripted(model, data)
