"""Smoke test for SO101PickPlaceEnv across all perturbation levels."""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa")

import sys
import numpy as np
from pathlib import Path
from PIL import Image

# Allow running from the project root: python test_env.py
sys.path.insert(0, str(Path(__file__).parent))

import envs  # triggers gymnasium.register
from envs.so101_pickplace_env import SO101PickPlaceEnv
from config import PERTURBATION_LEVELS


def test_level(level: int):
    cfg = PERTURBATION_LEVELS[level]
    env = SO101PickPlaceEnv(
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        image_width=640,
        image_height=480,
        **cfg,
    )

    print(f"\n--- Level {level}: {cfg} ---")
    print("Observation space:")
    for key, space in env.observation_space.spaces.items():
        print(f"  {key}: {space}")
    print(f"Action space: {env.action_space}")

    obs, info = env.reset(seed=42 + level)

    # Print body positions at reset to verify layout
    print(f"  Gripper pos: {env.data.body('gripper').xpos.round(4)}")
    print(f"  Cube pos:    {env.data.body('cube').xpos.round(4)}")

    # Validate observation shapes
    assert obs["observation.images.top"].shape   == (480, 640, 3), \
        f"top cam shape mismatch: {obs['observation.images.top'].shape}"
    assert obs["observation.images.front"].shape == (480, 640, 3), \
        f"front cam shape mismatch: {obs['observation.images.front'].shape}"
    assert obs["observation.state"].shape        == (6,), \
        f"state shape mismatch: {obs['observation.state'].shape}"
    assert obs["observation.images.top"].dtype   == np.uint8
    assert obs["observation.images.front"].dtype == np.uint8
    assert obs["observation.state"].dtype        == np.float32

    # Take 5 random actions
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  step {step+1}: reward={reward:.4f}, terminated={terminated}, "
              f"truncated={truncated}, success={info['success']}")

    # Render top camera and save
    frame = env.render()
    img_path = Path(__file__).parent / f"test_level_{level}.png"
    Image.fromarray(frame).save(str(img_path))
    print(f"  Saved frame: {img_path}")

    env.close()
    print(f"  Level {level} PASSED")


if __name__ == "__main__":
    for level in range(4):
        test_level(level)
    print("\nAll levels passed.")
