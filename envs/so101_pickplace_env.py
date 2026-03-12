import os
os.environ.setdefault("MUJOCO_GL", "osmesa")

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import mujoco
import mujoco.renderer
import gymnasium
from gymnasium import spaces

from config import (
    HOME_QPOS, CUBE_NOMINAL_POS, BIN_CENTER, BIN_XY_THRESHOLD, BIN_Z_THRESHOLD,
    JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH,
)
from sim.loader import load_model


def _unnormalize_action(action: np.ndarray) -> np.ndarray:
    """Map action from [-1, 1] to joint ranges."""
    action = np.clip(action, -1.0, 1.0)
    return JOINT_LIMITS_LOW + (action + 1.0) / 2.0 * (JOINT_LIMITS_HIGH - JOINT_LIMITS_LOW)


class SO101PickPlaceEnv(gymnasium.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        obs_type: str = "pixels_agent_pos",
        render_mode: str = "rgb_array",
        image_width: int = 640,
        image_height: int = 480,
        cube_pos_range: float = 0.0,
        robot_yaw_range: float = 0.0,
        max_episode_steps: int = 200,
    ):
        super().__init__()
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.image_width = image_width
        self.image_height = image_height
        self.cube_pos_range = cube_pos_range
        self.robot_yaw_range = robot_yaw_range
        self.max_episode_steps = max_episode_steps

        self.model = load_model()
        self.data = mujoco.MjData(self.model)

        # Offscreen renderers for each camera
        self._renderer_top   = mujoco.Renderer(self.model, image_height, image_width)
        self._renderer_front = mujoco.Renderer(self.model, image_height, image_width)

        # Camera IDs
        self._cam_top_id   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam")
        self._cam_front_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam")

        # Observation space (LeRobot dot-notation keys)
        self.observation_space = spaces.Dict({
            "observation.images.top": spaces.Box(
                low=0, high=255, shape=(image_height, image_width, 3), dtype=np.uint8
            ),
            "observation.images.front": spaces.Box(
                low=0, high=255, shape=(image_height, image_width, 3), dtype=np.uint8
            ),
            "observation.state": spaces.Box(
                low=-np.pi, high=np.pi, shape=(6,), dtype=np.float32
            ),
        })

        # Action space: normalized joint positions
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        self._step_count = 0

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Set robot to home pose
        self.data.qpos[:6] = HOME_QPOS.copy()

        # Randomize robot waist (shoulder_pan = qpos[0]) within ±robot_yaw_range
        if self.robot_yaw_range > 0.0:
            yaw_offset = self.np_random.uniform(-self.robot_yaw_range, self.robot_yaw_range)
            self.data.qpos[0] += yaw_offset

        # Cube freejoint is at qpos[6:13]: [x, y, z, qw, qx, qy, qz]
        cube_pos = CUBE_NOMINAL_POS.copy()
        if self.cube_pos_range > 0.0:
            angle  = self.np_random.uniform(0, 2 * np.pi)
            radius = self.np_random.uniform(0, self.cube_pos_range)
            cube_pos = cube_pos + np.array([radius * np.cos(angle),
                                            radius * np.sin(angle),
                                            0.0])

        self.data.qpos[6:9]  = cube_pos          # xyz
        self.data.qpos[9:13] = [1.0, 0.0, 0.0, 0.0]  # qw qx qy qz (identity)

        self.data.ctrl[:] = HOME_QPOS.copy()

        # Warmup steps for physics to settle
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self._step_count = 0
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        # Unnormalize action and apply
        ctrl = _unnormalize_action(np.asarray(action, dtype=np.float32))
        self.data.ctrl[:] = ctrl

        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        obs = self._get_obs()
        reward, success = self._compute_reward()

        terminated = success
        truncated  = self._step_count >= self.max_episode_steps

        info = {"success": success, "step": self._step_count}
        return obs, reward, terminated, truncated, info

    def render(self):
        self._renderer_top.update_scene(self.data, camera=self._cam_top_id)
        return self._renderer_top.render().copy()

    def close(self):
        self._renderer_top.close()
        self._renderer_front.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> dict:
        # Top camera image
        self._renderer_top.update_scene(self.data, camera=self._cam_top_id)
        img_top = self._renderer_top.render().copy()

        # Front camera image
        self._renderer_front.update_scene(self.data, camera=self._cam_front_id)
        img_front = self._renderer_front.render().copy()

        # Joint positions (6 actuated joints)
        joint_pos = self.data.qpos[:6].astype(np.float32)

        return {
            "observation.images.top":   img_top,
            "observation.images.front": img_front,
            "observation.state":        joint_pos,
        }

    def _compute_reward(self):
        cube_xyz = self.data.body("cube").xpos.copy()

        xy_dist = np.linalg.norm(cube_xyz[:2] - BIN_CENTER[:2])
        dist_to_bin = np.linalg.norm(cube_xyz - BIN_CENTER)

        success = (xy_dist < BIN_XY_THRESHOLD) and (cube_xyz[2] < BIN_Z_THRESHOLD)
        reward = -dist_to_bin + (10.0 if success else 0.0)

        return reward, success
