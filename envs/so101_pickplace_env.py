import os
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import mujoco
import mujoco.renderer
import gymnasium
from gymnasium import spaces
from pathlib import Path

ASSETS_DIR = Path(__file__).parent.parent / "assets"
SO101_DIR  = Path("/home/kevin/projects/SO-ARM100/Simulation/SO101")
MODEL_XML  = str(ASSETS_DIR / "so101_pickplace.xml")


def _load_model() -> mujoco.MjModel:
    """Load the pickplace model, patching the SO101 meshdir to an absolute path."""
    xml_path = ASSETS_DIR / "so101_pickplace.xml"
    xml = xml_path.read_text()

    # Replace the relative include with the contents of so101_new_calib.xml,
    # but patch its compiler meshdir to an absolute path before merging.
    # We do this by loading the XML via from_xml_string with assets kwarg.
    so101_xml_path = SO101_DIR / "so101_new_calib.xml"
    so101_xml = so101_xml_path.read_text()
    # Fix the meshdir to absolute path
    so101_xml = so101_xml.replace(
        'meshdir="assets"',
        f'meshdir="{SO101_DIR / "assets"}"',
    )

    # Write patched so101 xml to a temp file in the assets dir so relative
    # includes (if any) still resolve correctly.
    patched_so101 = ASSETS_DIR / "_so101_patched.xml"
    patched_so101.write_text(so101_xml)

    # Patch the include in our top-level xml to point at the patched file,
    # and remove the compiler line (it will come from the patched include).
    xml = xml.replace(
        '<compiler meshdir="/home/kevin/projects/SO-ARM100/Simulation/SO101/assets" angle="radian" autolimits="true"/>',
        '',
    )
    xml = xml.replace(
        '<include file="/home/kevin/projects/SO-ARM100/Simulation/SO101/so101_new_calib.xml"/>',
        f'<include file="{patched_so101}"/>',
    )

    patched_top = ASSETS_DIR / "_pickplace_patched.xml"
    patched_top.write_text(xml)
    try:
        model = mujoco.MjModel.from_xml_path(str(patched_top))
    finally:
        patched_so101.unlink(missing_ok=True)
        patched_top.unlink(missing_ok=True)
    return model

# Joint limits matching gym-so100-c constants
JOINT_LIMITS = [
    (-1.92, 1.92),    # waist / shoulder_pan
    (-3.32, 0.174),   # shoulder / shoulder_lift
    (-0.174, 3.14),   # elbow / elbow_flex
    (-1.66, 1.66),    # wrist pitch / wrist_flex
    (-2.79, 2.79),    # wrist roll / wrist_roll
    (-0.174, 1.75),   # gripper
]

JOINT_LIMITS_LOW  = np.array([lo for lo, hi in JOINT_LIMITS], dtype=np.float32)
JOINT_LIMITS_HIGH = np.array([hi for lo, hi in JOINT_LIMITS], dtype=np.float32)

# Home joint positions (radians)
HOME_QPOS = np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.0], dtype=np.float64)

# Nominal cube position (xyz)
CUBE_NOMINAL_POS = np.array([0.18, 0.05, 0.06])

# Bin center (xyz) and success thresholds
BIN_CENTER = np.array([0.28, -0.08, 0.05])
BIN_XY_THRESHOLD = 0.04  # m
BIN_Z_THRESHOLD  = 0.10  # m

PERTURBATION_LEVELS = {
    0: {"cube_pos_range": 0.0,  "robot_yaw_range": 0.0},
    1: {"cube_pos_range": 0.05, "robot_yaw_range": 0.0},
    2: {"cube_pos_range": 0.10, "robot_yaw_range": 0.26},
    3: {"cube_pos_range": 0.15, "robot_yaw_range": 0.52},
}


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

        self.model = _load_model()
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
