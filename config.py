import numpy as np
from pathlib import Path

MODEL_XML = str(Path(__file__).parent / "assets/so101_pickplace.xml")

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

HOME_QPOS = np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.0], dtype=np.float64)

CUBE_NOMINAL_POS = np.array([0.18, 0.05, 0.02])

BIN_CENTER       = np.array([0.28, -0.08, 0.02])
BIN_XY_THRESHOLD = 0.04  # m
BIN_Z_THRESHOLD  = 0.10  # m

GRIPPER_OPEN  = -0.10
GRIPPER_CLOSE =  1.20

PERTURBATION_LEVELS = {
    0: {"cube_pos_range": 0.0,  "robot_yaw_range": 0.0},
    1: {"cube_pos_range": 0.05, "robot_yaw_range": 0.0},
    2: {"cube_pos_range": 0.10, "robot_yaw_range": 0.26},
    3: {"cube_pos_range": 0.15, "robot_yaw_range": 0.52},
}
