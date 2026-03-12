import numpy as np
import mujoco
from scipy.optimize import minimize


def solve_ik(model, data, target_pos, init_qpos, joint_ids=None):
    if joint_ids is None:
        joint_ids = [0, 1, 2, 3, 4]
    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()

    def obj(q):
        data.qpos[joint_ids] = q
        mujoco.mj_forward(model, data)
        # FIX: use moving_jaw_so101_v1, NOT "gripper"
        return np.sum((data.body("moving_jaw_so101_v1").xpos - target_pos)**2)

    bounds = [(model.jnt_range[i, 0], model.jnt_range[i, 1]) for i in joint_ids]
    result = minimize(obj, init_qpos[joint_ids], method='L-BFGS-B', bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-10})
    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel
    mujoco.mj_forward(model, data)
    return result.x
