"""The R1 control model: robot.py with Unitree's R1 gains, 4 x 5 ms physics substeps at 50 Hz control, the standing pose of
Unitree's R1 controller (its FixStand state and velocity policy) and the widened setpoint range. The joint-name and
mirror helpers are the G1 task's."""

import numpy as np

from ..g1.model import DT, SUBSTEPS, TIMESTEP, effort_limits, joint_names, mirror_maps
from . import robot

Q0 = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2, "elbow": 0.87, "left_shoulder_roll": 0.18,
      "right_shoulder_roll": -0.18, "shoulder_pitch": 0.35}
MODEL_ID = "r1@unitree_mujoco-1eb6642"


def build_model(solver_iterations=10, visuals=False):
    """(MjModel, kp) with the gains of robot.MOTORS."""
    m = robot.build(visuals)
    m.opt.iterations = solver_iterations
    m.opt.timestep = TIMESTEP
    gains = np.array([robot.motor(n)[:2] for n in joint_names(m)])
    kp = gains[:, 0]
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biasprm[:, 1] = -kp
    m.actuator_biasprm[:, 2] = -gains[:, 1]
    robot.widen_ctrlrange(m, kp)
    return m, kp


def default_pose(m):
    q0 = np.zeros(m.nu)
    for i, n in enumerate(joint_names(m)):
        for k, v in Q0.items():
            if k in n:
                q0[i] = v
    return q0


__all__ = ["DT", "MODEL_ID", "Q0", "SUBSTEPS", "TIMESTEP", "build_model", "default_pose",
           "effort_limits", "joint_names", "mirror_maps"]
