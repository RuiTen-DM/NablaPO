"""The R1 control model (nablapo.tasks.r1): MuJoCo only, no JAX and no GPU."""

import mujoco
import numpy as np
import pytest

from nablapo.tasks.r1 import model as r1
from nablapo.tasks.r1 import robot


@pytest.fixture(scope="module")
def built():
    return r1.build_model()


def test_vendor_kinematics_and_inertia_kept(built):
    m, _ = built
    src = mujoco.MjModel.from_xml_path(str(robot.XML))
    for f in ("body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat", "jnt_axis", "jnt_range"):
        np.testing.assert_allclose(getattr(m, f), getattr(src, f), err_msg=f)


def test_one_hinge_per_body_and_actuator_order(built):
    m, kp = built
    assert (m.nq, m.nv, m.nu) == (31, 30, 24)
    assert (m.body_jntnum[1:] == 1).all()
    assert r1.joint_names(m) == [m.joint(i).name for i in range(1, m.njnt)]


def test_unitree_gains(built):
    """Against deploy.yaml of unitree_rl_mjlab's R1 velocity policy: stiffness, damping and action scale."""
    m, kp = built
    names = r1.joint_names(m)
    leg, arm = [100] * 4 + [40] * 2, [40, 40, 20, 20, 20]
    np.testing.assert_array_equal(kp, leg * 2 + [100, 100] + arm * 2)
    np.testing.assert_array_equal(-m.actuator_biasprm[:, 2], [2] * 14 + [2, 2, 1, 1, 1] * 2)
    scale = dict(zip(names, 0.25 * r1.effort_limits(m) / kp))
    for joint, x in (("left_knee_joint", 0.15), ("left_ankle_roll_joint", 0.3125), ("waist_yaw_joint", 0.15),
                     ("left_shoulder_pitch_joint", 0.375), ("right_elbow_joint", 0.4125)):
        assert abs(scale[joint] - x) < 1e-9


def _bodies(m, q):
    d = mujoco.MjData(m)
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = 0, (1, 0, 0, 0), q
    mujoco.mj_kinematics(m, d)
    return d


def test_mirror(built):
    m, _ = built
    perm, sign = r1.mirror_maps(m)
    np.testing.assert_array_equal(perm[perm], np.arange(m.nu))
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = 0.5 * rng.uniform(m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        a, b = _bodies(m, q), _bodies(m, q[perm] * sign)
        for n in ("ankle_roll_link", "wrist_roll_link"):
            pa, pb = a.body(f"left_{n}").xpos, b.body(f"right_{n}").xpos
            assert np.linalg.norm(pa) > 0.05
            np.testing.assert_allclose(pa * [1, -1, 1], pb, atol=1e-3)


def test_floor_carries_the_weight(built):
    """Shortly after a soft landing at the default pose: only the soles touch, and they carry m g. (Holding the pose
    for longer needs a policy: the ankles' 80 N m / rad is below the 190 N m / rad of the toppling robot.)"""
    m, _ = built
    q0 = r1.default_pose(m)
    d = _bodies(m, q0)
    d.qpos[2] = -min(d.geom(f"{s}_foot3_collision").xpos[2] - robot.SOLE_R for s in ("left", "right"))
    d.ctrl[:] = q0
    fz, f = [], np.zeros(6)
    for k in range(80):  # 0.4 s
        mujoco.mj_step(m, d)
        total = 0.0
        for i, c in enumerate(d.contact):
            pair = {m.geom(c.geom1).name, m.geom(c.geom2).name}
            assert "floor" in pair and any("_foot" in n for n in pair), pair
            mujoco.mj_contactForce(m, d, i, f)
            total += f[0]
        fz.append(total)
    assert abs(np.mean(fz[30:]) / (m.body_mass.sum() * 9.81) - 1) < 0.1
    assert d.body("pelvis").xmat[8] > 0.97
