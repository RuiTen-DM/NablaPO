"""The R1 deployment controller (deploy/r1/controller.py) against the training env: the same state gives the same policy
inputs and the same joint setpoints, in walking and in dancing, over consecutive steps."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from nablapo.config import load_config
from nablapo.tasks import robots
from nablapo.tasks.joint.config import joystick_config, tracking_config
from nablapo.tasks.joystick import gait

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "r1"))


@pytest.fixture(scope="module", params=["joint.toml", "joint_walk.toml"])
def setup(request):
    import make_performance as mp
    from nablapo.tasks.joint.env import JointEnv
    from nablapo.tasks.joystick.env import JoystickEnv
    from nablapo.tasks.tracking import motion
    from nablapo.tasks.tracking.env import TrackingEnv
    import dataclasses
    from nablapo.tasks.g1 import dr as g1dr
    R = robots.R1
    m = R.reference_model(None)
    n = 60
    seg = np.tile(mp.stand_qpos(m), (n, 1))
    t = np.arange(n) / 50
    seg[:, 0], seg[:, 7:] = 0.3 * t, seg[:, 7:] + 0.3 * np.sin(3 * t)[:, None] * np.linspace(-1, 1, 24)
    seg[:, 3:7] = np.stack([np.cos(0.2 * t + 0.3), 0 * t, 0 * t, np.sin(0.2 * t + 0.3)], 1)
    perf = mp.performance(m, seg)
    q = np.concatenate([perf["root"], perf["root_quat"], perf["q"]], 1)
    v = mp.velocities(m, q)
    d, F = mujoco.MjData(m), len(q)
    ids = [m.body(b).id for b in R.bodies]
    pos, quat = np.empty((F, 14, 3)), np.empty((F, 14, 4))
    for i in range(F):
        d.qpos[:] = q[i]
        mujoco.mj_kinematics(m, d)
        pos[i], quat[i] = d.xpos[ids], d.xquat[ids]
    f = lambda x: x.astype(np.float32)  # noqa: E731
    lib = motion.MotionLibrary(f(q), f(v), f(pos), f(quat), f(0 * pos), f(0 * pos), np.full(F, F - 1), ["a"],
                               np.array([0]), 50.0, R.bodies, {})
    cfg = load_config(ROOT / "configs" / "r1" / request.param, extensions=False).task
    cfg = dataclasses.replace(cfg, dr=g1dr.off(cfg.dr))
    js = JoystickEnv(joystick_config(cfg), None)
    env = JointEnv(TrackingEnv(lib, tracking_config(cfg), None), js, 0.5, 50)
    from nablapo.tasks.joystick.task import JoystickTask
    spec = JoystickTask(joystick_config(cfg)).policy_spec(js)
    spec["control"]["tracking_action_mode"] = "residual"
    return env, spec, perf, lib


class Stub:
    def __init__(self, env, spec, actions):
        self.spec, self.hist_dim, self.goal_dim = spec, env.obs.hist_dim, env.obs.goal_dim
        self.seen, self.actions = [], iter(actions)

    def act(self, h, g):
        self.seen.append((h, g))
        return next(self.actions)


def _controller(env, spec, actions, monkeypatch):
    import controller
    stub = Stub(env, spec, actions)
    monkeypatch.setattr(controller, "load", lambda _: stub)
    c = controller.Controller("x", vmax=(1.2, 0.5, 1.2))
    c.TAU_SHARE = 1e9  # the torque pull-in off: compare the raw setpoints
    return controller, c, stub


def _robot_state(controller, dx):
    q, v = np.asarray(dx.qpos, float), np.asarray(dx.qvel, float)
    return controller.RobotState(q[7:], v[6:], q[3:7], v[3:6])


def _run(env, spec, perf, mode, monkeypatch):
    rng = np.random.default_rng(1)
    T = 14
    acts = rng.normal(0, 0.3, (T, 24)).astype(np.float32)
    controller, c, stub = _controller(env, spec, acts, monkeypatch)
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    s = jax.vmap(env.reset)(keys, jnp.zeros(64, jnp.int32))
    i = int(np.flatnonzero(np.asarray(s.mode) == (mode == "walk"))[0])
    s = jax.tree_util.tree_map(lambda x: x[i], s)
    cmd = jnp.array([0.5, -0.2, 0.4])
    if mode == "walk":
        s = s._replace(xi=s.xi._replace(cmd=cmd, mult=jnp.ones(3), timers=jnp.array([1e6, 1e6]), phase=jnp.float32(0)))
        c._enter = ("walk", None)
    else:
        c.mode, c.cmd = "walk", np.zeros(3)
        assert c.dance(perf)
    fin, obs, ctrl = jax.jit(env.finish_physics), jax.jit(env.policy_obs), jax.jit(env.ctrl)
    for t in range(T):
        if mode == "walk" and t > 0:
            c.cmd = np.asarray(cmd, float)
        st = _robot_state(controller, s.dx)
        if mode == "walk" and t == 0:  # enter, then set the command as the env has it from its first step
            orig = c._start
            c._start = lambda *a: (orig(*a), setattr(c, "cmd", np.asarray(cmd, float)), setattr(c, "target_cmd", np.asarray(cmd, float)))
        out = c.step(st)
        h, g = obs(s, jax.random.PRNGKey(0))
        np.testing.assert_allclose(stub.seen[-1][0], h, atol=2e-5, err_msg=f"history, step {t}")
        np.testing.assert_allclose(stub.seen[-1][1], g, atol=2e-4, err_msg=f"goal, step {t}")
        a = jnp.asarray(acts[t])
        np.testing.assert_allclose(out.q, ctrl(s, a), atol=2e-5, err_msg=f"setpoint, step {t}")
        q2 = s.dx.qpos + 0.01 * jnp.asarray(rng.normal(size=31), jnp.float32)
        q2 = q2.at[3:7].set(q2[3:7] / jnp.linalg.norm(q2[3:7]))
        s = fin(s, a, q2, jnp.asarray(rng.normal(0, 0.3, 30), jnp.float32), s.dx.qacc_warmstart)
    assert c.mode == mode and not c.fault


def test_walk_matches_training(setup, monkeypatch):
    env, spec, perf, _ = setup
    _run(env, spec, perf, "walk", monkeypatch)


def test_dance_matches_training(setup, monkeypatch):
    env, spec, perf, _ = setup
    _run(env, spec, perf, "dance", monkeypatch)


def test_performance_features(setup):
    env, _, perf, lib = setup
    np.testing.assert_allclose(perf["feat"], np.asarray(env.tr.goal_feat), atol=2e-5)


def test_gait_tables():
    import controller
    assert controller.GAIT == gait.DEFAULT.spec()  # policies exported before the spec had the tables
    quick = gait.tables((3.0, 3.1, 3.2, 3.3, 3.4), (0.04, 0.045, 0.05, 0.06, 0.07))
    for c in ([0.1, 0, 0], [0.5, -0.2, 0.4], [0, 0, 1.0], [1.2, 0.3, -1]):
        for tab in (gait.DEFAULT, quick):
            np.testing.assert_allclose(controller.gait_targets(np.array(c), tab.spec()),
                                       gait.targets(jnp.array(c), jnp.ones(3), tab), rtol=1e-5)


def test_state_machine_and_safety(setup, monkeypatch):
    env, spec, perf, _ = setup
    controller, c, _ = _controller(env, spec, np.zeros((5000, 24), np.float32), monkeypatch)
    c.TAU_SHARE = 0.95
    q0 = np.asarray(spec["robot"]["default_pose"])
    s = lambda q=q0, quat=(1, 0, 0, 0): controller.RobotState(np.array(q, float), np.zeros(24), np.array(quat, float), np.zeros(3))  # noqa: E731
    assert (c.step(s()).kp == 0).all() and c.mode == "damp"
    assert not c.walk() and not c.dance(perf)
    c.stand(0.2)
    c.step(s(q0 + 0.3))
    assert c.mode == "stand" and not c.walk()
    for _ in range(12):
        c.step(s())
    assert c.walk()
    c.step(s())
    assert c.mode == "walk"
    c.command(9, 0, 0)
    for _ in range(100):
        out = c.step(s(q0 + 0.5))
        tau = out.kp * (out.q - q0 - 0.5)
        assert (np.abs(tau) <= 0.95 * c.effort + 1e-6).all()
    assert abs(c.cmd[0] - 1.2) < 1e-6 and not c.dance(perf)
    c.command(0, 0, 0)
    for _ in range(100):
        c.step(s())
    assert c.dance(perf)
    for _ in range(len(perf["q"]) + 2):
        c.step(s())
    assert c.mode == "walk"
    c.step(s(quat=(0.5, 0.866, 0, 0)))
    assert c.mode == "damp" and "tilt" in c.fault
    assert (c.step(s()).kp == 0).all()
    c.stand(0.1)
    c.step(s())
    c.step(controller.RobotState(np.full(24, np.nan), np.zeros(24), np.array([1.0, 0, 0, 0]), np.zeros(3)))
    assert c.mode == "damp" and c.fault == "bad sensor data"


def test_robot_layer(setup):
    """Motor order and remote parsing (no SDK needed)."""
    import struct

    import robot
    assert robot.JOINTS == setup[1]["robot"]["joint_names"]
    assert len(set(robot.MOTORS)) == 24 and not {14, 20, 21, 27, 28} & set(robot.MOTORS.tolist())
    raw = bytearray(40)
    struct.pack_into("<H", raw, 2, 1 << 4 | 1 << 8)
    struct.pack_into("<5f", raw, 4, 0.1, 0.2, 0.3, 0.0, 0.5)
    keys, lx, ly, rx, ry = robot.parse_remote(raw)
    assert keys == {"R2", "A"} and np.allclose([lx, rx, ry, ly], [0.1, 0.2, 0.3, 0.5])
