"""The joint task on the R1 (task.robot = r1), on CPU over a small synthetic library: dimensions, reset, the control
terms in tracking episodes (ctrl_dr), their pushes, mirror, and the config files of configs/r1."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.config import load_config
from nablapo.tasks import robots
from nablapo.tasks.joint.config import joystick_config, tracking_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "r1" / "joint_robust.toml"


def test_configs():
    a = load_config(ROOT / "configs" / "r1" / "joint.toml", extensions=False).task
    b = load_config(CFG, extensions=False).task
    assert a.robot == b.robot == tracking_config(a).robot == joystick_config(a).robot == "r1"
    assert not a.tracking.ctrl_dr and a.tracking.push_scale == 0 and a.tracking.residual_action
    assert b.tracking.ctrl_dr and b.tracking.push_scale == 0.5 and b.dr.friction_range == (0.2, 1.5)
    assert a.joystick.reward == b.joystick.reward and b.joystick.terms.sep_min == 0.11


@pytest.fixture(scope="module")
def env():
    from nablapo.tasks.joint.env import JointEnv
    from nablapo.tasks.joystick.env import JoystickEnv
    from nablapo.tasks.tracking import motion
    from nablapo.tasks.tracking.env import TrackingEnv
    R = robots.R1
    m = R.reference_model(None)
    n = 40
    raw = np.zeros((n, 7 + 24))
    raw[:, 2], raw[:, 6] = 0.74, 1.0
    raw[:, 7:] = R.default_pose(m) + 0.2 * np.sin(np.arange(n) / 5)[:, None]
    parts = [motion.process_clip(m, raw, R.bodies) for _ in range(2)]
    cat = lambda i: np.concatenate([p[i] for p in parts]).astype(np.float32)  # noqa: E731
    L = len(parts[0][0])
    lib = motion.MotionLibrary(cat(0), cat(1), cat(2), cat(3), cat(4), cat(5),
                               np.concatenate([np.full(L, L - 1), np.full(L, 2 * L - 1)]), ["a", "b"],
                               np.array([0, L]), 50.0, R.bodies, {})
    cfg = load_config(CFG, extensions=False).task
    t = cfg.tracking
    return JointEnv(TrackingEnv(lib, tracking_config(cfg), None), JoystickEnv(joystick_config(cfg), None), 0.5, 50,
                    t.ctrl_dr, t.push_scale)


def _states(env, mode, n=8):
    f = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(3), 64), jnp.full(64, 20, jnp.int32))
    ix = np.flatnonzero(np.asarray(f.mode) == mode)[:n]
    return jax.tree_util.tree_map(lambda x: x[ix], f)


def test_dimensions(env):
    s = _states(env, 0.0)
    h, g = jax.vmap(env.policy_obs)(s, jax.random.split(jax.random.PRNGKey(0), len(s.ep)))
    assert h.shape[1] == env.obs.hist_dim == 10 * 78
    assert g.shape[1] == env.obs.goal_dim == 10 * 58 + 6 + 8 + 1
    assert jax.vmap(env.critic_obs)(s).shape[1] == env.obs.critic_dim


def test_ctrl_dr_in_tracking_episodes(env):
    s = _states(env, 0.0, 1)
    s = jax.tree_util.tree_map(lambda x: x[0], s)
    f, sc = int(s.index), env.tr.action_scale
    a, prev = jnp.full(24, 0.1), jnp.full(24, -0.1)
    q = s.dx.qpos[7:]
    one = lambda d, k: s._replace(prev_a=prev, xi=s.xi._replace(delay=jnp.float32(d), kp=jnp.full(24, k)))  # noqa: E731
    ref = env.tr.ref_qpos
    np.testing.assert_allclose(env.ctrl(one(0, 1.0), a), ref[f + 1, 7:] + sc * a, atol=1e-5)
    np.testing.assert_allclose(env.ctrl(one(1, 1.0), a), ref[f, 7:] + sc * prev, atol=1e-5)
    np.testing.assert_allclose(env.ctrl(one(0, 0.8), a), q + 0.8 * (ref[f + 1, 7:] + sc * a - q), atol=1e-5)


def test_pushes_in_tracking_episodes(env):
    s = _states(env, 0.0)
    v = s.dx.qvel
    n = len(s.ep)
    for timer, pushed in ((50.0, False), (1.0, True)):
        s1 = s._replace(xi=s.xi._replace(timers=s.xi.timers.at[:, 1].set(timer)))
        s2 = jax.vmap(env.finish_physics)(s1, jnp.zeros((n, 24)), s.dx.qpos, v, s.dx.qacc_warmstart)
        dv = np.linalg.norm(np.asarray(s2.dx.qvel - v)[:, :2], axis=1)
        assert (dv.max() <= 0.5 + 1e-5) and ((dv > 1e-3).all() if pushed else (dv < 1e-6).all())
        if pushed:
            assert (np.asarray(s2.xi.timers[:, 1]) >= 150).all()


def test_walk_style_terms():
    """joint_walk.toml: the pose and pelvis terms are 1 at the standing pose, fall with a forearm twist and a pelvis
    roll that the torso does not show, and are 0 at a zero command; the options are off in joint_robust.toml."""
    from nablapo.tasks.joystick.env import JoystickEnv
    old = joystick_config(load_config(CFG, extensions=False).task)
    assert old.reward.v_pose_walk == old.reward.v_upright_pelvis == 0 and old.commands.cadence == ()
    cfg = joystick_config(load_config(CFG.with_name("joint_walk.toml"), extensions=False).task)
    e = JoystickEnv(cfg, None)
    s = e.reset(jax.random.PRNGKey(0), jnp.int32(0))
    n = e._jn.index
    roll = 0.1
    twist = e.q_stand.at[7 + n("left_wrist_roll_joint")].add(1.0)
    rock = e.q_stand.at[3:7].set(jnp.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0])).at[
        7 + n("waist_roll_joint")].add(-roll)

    def terms(q, cmd):
        x = s._replace(dx=e._post(e.mx, s.dx.replace(qpos=q, qvel=jnp.zeros(30))),
                       xi=s.xi._replace(cmd=jnp.array(cmd), mult=jnp.ones(3)))
        return e.term_values(x, x, jnp.zeros(24))
    f = jax.jit(terms)
    go = [0.5, 0.0, 0.0]
    a, b, c, z = f(e.q_stand, go), f(twist, go), f(rock, go), f(e.q_stand, [0.0, 0.0, 0.0])
    np.testing.assert_allclose([a["v_pose_walk"], a["v_upright_pelvis"]], 1.0, atol=1e-5)
    np.testing.assert_allclose(b["v_pose_walk"], np.exp(-(1.0 / 0.1) ** 2 / 24), rtol=1e-3)
    np.testing.assert_allclose(c["v_upright_pelvis"], np.exp(-np.sin(roll) ** 2 / 0.1 ** 2), rtol=1e-3)
    assert c["v_upright"] > 0.999 and z["v_pose_walk"] == z["v_upright_pelvis"] == 0.0
    np.testing.assert_allclose(float(e.goal(s._replace(xi=s.xi._replace(cmd=jnp.array(go), mult=jnp.ones(3))))[5]), 0.0,
                               atol=1e-5)  # the cadence input is centred at the given table


def test_mirror(env):
    s = _states(env, 1.0)
    h, g = jax.vmap(env.policy_obs)(s, jax.random.split(jax.random.PRNGKey(0), len(s.ep)))
    M = env.mirror()
    np.testing.assert_allclose(M.hist(M.hist(h)), h, atol=1e-6)
    np.testing.assert_allclose(M.goal(M.goal(g)), g, atol=1e-6)


def test_step_terms_are_finite(env):
    s = _states(env, 1.0)
    n = len(s.ep)
    s2 = jax.vmap(env.finish_physics)(s, jnp.zeros((n, 24)), s.dx.qpos, s.dx.qvel, s.dx.qacc_warmstart)
    r, terms = jax.vmap(env.reward)(s, s2, jnp.zeros((n, 24)))
    assert np.isfinite(np.asarray(r)).all() and "tracking/body_pos" in terms and "joystick/v_lin" in terms
    assert not np.asarray(jax.vmap(env.terminated)(s2)).any()
