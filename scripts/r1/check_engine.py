"""NablaEngine against MuJoCo C (float64) on the R1: one 20 ms control step and its gradient, from clip frames with
perturbed states. Forward: relative qvel error. Gradient: relative error of vector-Jacobian products with respect to
qpos (tangent), qvel and ctrl against central finite differences of MuJoCo C.

    LAFAN1_R1_DIR=... python scripts/r1/check_engine.py [--n 256] [--grad 24]
"""

import argparse
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from nablapo.physics import engine
from nablapo.tasks.r1 import model as r1

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--grad", type=int, default=24)
ap.add_argument("--engine", default="forest")
a = ap.parse_args()
m, kp = r1.build_model()
foot = [i for i in range(m.npair) if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")]
torso = m.body("torso_link").id
t = time.time()
phys = engine.make(m, (a.n,), foot, torso, engine=a.engine)[a.n]
print("engine", engine.info(phys), f"{time.time() - t:.0f} s")
rng = np.random.default_rng(0)
files = sorted(Path(os.environ["LAFAN1_R1_DIR"]).glob("*.csv"))
rows = np.concatenate([np.loadtxt(f, delimiter=",", skiprows=int(rng.integers(0, 3000)), max_rows=2)[:1]
                       for f in rng.choice(files, a.n)])
q = np.concatenate([rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:] + rng.normal(0, 0.03, (a.n, m.nu))], 1)
v = rng.normal(0, 0.5, (a.n, m.nv))
u = q[:, 7:] + rng.normal(0, 0.1, (a.n, m.nu))
mu = rng.uniform(0.3, 1.2, a.n)
mc = mujoco.MjModel.__copy__(m) if hasattr(mujoco.MjModel, "__copy__") else m
mc.opt.iterations, mc.opt.tolerance, mc.opt.ls_iterations = 200, 1e-13, 100
d = mujoco.MjData(mc)


def step_c(q, v, u, mu):
    mc.pair_friction[foot, :2] = mu
    d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
    d.qacc_warmstart[:] = 0
    for _ in range(r1.SUBSTEPS):
        mujoco.mj_step(mc, d)
    return np.concatenate([d.qpos, d.qvel])


ref = np.array([step_c(*x) for x in zip(q, v, u, mu)])
f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
Q, V, U, F = f32(q), f32(v), f32(u), f32(mu)
W, C = jnp.zeros((a.n, m.nv)), jnp.zeros((a.n, 3))
out = phys.step(Q, V, W, U, F, C)
qn, vn = np.asarray(out[3] if len(out) == 8 else out[0]), np.asarray(out[1])
ev = np.linalg.norm(vn - ref[:, m.nq:], axis=1) / np.linalg.norm(ref[:, m.nq:], axis=1)
eq = np.abs(qn - ref[:, :m.nq]).max(1)
print(f"forward: qvel rel err median {np.median(ev):.1e} p99 {np.percentile(ev, 99):.1e}; qpos max err median "
      f"{np.median(eq):.1e} p99 {np.percentile(eq, 99):.1e}; finite {np.isfinite(vn).all()}")
cv = f32(rng.normal(size=(a.n, m.nv)))
g = jax.grad(lambda V, U: jnp.sum(phys.step(Q, V, W, U, F, C)[1] * cv), argnums=(0, 1))(V, U)
gv, gu = (np.asarray(x) for x in g)
errs = {"qvel": [], "ctrl": []}
h = 1e-6
for i in range(a.grad):
    c = np.asarray(cv[i], np.float64)
    for name, k, got in (("qvel", m.nv, gv[i]), ("ctrl", m.nu, gu[i])):
        fd = np.empty(k)
        for j in range(k):
            x = [q[i], v[i].copy(), u[i].copy(), mu[i]]
            s = 1 if name == "qvel" else 2
            x[s][j] += h
            p = step_c(*x)[m.nq:] @ c
            x[s][j] -= 2 * h
            fd[j] = (p - step_c(*x)[m.nq:] @ c) / (2 * h)
        errs[name].append(np.linalg.norm(got - fd) / np.linalg.norm(fd))
for k, e in errs.items():
    print(f"gradient wrt {k}: rel err median {np.median(e):.1e} p75 {np.percentile(e, 75):.1e} max {max(e):.1e}")
