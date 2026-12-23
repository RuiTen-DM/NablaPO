"""The deployment controller in MuJoCo C: a plant that differs from training (1 kHz torque-level PD as the motors run
it, float64 physics, control latency, sensor noise, friction and gain errors), so a policy that only works in the
training simulator fails here first.

    python deploy/r1/sim2sim.py POLICY_DIR --walk                              # velocity grid
    python deploy/r1/sim2sim.py POLICY_DIR --dance A.npz B.npz [--video out.mp4]   # stand, walk, dance, walk
Options: --mu 0.2 0.6 1.0  --latency 0 10 20 (ms)  --kp 0.8 1.0  --seeds 2  --push 0.5
"""

import argparse
import itertools
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DT, Controller, RobotState  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nablapo.tasks.r1 import model as r1  # noqa: E402

H = 0.001
SOFT = float(os.environ.get("R1_SOFT", 0.02))  # --soft


class Plant:
    def __init__(self, mu=1.0, latency_ms=0, kp=1.0, seed=0, visuals=False, noise=True):
        m, _ = r1.build_model(100, visuals)
        m.opt.timestep = H
        foot = [i for i in range(m.npair) if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")]
        m.pair_friction[foot, :2] = mu
        m.pair_solref[foot, 0] = SOFT  # contact time constant: 0.02 as in training (hard floor), larger: a soft mat
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, :3] = 1.0, 0.0  # torque motors
        m.actuator_ctrllimited[:] = 0
        self.m, self.d, self.tau_max, self.kp = m, mujoco.MjData(m), r1.effort_limits(m), kp
        self.rng, self.lat, self.noise = np.random.default_rng(seed), int(latency_ms), noise
        self.bias = self.rng.uniform(-0.01, 0.01, m.nu) * noise
        q0 = r1.default_pose(m)
        d = self.d
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = (0, 0, 1), (1, 0, 0, 0), q0
        mujoco.mj_kinematics(m, d)
        d.qpos[2] = 1 - min(d.geom(f"{s}_foot3_collision").xpos[2] - 0.01 for s in ("left", "right"))
        mujoco.mj_forward(m, d)
        self.cmd = None
        self.sat, self.peak, self.n = np.zeros(m.nu), np.zeros(m.nu), 0

    def state(self):
        d, r, k = self.d, self.rng, float(self.noise)
        return RobotState(d.qpos[7:] + self.bias + k * r.normal(0, 0.003, self.m.nu),
                          d.qvel[6:] + k * r.normal(0, 0.2, self.m.nu), d.qpos[3:7].copy(),
                          d.qvel[3:6] + k * r.normal(0, 0.05, 3))

    share = 0.0  # strength of the gantry / helper that keeps the pelvis upright and in place while standing up

    def _hold(self):
        d, b, k = self.d, self.m.body("pelvis").id, self.share
        up = np.cross(d.xmat[b].reshape(3, 3)[:, 2], [0, 0, 1.0])
        d.xfrc_applied[b, :2] = -k * (500 * d.qpos[:2] + 60 * d.qvel[:2])
        d.xfrc_applied[b, 3:] = k * (150 * up - 3 * (d.xmat[b].reshape(3, 3) @ d.qvel[3:6]))

    def run(self, cmd):
        """20 ms with the new command arriving after the latency."""
        d = self.d
        for i in range(int(DT / H)):
            c = cmd if (i >= self.lat or self.cmd is None) else self.cmd
            tau = self.kp * c.kp * (c.q - d.qpos[7:]) - c.kd * d.qvel[6:]
            self.sat += np.abs(tau) >= self.tau_max
            tau = np.clip(tau, -self.tau_max, self.tau_max)
            self.peak = np.maximum(self.peak, np.abs(tau))
            self.n += 1
            d.ctrl[:] = tau
            self._hold()
            mujoco.mj_step(self.m, d)
        self.cmd = cmd

    def push(self, v):
        a = self.rng.uniform(-np.pi, np.pi)
        self.d.qvel[:2] += v * np.array([np.cos(a), np.sin(a)])

    def fallen(self):
        return self.d.qpos[2] < 0.25 and self.d.body("pelvis").xmat[8] < 0.5 or not np.isfinite(self.d.qpos).all()


def heading_vel(d):
    y = np.arctan2(*(lambda R: (R[3], R[0]))(d.body("pelvis").xmat))
    v = d.qvel[:2]
    return np.array([np.cos(y) * v[0] + np.sin(y) * v[1], -np.sin(y) * v[0] + np.cos(y) * v[1],
                     (d.body("pelvis").xmat.reshape(3, 3) @ d.qvel[3:6])[2]])


def walk_trial(a):
    pol, cmd, mu, lat, kp, seed, push = a
    p, c = Plant(mu, lat, kp, seed), Controller(pol, vmax=(1.2, 0.5, 1.2))
    c.stand(0.5)
    vel, n = np.zeros(3), 0
    for t in range(int(9 / DT)):
        if t == 26:
            c.walk()
        p.share = float(np.clip((51 - t) / 25, 0, 1))
        if t == 75:
            c.command(*cmd)
        if push and t in (200, 300, 400):
            p.push(push)
        p.run(c.step(p.state()))
        if c.mode == "damp":
            return dict(cmd=cmd, mu=mu, lat=lat, kp=kp, ok=False, why=c.fault, t=t * DT)
        if t * DT >= 5:
            vel, n = vel + heading_vel(p.d), n + 1
    e = vel / n - cmd
    return dict(cmd=cmd, mu=mu, lat=lat, kp=kp, ok=True, lin=float(np.hypot(*e[:2])), yaw=float(abs(e[2])),
                peak=float((p.peak / p.tau_max).max()), sat=float((p.sat / p.n).max()))


def dance_trial(a, frames=None):
    pol, perf, mu, lat, kp, seed, push = a
    p, c = Plant(mu, lat, kp, seed, visuals=frames is not None), Controller(pol)
    z = dict(np.load(perf))
    c.stand(0.5)
    err, state, extra = [], "stand", 0
    ref0 = None
    for t in range(int(200 / DT)):
        if t == 26:
            c.walk()
        p.share = float(np.clip((51 - t) / 25, 0, 1))
        if t == 126:
            assert c.dance(z), "dance refused"
        if t > 130 and c.mode == "walk":
            state, extra = "done", extra + 1
            if extra > 100:
                break
        if push and c.mode == "dance" and t % 250 == 249:
            p.push(push)
        k = c.t
        if c.mode == "dance":
            if ref0 is None:
                ref0 = p.d.qpos[:2].copy()
            i = min(k, len(z["q"]) - 1)
            err.append(np.abs(p.d.qpos[7:] - z["q"][i]).mean())
        p.run(c.step(p.state()))
        if frames is not None:
            frames(p, c)
        if c.mode == "damp":
            return dict(perf=Path(perf).stem, mu=mu, lat=lat, kp=kp, ok=False, why=c.fault, t=round((t - 126) * DT, 1),
                        of=round(len(z["q"]) * DT, 1))
    names = c.joints
    j = int((p.sat / p.n).argmax())
    return dict(perf=Path(perf).stem, mu=mu, lat=lat, kp=kp, ok=state == "done", why="", err=float(np.mean(err)),
                sat=float((p.sat / p.n).max()), sat_joint=names[j], peak={names[i]: round(float(p.peak[i]), 1) for i in
                                                                          np.argsort(-p.peak / p.tau_max)[:4]})


def video(pol, perf, out, mu=1.0):
    import mediapy
    imgs, R, cam = [], {}, mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 2.8, -12, 130

    def grab(p, c):
        if "r" not in R:
            p.m.vis.global_.offwidth, p.m.vis.global_.offheight = 640, 480
            R["r"], R["o"], R["n"] = mujoco.Renderer(p.m, 480, 640), mujoco.MjvOption(), 0
            R["o"].geomgroup[:] = [1, 1, 1, 0, 0, 0]
        R["n"] += 1
        if R["n"] % 2:
            cam.lookat[:] = [p.d.qpos[0], p.d.qpos[1], 0.65]
            R["r"].update_scene(p.d, cam, R["o"])
            imgs.append(R["r"].render().copy())
    r = dance_trial((pol, perf, mu, 5, 1.0, 0, 0.0), grab)
    mediapy.write_video(out, imgs, fps=25)
    print(out, r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--walk", action="store_true")
    ap.add_argument("--dance", nargs="*", default=[])
    ap.add_argument("--mu", nargs="+", type=float, default=[0.3, 0.6, 1.0])
    ap.add_argument("--latency", nargs="+", type=int, default=[5])
    ap.add_argument("--kp", nargs="+", type=float, default=[1.0])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--soft", type=float, default=0.02, help="floor contact time constant (s); standing sinks 0.3 mm at 0.02 (training), 1.5 mm at 0.06 (carpet), about 1 cm at 0.15 (mat)")
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--video")
    ap.add_argument("--json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    a = ap.parse_args()
    if a.video:
        return video(a.policy, a.dance[0], a.video, a.mu[0] if len(a.mu) == 1 else 1.0)
    grid = list(itertools.product(a.mu, a.latency, a.kp, range(a.seed0, a.seed0 + a.seeds)))
    os.environ["R1_SOFT"] = str(a.soft)
    res = []
    with ProcessPoolExecutor(a.workers, multiprocessing.get_context("spawn")) as ex:
        if a.walk:
            cmds = [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (1.0, 0, 0), (-0.4, 0, 0), (0, 0.3, 0), (0, -0.3, 0),
                    (0, 0, 0.8), (0, 0, -0.8), (0.5, 0, 0.5)]
            res += ex.map(walk_trial, [(a.policy, c, *g, a.push) for g in grid for c in cmds])
        if a.dance:
            res += ex.map(dance_trial, [(a.policy, p, *g, a.push) for p in a.dance for g in grid])
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    key = lambda r: (r.get("perf", "walk"), r["mu"], r["lat"], r["kp"])  # noqa: E731
    for k, rs in itertools.groupby(sorted(res, key=key), key):
        rs = list(rs)
        ok = [r for r in rs if r["ok"]]
        extra = ""
        if ok and "lin" in ok[0]:
            extra = (f"lin err {np.mean([r['lin'] for r in ok]):.3f} (max {max(r['lin'] for r in ok):.3f}) m/s, yaw err "
                     f"{np.mean([r['yaw'] for r in ok]):.3f} rad/s")
        elif ok:
            extra = f"joint err {np.mean([r['err'] for r in ok]):.3f} rad, at limit {max(r['sat'] for r in ok):.1%} " \
                    f"({ok[0]['sat_joint']}), peak {ok[0]['peak']}"
        bad = [f"{r.get('cmd', '')}{r['why']} at {r['t']:.1f}s" for r in rs if not r["ok"]]
        print(f"{k[0]:26s} mu {k[1]:.2f} lat {k[2]:2d} ms kp x{k[3]:.1f}: {len(ok)}/{len(rs)} ok  {extra}  {bad[:3]}")


if __name__ == "__main__":
    main()
