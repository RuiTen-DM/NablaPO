"""Drive the R1 policy by hand in a MuJoCo window: the robot's controller (controller.py) on the sim2sim plant.

    .venv/bin/python deploy/r1/play.py [POLICY_DIR] [--dance A.npz B.npz ...] [--mu 1.0 --latency 10 --kp 1.0 --soft 0.02]
Defaults: ~/Code/data/r1_deploy (its policy and every performance).

    Up / Down      forward speed +- 0.1 m/s          6 7 8 9     start dance 1 2 3 4 (stops walking first)
    Left / Right   turn +- 0.2 rad/s                 Enter       stop the dance, back to standing
    PgUp / PgDn    sideways +- 0.1 m/s               End         push the robot (0.4 m/s)
    Space          stop walking                      - / =       floor friction down / up
    Home           show / hide the reference ghost   Backspace   reset (also after a fall)
"""

import argparse
import os
import sys
import time
from pathlib import Path

# GLFW's Wayland window hangs, and with vsync a hidden window (locked screen) is drawn once per second
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
os.environ.setdefault("vblank_mode", "0")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2sim  # noqa: E402
from controller import DT, Controller, quat_mul, yaw_of, yaw_quat  # noqa: E402

UP, DOWN, LEFT, RIGHT, PGUP, PGDN, HOME, END, ENTER, BACK, SPACE = 265, 264, 263, 262, 266, 267, 268, 269, 257, 259, 32
MUS = [0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2]


class Game:
    def __init__(self, policy, dances, mu=1.0, latency=10, kp=1.0, vmax=(0.6, 0.3, 0.8)):
        self.policy, self.vmax = policy, vmax
        self.names, self.perfs = [Path(p).stem for p in dances], [dict(np.load(p)) for p in dances]
        self.p = sim2sim.Plant(mu, latency, kp, 0, visuals=True)
        self.foot = [i for i in range(self.p.m.npair) if "_foot" in self.p.m.pair(i).name
                     and self.p.m.pair(i).name.endswith("_floor")]
        self.mu, self.q0, self.v0 = mu, self.p.d.qpos.copy(), self.p.d.qvel.copy()
        self.ref, self.ghost, self.keys = mujoco.MjData(self.p.m), True, []
        self.reset()

    def reset(self):
        p = self.p
        mujoco.mj_resetData(p.m, p.d)
        p.d.qpos[:], p.d.qvel[:], p.cmd = self.q0, self.v0, None
        mujoco.mj_forward(p.m, p.d)
        self.c = Controller(self.policy, self.vmax)
        self.c.stand(0.5)
        self.t, self.want, self.pending, self.origin, self.last, self.said = 0, np.zeros(3), None, None, "", ""

    def key(self, k):
        self.keys.append(k)  # handled in tick(), on the simulation thread

    def _key(self, k):
        d = {UP: (0, 0.1), DOWN: (0, -0.1), PGUP: (1, 0.1), PGDN: (1, -0.1), LEFT: (2, 0.2), RIGHT: (2, -0.2)}
        if k in d:
            i, dv = d[k]
            self.want[i] = np.clip(round(self.want[i] + dv, 2), -self.vmax[i], self.vmax[i])
            self.pending = None
        elif k == SPACE:
            self.want[:] = 0
        elif 54 <= k < 54 + len(self.perfs):
            self.want[:], self.pending = 0, k - 54
        elif k == ENTER:
            self.pending = None
            self.c.walk()
        elif k == END:
            self.p.push(0.4)
        elif k == HOME:
            self.ghost = not self.ghost
        elif k == BACK:
            self.reset()
        elif k in (45, 61):
            i = int(np.argmin(np.abs(np.array(MUS) - self.mu))) + (1 if k == 61 else -1)
            self.mu = MUS[min(max(i, 0), len(MUS) - 1)]
            self.p.m.pair_friction[self.foot, :2] = self.mu

    def tick(self):
        while self.keys:
            self._key(self.keys.pop(0))
        c, p = self.c, self.p
        if self.t == 26:
            c.walk()
        p.share = float(np.clip((51 - self.t) / 25, 0, 1))
        if c.mode == "walk" and self.t > 60:
            c.command(*self.want)
            if self.pending is not None and np.abs(c.cmd).sum() < 1e-6 and np.abs(p.d.qvel[:2]).max() < 0.15:
                self.playing = self.pending
                c.dance(self.perfs[self.pending])
                self.pending, self.origin = None, None
        k = c.t
        p.run(c.step(p.state()))
        if c.mode == "dance":
            f = self.perfs[self.playing]
            if self.origin is None:
                self.origin = p.d.qpos[:2].copy()
                self.turn = yaw_quat(yaw_of(p.d.qpos[3:7]) - yaw_of(f["root_quat"][0]))
            i = min(k + 1, len(f["q"]) - 1)
            a = 2 * np.arctan2(self.turn[3], self.turn[0])
            dx = f["root"][i, :2] - f["root"][0, :2]
            self.ref.qpos[:3] = (self.origin[0] + np.cos(a) * dx[0] - np.sin(a) * dx[1],
                                 self.origin[1] + np.sin(a) * dx[0] + np.cos(a) * dx[1], f["root"][i, 2])
            self.ref.qpos[3:7], self.ref.qpos[7:] = quat_mul(self.turn, f["root_quat"][i]), f["q"][i]
            mujoco.mj_kinematics(p.m, self.ref)
        self.t += 1

    def status(self):
        c = self.c
        if c.mode == "damp":
            s = f"FELL / STOPPED: {c.fault}  (Backspace: reset)"
        elif c.mode == "dance":
            s = f"dance {self.names[self.playing]}  {c.t * DT:.0f} / {len(self.perfs[self.playing]['q']) * DT:.0f} s"
        elif self.pending is not None:
            s = f"stopping, then {self.names[self.pending]}"
        else:
            v = sim2sim.heading_vel(self.p.d)
            s = f"{c.mode}  command vx {self.want[0]:+.1f} vy {self.want[1]:+.1f} turn {self.want[2]:+.1f}   " \
                f"actual {v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}"
        return s, f"friction {self.mu:.1f}   " + "   ".join(f"[{6 + i}] {n}" for i, n in enumerate(self.names))

    def draw_ghost(self, scn, opt):
        scn.ngeom = 0
        if self.ghost and self.c.mode == "dance":
            mujoco.mjv_addGeoms(self.p.m, self.ref, opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
            for i in range(scn.ngeom):
                scn.geoms[i].rgba[:] = (0.2, 0.6, 1.0, 0.25)


def main():
    home = Path.home() / "Code" / "data" / "r1_deploy"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", nargs="?", default=str(home / "policy"))
    ap.add_argument("--dance", nargs="*", default=sorted(map(str, (home / "performances").glob("*.npz"))))
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--latency", type=int, default=10)
    ap.add_argument("--kp", type=float, default=1.0)
    ap.add_argument("--soft", type=float, default=0.02)
    a = ap.parse_args()
    import mujoco.viewer
    sim2sim.SOFT = a.soft
    g = Game(a.policy, a.dance[:4], a.mu, a.latency, a.kp)
    print(__doc__)
    with mujoco.viewer.launch_passive(g.p.m, g.p.d, key_callback=g.key, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.0, -12, 130
        v.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        nxt, said = time.monotonic(), ""
        while v.is_running():
            with v.lock():
                g.tick()
                v.cam.lookat[:] = 0.9 * v.cam.lookat + 0.1 * np.array([*g.p.d.qpos[:2], 0.65])
                g.draw_ghost(v.user_scn, v.opt)
            s, t = g.status()
            v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, s, ""),
                         (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, t, "")])
            if g.c.mode == "damp" and g.c.fault != said:
                print(s)
            said = g.c.fault
            v.sync()
            nxt = max(nxt + DT, time.monotonic() - 0.1)
            time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    main()
