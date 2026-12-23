"""Cut a dance out of an R1 clip and make it playable from standing: standing pose -> blend -> segment -> blend ->
standing pose, at 50 Hz, with the policy's reference features precomputed.

    python deploy/r1/make_performance.py CLIP.csv OUT.npz [--start S --end S]      # seconds in the clip
    python deploy/r1/make_performance.py CLIP.csv --list [--min 8 --max 30]        # candidate segments

--list looks for frames where the robot nearly stands (upright, both soles flat on the floor, slow) and prints pairs of
them. The blends move the joints and the root; a segment whose ends are far from standing drags its feet there.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nablapo.tasks.r1 import model as r1  # noqa: E402
from nablapo.tasks.tracking import motion  # noqa: E402

FPS = 50.0


def stand_qpos(m, xy=(0.0, 0.0), yaw=0.0):
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[3], d.qpos[7:] = 1.0, r1.default_pose(m)
    mujoco.mj_kinematics(m, d)
    z = min(d.geom(f"{s}_foot3_collision").xpos[2] - m.geom(f"{s}_foot3_collision").size[0] for s in ("left", "right"))
    return np.concatenate([[*xy, -z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], r1.default_pose(m)])


def yaw(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def slerp(a, b, t):
    if a @ b < 0:
        b = -b
    th = np.arccos(np.clip(a @ b, -1, 1))
    q = a + t * (b - a) if th < 1e-4 else (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)
    return q / np.linalg.norm(q)


def blend(a, b, seconds):
    s = np.linspace(0, 1, int(seconds * FPS), endpoint=False)
    s = s ** 3 * (10 - 15 * s + 6 * s * s)
    return np.array([np.concatenate([(1 - t) * a[:3] + t * b[:3], slerp(a[3:7], b[3:7], t), (1 - t) * a[7:] + t * b[7:]])
                     for t in s])


def velocities(m, q):
    v = np.zeros((len(q), m.nv))
    for i in range(len(q)):
        a, b = max(i - 1, 0), min(i + 1, len(q) - 1)
        mujoco.mj_differentiatePos(m, v[i], (b - a) / FPS, q[a], q[b])
    return v


def rot_inv(q, v):
    """R(q)^T v, rows."""
    out = np.empty((len(q), 3))
    n = np.empty(4)
    for i, (a, b) in enumerate(zip(q, np.broadcast_to(v, (len(q), 3)))):
        mujoco.mju_negQuat(n, a)
        mujoco.mju_rotVecQuat(out[i], np.asarray(b, float), n)
    return out


def features(q, v, q0):
    """nablapo.tasks.tracking.env.goal_features."""
    y = yaw(q[:, 3:7])
    qy = np.stack([np.cos(y / 2), 0 * y, 0 * y, np.sin(y / 2)], -1)
    return np.concatenate([q[:, 7:] - q0, v[:, 6:] * 0.2, rot_inv(q[:, 3:7], [0, 0, -1.0]), v[:, 3:6] * 0.5,
                           rot_inv(qy, v[:, :3]), q[:, 2:3]], 1).astype(np.float32)


def performance(m, seg, t_in=1.5, t_out=1.5, hold=0.6):
    """seg: (n, nq) reference rows at 50 Hz -> the performance dict."""
    a, b = seg[0], seg[-1]
    sa, sb = stand_qpos(m, a[:2], yaw(a[3:7])), stand_qpos(m, b[:2], yaw(b[3:7]))
    h = int(hold * FPS)
    q = np.concatenate([np.tile(sa, (h, 1)), blend(sa, a, t_in), seg, blend(b, sb, t_out), np.tile(sb, (2 * h, 1))])
    v = velocities(m, q)
    d, tq = mujoco.MjData(m), np.empty((len(q), 4))
    for i, x in enumerate(q):
        d.qpos[:] = x
        mujoco.mj_kinematics(m, d)
        tq[i] = d.body("torso_link").xquat
    return dict(feat=features(q, v, r1.default_pose(m)), q=q[:, 7:], root=q[:, :3], root_quat=q[:, 3:7], torso_quat=tq,
                fps=np.array(FPS))


def standing_score(m, q, v):
    """Per frame: distance from standing (0: standing still at the default pose)."""
    d, s = mujoco.MjData(m), np.empty(len(q))
    q0, z0 = r1.default_pose(m), stand_qpos(m)[2]
    leg = np.arange(m.nu) < 12
    feet = [m.body(f"{x}_ankle_roll_link").id for x in ("left", "right")]
    for i, x in enumerate(q):
        d.qpos[:] = x
        mujoco.mj_kinematics(m, d)
        lift = max(d.xpos[f][2] for f in feet) - min(d.xpos[f][2] for f in feet)
        tilt = 1 - d.body("torso_link").xmat[8]
        s[i] = (np.abs(x[7:] - q0)[leg].mean() + 0.3 * np.abs(x[7:] - q0)[~leg].mean() + 10 * lift + 4 * tilt
                + 3 * abs(x[2] - z0) + 0.3 * np.linalg.norm(v[i, :3]) + 0.03 * np.abs(v[i, 6:]).mean())
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--min", type=float, default=8.0)
    ap.add_argument("--max", type=float, default=30.0)
    a = ap.parse_args()
    m, _ = r1.build_model()
    q, v = motion.reference_qpos_qvel(m, np.loadtxt(a.clip, delimiter=","))
    if a.list:
        s = standing_score(m, q, v)
        w = int(1.5 * FPS)
        ix = [i for i in range(len(s)) if s[i] == s[max(0, i - w):i + w].min()]
        pairs = [(max(s[i], s[j]), i, j) for i in ix for j in ix if a.min * FPS <= j - i <= a.max * FPS]
        for c, i, j in sorted(pairs)[:12]:
            k = slice(i, j)
            print(f"{i / FPS:7.2f} - {j / FPS:7.2f} s  ({(j - i) / FPS:5.1f} s)  ends {c:.2f}  min pelvis z "
                  f"{q[k, 2].min():.2f}  max tilt {np.degrees(np.arccos(np.clip(1 - 2 * (q[k, 4] ** 2 + q[k, 5] ** 2), -1, 1))).max():3.0f} deg"
                  f"  p99 |dq| {np.percentile(np.abs(v[k, 6:]), 99):.1f} rad/s")
        return
    i, j = int((a.start or 0) * FPS), int(a.end * FPS) if a.end else len(q)
    np.savez(a.out, **performance(m, q[i:j]))
    print(f"{a.out}: {(j - i) / FPS:.1f} s of {a.clip.stem}")


if __name__ == "__main__":
    main()
