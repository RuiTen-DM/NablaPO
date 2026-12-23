"""Retarget G1 motion CSVs (LAFAN1 G1 retargets) to the Unitree R1.

The R1's arms and legs have the G1's joint layout with other link lengths and ranges; it has no waist pitch and no
wrist pitch / yaw. So link orientations carry over directly, and positions scale with the leg length. Per frame a
damped least-squares IK (joint limits as bounds, warm-started from the previous frame) fits
  - both soles: position = s x the G1's sole position in the world, and orientation. One scale for the whole world
    keeps planted feet planted and the floor at z = 0;
  - the pelvis: position s x the G1's, orientation (soft: it takes up the G1's waist pitch);
  - the torso orientation;
  - upper arm, forearm and hand orientations, thigh orientation (soft).
Output rows have the input's layout and rate: root xyz, root quaternion (x, y, z, w), the 24 R1 joints in the order of
nablapo.tasks.r1. LAFAN1 is CC BY-NC-ND 4.0: the output is an adaptation for internal research and must not be shared.

    python scripts/retarget_r1.py G1_DIR OUT_DIR --g1-xml G1.xml [--only dance1_subject1,walk1]
G1.xml: any G1 MJCF with the 29 joints (default: the Menagerie scene of scripts/setup_menagerie.sh).
Writes OUT_DIR/<clip>.csv and OUT_DIR/report.json (per-clip errors, limits, foot slip, penetration, self-contact).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from nablapo.tasks.r1 import model as r1  # noqa: E402

G1_SOLE, R1_SOLE = np.array([0.039, 0.0, -0.035]), np.array([0.0415, 0.0, -0.053])  # in the ankle-roll frame
SCALE = 0.743 / 0.792  # pelvis height above the soles with straight legs, R1 / G1
SIDES = ("left", "right")
# (R1 body, G1 body, orientation weight); positions: soles W_SOLE, pelvis W_PELVIS (per metre)
ORI = [("pelvis", "pelvis", 0.4), ("torso_link", "torso_link", 1.0)]
for _s in SIDES:
    ORI += [(f"{_s}_ankle_roll_link", f"{_s}_ankle_roll_link", 1.0), (f"{_s}_hip_yaw_link", f"{_s}_hip_yaw_link", 0.1),
            (f"{_s}_shoulder_yaw_link", f"{_s}_shoulder_yaw_link", 0.5), (f"{_s}_elbow_link", f"{_s}_elbow_link", 0.6),
            (f"{_s}_wrist_roll_link", f"{_s}_wrist_roll_link", 0.3)]
W_SOLE, W_PELVIS, DAMP = 50.0, 4.0, 0.03
W_PREV = 0.05  # per rad, towards the previous frame's joints: keeps redundant joints from jumping
W_G1 = 0.1     # per rad, towards the G1's angle of the same joint: selects the G1's knee / hip branch
BRANCH = 0.8   # rad: a hip or knee further than this from the G1's is re-solved from the G1's pose
STEP = 0.25    # largest joint / root change of one IK iteration (rad, m)
MARGIN = 0.02  # rad kept from each joint limit
_M = {}


def _init(g1_xml):
    _M["g"] = mujoco.MjModel.from_xml_path(str(g1_xml))
    _M["r"], _ = r1.build_model()


def _quat_err(target, q):
    """World-frame rotation vector from orientation q to target."""
    neg, dq, v = np.empty(4), np.empty(4), np.empty(3)
    mujoco.mju_negQuat(neg, q)
    mujoco.mju_mulQuat(dq, target, neg)
    mujoco.mju_quat2Vel(v, dq, 1.0)
    return v


def _lowest(m, d, geoms):
    z = []
    for g in geoms:
        z.append(d.geom_xpos[g, 2] - m.geom_size[g, 1] * abs(d.geom_xmat[g, 8]) - m.geom_size[g, 0])
    return min(z)


def retarget(raw):
    """(R1 rows, per-frame diagnostics) of G1 rows."""
    g, m = _M["g"], _M["r"]
    gd, d = mujoco.MjData(g), mujoco.MjData(m)
    gb = [g.body(b).id for _, b, _ in ORI]
    rb = [m.body(b).id for b, _, _ in ORI]
    w = np.array([x[2] for x in ORI])
    g_ank = [g.body(f"{s}_ankle_roll_link").id for s in SIDES]
    r_ank = [m.body(f"{s}_ankle_roll_link").id for s in SIDES]
    lo, hi = m.jnt_range[1:, 0] + MARGIN, m.jnt_range[1:, 1] - MARGIN
    names = r1.joint_names(m)
    lo[[i for i, x in enumerate(names) if "knee" in x]] = 0.0  # the vendor range allows 10 deg of hyperextension
    leg = np.array([i for i, x in enumerate(names) if "hip" in x or "knee" in x])
    prior = np.array([0.0 if "waist" in x else W_G1 ** 2 for x in names])
    gi = [g.jnt_qposadr[g.joint(n).id] for n in names]
    caps = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    gcaps = [i for i in range(g.ngeom) if g.geom_type[i] in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE))]
    n, nv = len(raw), m.nv
    out, diag = np.empty((n, 7 + m.nu)), {k: np.empty(n) for k in
                                          ("sole", "sole_rot", "pelvis_rot", "torso_rot", "arm_rot", "limit", "low",
                                           "self", "iters", "g1_low", "branch")}
    sole_xy, g_sole = np.empty((n, 2, 3)), np.empty((n, 2, 3))
    rows, J, jp = 3 * len(ORI) + 9, np.zeros((3 * len(ORI) + 9, nv)), np.zeros((3, nv))
    q, dq_full, e = np.empty(m.nq), np.zeros(nv), np.empty(rows)
    jj = np.arange(6, nv)

    def solve(q, tq, ts, tp, qg, prev, iters):
        """Refines q in place; (cost at the last linearisation, iterations)."""
        for it in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for k, b in enumerate(rb):
                mujoco.mj_jacBody(m, d, None, jp, b)
                J[3 * k:3 * k + 3] = w[k] * jp
                e[3 * k:3 * k + 3] = w[k] * _quat_err(tq[k], d.xquat[b])
            o = 3 * len(ORI)
            for k, b in enumerate(r_ank):
                p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ R1_SOLE
                mujoco.mj_jac(m, d, jp, None, p, b)
                J[o + 3 * k:o + 3 * k + 3] = W_SOLE * jp
                e[o + 3 * k:o + 3 * k + 3] = W_SOLE * (ts[k] - p)
            mujoco.mj_jacBody(m, d, jp, None, rb[0])
            J[o + 6:] = W_PELVIS * jp
            e[o + 6:] = W_PELVIS * (tp - d.xpos[rb[0]])
            H, b_ = J.T @ J + DAMP ** 2 * np.eye(nv), J.T @ e
            H[jj, jj] += prior
            b_[6:] += prior * (qg - q[7:])
            cost = e @ e + prior @ (qg - q[7:]) ** 2
            if prev is not None:
                H[range(6, nv), range(6, nv)] += W_PREV ** 2
                b_[6:] += W_PREV ** 2 * (prev - q[7:])
            free = np.ones(nv, bool)
            dq_full[:] = 0.0
            for _ in range(4):  # bounds by active set: joints that would leave the range are fixed at it
                idx = np.flatnonzero(free)
                fix = np.flatnonzero(~free)
                dq_full[idx] = np.linalg.solve(H[np.ix_(idx, idx)], b_[idx] - H[np.ix_(idx, fix)] @ dq_full[fix])
                x = q[7:] + dq_full[6:]
                bad = ((x < lo - 1e-9) | (x > hi + 1e-9)) & free[6:]
                if not bad.any():
                    break
                dq_full[6:][bad] = np.clip(x, lo, hi)[bad] - q[7:][bad]
                free[6:][bad] = False
            dq_full[:] *= min(1.0, STEP / max(np.abs(dq_full).max(), 1e-9))
            mujoco.mj_integratePos(m, q, dq_full, 1.0)
            q[7:] = np.clip(q[7:], lo, hi)
            if np.abs(dq_full).max() < 2e-4:
                break
        return cost, it + 1

    prev = None
    for f in range(n):
        gd.qpos[:7], gd.qpos[7:] = raw[f, [0, 1, 2, 6, 3, 4, 5]], raw[f, 7:]
        mujoco.mj_kinematics(g, gd)
        tq = gd.xquat[gb].copy()
        ts = np.array([gd.xpos[b] + gd.xmat[b].reshape(3, 3) @ G1_SOLE for b in g_ank])
        g_sole[f] = ts
        ts = SCALE * ts
        tp = SCALE * gd.xpos[g.body("pelvis").id]
        if f == 0:
            q[:3], q[3:7], q[7:] = tp, tq[0], np.clip(gd.qpos[gi], lo, hi)
        qg = np.clip(gd.qpos[gi], lo, hi)
        cost, it = solve(q, tq, ts, tp, qg, prev, 100 if f == 0 else 25)
        if np.abs(q[7:] - qg)[leg].max() > BRANCH:
            alt = np.concatenate([tp, tq[0], qg])
            c2, it2 = solve(alt, tq, ts, tp, qg, None, 60)
            it += it2
            if c2 < cost:
                q[:] = alt
        prev = q[7:].copy()
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        err = np.degrees([np.linalg.norm(_quat_err(tq[k], d.xquat[b])) for k, b in enumerate(rb)])
        sole_xy[f] = [d.xpos[b] + d.xmat[b].reshape(3, 3) @ R1_SOLE for b in r_ank]
        diag["sole"][f] = np.linalg.norm(sole_xy[f] - ts, axis=1).max()
        diag["pelvis_rot"][f], diag["torso_rot"][f] = err[0], err[1]
        diag["sole_rot"][f] = max(err[2], err[7])
        diag["arm_rot"][f] = max(err[4], err[5], err[9], err[10])
        diag["limit"][f] = np.mean((q[7:] < lo + 1e-3) | (q[7:] > hi - 1e-3))
        diag["low"][f] = _lowest(m, d, caps)
        diag["self"][f] = min([0.0] + [c.dist for c in d.contact if 0 not in (m.geom_bodyid[c.geom1],
                                                                             m.geom_bodyid[c.geom2])])
        diag["iters"][f] = it
        diag["branch"][f] = np.abs(q[7:] - qg)[leg].max()
        diag["g1_low"][f] = min(gd.geom_xpos[i, 2] - g.geom_size[i, 0] - abs(gd.geom_xmat[i, 8]) * (
            g.geom_size[i, 1] if g.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0) for i in gcaps)
        out[f, :3], out[f, 3:7], out[f, 7:] = q[:3], q[[4, 5, 6, 3]], q[7:]
    return out, diag, sole_xy, g_sole


def report(raw, out, diag, sole, g_sole, fps=30.0):
    # planted: the G1 sole centre moves slower than 0.1 m/s and is within 3 cm of its lowest height
    v = np.linalg.norm(np.diff(g_sole[..., :2], axis=0), axis=-1) * fps
    planted = (v < 0.1) & (g_sole[1:, :, 2] < np.percentile(g_sole[..., 2], 2) + 0.03)
    vr = np.linalg.norm(np.diff(sole[..., :2], axis=0), axis=-1) * fps
    dj, dg = np.abs(np.diff(out[:, 7:], axis=0)) * fps, np.abs(np.diff(raw[:, 7:], axis=0)) * fps
    p = lambda x, q: float(np.percentile(x, q))  # noqa: E731
    return dict(frames=len(out), sole_cm_p99=100 * p(diag["sole"], 99), sole_cm_max=100 * float(diag["sole"].max()),
                sole_deg_p99=p(diag["sole_rot"], 99), pelvis_deg_p95=p(diag["pelvis_rot"], 95),
                torso_deg_p95=p(diag["torso_rot"], 95), arm_deg_p95=p(diag["arm_rot"], 95),
                limit_share=float(diag["limit"].mean()), slip_r1=float(vr[planted].mean()) if planted.any() else 0.0,
                slip_g1=float(v[planted].mean()) if planted.any() else 0.0, low_cm_p1=100 * p(diag["low"], 1),
                low_cm_p5=100 * p(diag["low"], 5), low_cm_min=100 * float(diag["low"].min()),
                g1_low_cm_p5=100 * p(diag["g1_low"], 5), g1_low_cm_min=100 * float(diag["g1_low"].min()),
                self_share=float((diag["self"] < -0.005).mean()), self_cm_max=-100 * float(diag["self"].min()),
                qd_max=float(dj.max()), qd_max_g1=float(dg.max()), qd_p999=p(dj, 99.9), qd_p999_g1=p(dg, 99.9),
                flip_share=float((diag["branch"] > BRANCH).mean()), leg_dev_max=float(diag["branch"].max()),
                iters=float(diag["iters"].mean()))


def _job(a):
    src, dst, limit = a
    raw = np.loadtxt(src, delimiter=",")[:limit]
    out, *rest = retarget(raw)
    if limit is None:
        tmp = dst.with_suffix(".tmp")
        np.savetxt(tmp, out, delimiter=",", fmt="%.6f")
        os.replace(tmp, dst)
    return src.stem, report(raw, out, *rest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("g1_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--g1-xml", type=Path)
    ap.add_argument("--only", default="", help="comma list of name prefixes")
    ap.add_argument("--frames", type=int, help="first N frames only: prints the report, writes no CSV")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()
    if a.g1_xml is None:
        from nablapo.data import menagerie_dir
        a.g1_xml = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
    pre = tuple(x for x in a.only.split(",") if x)
    src = sorted(p for p in a.g1_dir.glob("*.csv") if not pre or p.stem.startswith(pre))
    if not src:
        raise SystemExit(f"no CSVs in {a.g1_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    src.sort(key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.g1_xml,)) as ex:
        res = dict(sorted(ex.map(_job, [(p, a.out_dir / p.name, a.frames) for p in src])))
    if a.frames is None:
        (a.out_dir / "report.json").write_text(json.dumps(res, indent=1))
    keys = ("sole_cm_p99", "sole_cm_max", "sole_deg_p99", "pelvis_deg_p95", "torso_deg_p95", "arm_deg_p95", "limit_share", "slip_r1",
            "slip_g1", "low_cm_p5", "low_cm_min", "g1_low_cm_p5", "g1_low_cm_min", "self_share", "self_cm_max", "qd_max", "qd_max_g1", "flip_share", "leg_dev_max", "iters")
    print(f"{'clip':24s}" + "".join(f"{k.replace('_share', '_sh')[:10]:>11s}" for k in keys))
    for n, r in res.items():
        print(f"{n:24s}" + "".join(f"{r[k]:11.2f}" for k in keys))


if __name__ == "__main__":
    main()
