"""Motion libraries: clips of root and joint trajectories at the control rate, with the world poses and velocities of
the tracked bodies computed once.

LAFAN1 loader: the G1 retargets of LAFAN1 (Ubisoft La Forge, CC BY-NC-ND 4.0) from the Hugging Face dataset
lvhaidong/LAFAN1_Retargeting_Dataset (g1/*.csv, 40 clips), downloaded by the user (scripts/download_lafan1.sh); the
directory is given by the config (task.data_dir) or $LAFAN1_G1_DIR. CSV rows (30 FPS): root xyz, root quaternion
(x, y, z, w), then the 29 G1 joints in the order of the model's actuators. Processed clips are cached as npz files
under the data directory (nablapo.data), keyed by the CSV's sha256.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ...data import cache_dir, sha256

FOOT_GEOMS = tuple(f"{side}_foot{i}_collision" for side in ("left", "right") for i in (1, 2, 3))
FIELDS = ("qpos", "qvel", "body_pos", "body_quat", "body_lin_vel", "body_ang_vel")


@dataclass
class MotionLibrary:
    """Concatenated clips at the control rate, indexed by a global frame id; last[f] is the last frame of the clip
    containing f (f + 1 > last[f]: the clip ended)."""
    qpos: np.ndarray          # (F, nq)
    qvel: np.ndarray          # (F, nv)
    body_pos: np.ndarray      # (F, nb, 3) world positions of `bodies`
    body_quat: np.ndarray     # (F, nb, 4) world orientations (wxyz)
    body_lin_vel: np.ndarray  # (F, nb, 3) world linear velocity of each body origin
    body_ang_vel: np.ndarray  # (F, nb, 3) world angular velocity
    last: np.ndarray          # (F,) int
    names: list
    starts: np.ndarray        # (nclip,) first frame of each clip
    fps: float
    bodies: tuple
    source: dict              # {clip name: sha256 of its source file}


def lafan1_dir(data_dir="", env="LAFAN1_G1_DIR"):
    d = data_dir or os.environ.get(env, "")
    if not d:
        raise FileNotFoundError(f"no LAFAN1 directory: set task.data_dir or ${env} (G1: scripts/download_lafan1.sh, "
                                "R1: scripts/retarget_r1.py)")
    return Path(d)


def clip_names(directory):
    """Every CSV in the directory, sorted (the order sets the frame ids and the reset bins)."""
    return sorted(p.stem for p in Path(directory).glob("*.csv"))


def _slerp(q0, q1, t):
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    small = theta < 1e-6
    s = np.where(small, 1.0, np.sin(theta))
    w0 = np.where(small, 1 - t, np.sin((1 - t) * theta) / s)
    w1 = np.where(small, t, np.sin(t * theta) / s)
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _resample(raw, fps_in, fps_out):
    n = len(raw)
    t_out = np.arange(0.0, (n - 1) / fps_in, 1.0 / fps_out)
    x = t_out * fps_in
    i0 = np.minimum(np.floor(x).astype(int), n - 2)
    w = (x - i0)[:, None]
    pos = (1 - w) * raw[i0, :3] + w * raw[i0 + 1, :3]
    joints = (1 - w) * raw[i0, 7:] + w * raw[i0 + 1, 7:]
    quat_wxyz = raw[:, [6, 3, 4, 5]]
    quat = _slerp(quat_wxyz[i0], quat_wxyz[i0 + 1], w)
    return np.concatenate([pos, quat, joints], axis=1)


def _foot_min_z(m, d):
    zs = []
    for name in FOOT_GEOMS:
        g = m.geom(name).id
        half = m.geom_size[g, 1]
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
        ends = d.geom_xpos[g][None] + np.array([[1.0], [-1.0]]) * half * axis[None]
        zs.append(ends[:, 2].min() - m.geom_size[g, 0])
    return min(zs)


def reference_qpos_qvel(m, raw, fps_out=50.0, fps_in=30.0):
    """raw rows (fps_in) -> qpos at fps_out (floor-aligned: the 5th percentile of the lowest foot point at z = 0) and
    qvel (central differences), float64; the first part of process_clip."""
    qpos = _resample(raw, fps_in, fps_out)
    d = mujoco.MjData(m)
    low = np.empty(len(qpos))
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        low[i] = _foot_min_z(m, d)
    qpos[:, 2] -= np.percentile(low, 5)
    dt = 1.0 / fps_out
    qvel = np.zeros((len(qpos), m.nv))
    for i in range(len(qpos)):
        a, b = max(i - 1, 0), min(i + 1, len(qpos) - 1)
        mujoco.mj_differentiatePos(m, qvel[i], (b - a) * dt, qpos[a], qpos[b])
    return qpos, qvel


def process_clip(m, raw, bodies, fps_out=50.0, fps_in=30.0):
    """raw rows (fps_in): root xyz, root quaternion (x, y, z, w), the joints -> the reference at fps_out: qpos
    (floor-aligned: the 5th percentile of the lowest foot point at z = 0), qvel (central differences), and the world
    poses and velocities of `bodies`."""
    qpos, qvel = reference_qpos_qvel(m, raw, fps_out, fps_in)
    d = mujoco.MjData(m)
    body_ids = [m.body(n).id for n in bodies]
    nb = len(body_ids)
    body_pos = np.empty((len(qpos), nb, 3))
    body_quat = np.empty((len(qpos), nb, 4))
    body_vel = np.empty((len(qpos), nb, 6))
    res = np.empty(6)
    for i in range(len(qpos)):
        d.qpos[:], d.qvel[:] = qpos[i], qvel[i]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        body_pos[i] = d.xpos[body_ids]
        body_quat[i] = d.xquat[body_ids]
        for k, b in enumerate(body_ids):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, res, 0)
            body_vel[i, k] = res  # [angular, linear], world frame, at the body origin
    return qpos, qvel, body_pos, body_quat, body_vel[..., 3:], body_vel[..., :3]


def load_lafan1(directory, names, model, bodies, fps_out=50.0):
    """The clips `names` of a LAFAN1 G1 directory as one MotionLibrary (processed with `model`, the scene of the
    unmodified Menagerie G1 whose geom order the CSVs follow); per-clip results are cached."""
    directory = Path(directory)
    tag = f"{fps_out:g}hz_" + hashlib.md5(",".join(bodies).encode()).hexdigest()[:8]
    cdir = cache_dir("tracking", "lafan1")
    parts, starts, last, source, offset = [], [], [], {}, 0
    for name in names:
        src = directory / f"{name}.csv"
        digest = sha256(src)
        source[name] = digest
        cache = cdir / f"{name}_{tag}_{digest[:12]}.npz"
        if cache.exists():
            with np.load(cache) as z:
                part = tuple(z[k] for k in FIELDS)
        else:
            part = process_clip(model, np.loadtxt(src, delimiter=","), bodies, fps_out)
            tmp = cache.with_name(cache.name + ".tmp")
            with open(tmp, "wb") as f:
                np.savez(f, **dict(zip(FIELDS, part)))
            os.replace(tmp, cache)
        parts.append(part)
        starts.append(offset)
        last.append(np.full(len(part[0]), offset + len(part[0]) - 1))
        offset += len(part[0])
    cat = lambda i: np.concatenate([p[i] for p in parts]).astype(np.float32)  # noqa: E731
    return MotionLibrary(qpos=cat(0), qvel=cat(1), body_pos=cat(2), body_quat=cat(3), body_lin_vel=cat(4),
                         body_ang_vel=cat(5), last=np.concatenate(last), names=list(names),
                         starts=np.asarray(starts), fps=fps_out, bodies=tuple(bodies), source=source)
