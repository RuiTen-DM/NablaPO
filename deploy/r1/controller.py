"""The R1 controller: the exported joint policy (velocity commands and motion tracking) behind a small state machine.
NumPy only; the simulator (sim2sim.py) and the robot (robot.py) run this same file.

Modes: damp -> stand (PD ramp to the standing pose) -> walk (joystick goal; a zero command stands) <-> dance (tracking
goal along a performance file of make_performance.py; returns to walk at its end). Any safety violation -> damp,
which only a new request for `stand` leaves.

One call of step() per 20 ms control period:
    cmd = ctl.step(RobotState(q, dq, quat, gyro))    # joints in policy order; quat (w, x, y, z), gyro: pelvis IMU
    motors: tau = cmd.kp (cmd.q - q) - cmd.kd dq
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nablapo.policy import load  # noqa: E402  (NumPy only)

DT, HIST, FUTURE = 0.02, 10, 10
SCALE_DQ, SCALE_W = 0.2, 0.5
CMD_SCALE = np.array([1.0, 2.0, 1.0])
# nablapo.tasks.joystick.gait (checked against it by tests/test_r1_deploy.py), for policies exported before their spec had it
GAIT = {"yaw_v": 0.25, "cadence": [[0.05, 0.25, 0.35, 0.72, 1.1], [1.95, 1.95, 1.8, 1.75, 2.05], [1.3, 2.6]],
        "lift": [[0.05, 0.15, 0.25, 0.35, 0.5], [0.025, 0.03, 0.06, 0.085, 0.10], [0.025, 0.15]],
        "double_support": [[0.1, 0.3, 0.5, 0.8], [0.22, 0.18, 0.12, 0.05], [0.02, 0.4]],
        "norm": [[1.9, 0.3], [0.07, 0.03], [0.15, 0.1]]}


@dataclass
class RobotState:
    q: np.ndarray      # (24,) joint angles, policy order
    dq: np.ndarray     # (24,)
    quat: np.ndarray   # (4,) pelvis orientation (w, x, y, z)
    gyro: np.ndarray   # (3,) pelvis angular velocity, body frame


@dataclass
class Command:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


def quat_mul(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X,
                     w * Z + x * Y - y * X + z * W])


def quat_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def gait_targets(cmd, gait=GAIT):
    """(cadence steps/s, lift m, double-support share) of a velocity command."""
    v = np.hypot(cmd[0], cmd[1]) + gait["yaw_v"] * abs(cmd[2])
    return tuple(np.clip(np.interp(v, x, y), *lim) for x, y, lim in (gait[k] for k in ("cadence", "lift", "double_support")))


class Controller:
    # safety limits
    MAX_TILT = 0.7           # walk: 1 + g_z of the pelvis (1 - cos of the tilt; 0.7: 73 deg)
    MAX_TILT_ERR = 0.6       # dance: |g_z - g_z,ref| (training terminates at 0.8)
    MAX_DQ = 35.0            # rad/s
    TAU_SHARE = 0.95         # setpoints are pulled in so that |tau| stays below this share of the effort limit
    ACC = np.array([1.0, 0.8, 2.0])  # slew limit of the velocity command (per s)

    def __init__(self, policy_dir, vmax=(0.6, 0.3, 0.8)):
        self.pol = load(policy_dir)
        s = self.pol.spec
        r = s["robot"]
        self.gait = s.get("command", {}).get("gait", GAIT)
        self.joints = r["joint_names"]
        self.nu = len(self.joints)
        self.kp, self.kd = np.asarray(r["kp"], float), np.asarray(r["kd"], float)
        self.effort, self.q0 = np.asarray(r["effort_limit"], float), np.asarray(r["default_pose"], float)
        self.scale = np.asarray(s["control"]["action_scale"], float)
        self.lo, self.hi = (np.asarray(x, float) for x in s["control"]["control_range"])
        assert s["control"].get("tracking_action_mode") == "residual"
        self.roll_i, self.yaw_i = self.joints.index("waist_roll_joint"), self.joints.index("waist_yaw_joint")
        self.g_track = FUTURE * (2 * self.nu + 10) + 6
        assert self.pol.goal_dim == self.g_track + 9 and self.pol.hist_dim == HIST * (3 * self.nu + 6)
        self.vmax = np.asarray(vmax, float)
        self.mode, self.fault, self.t = "damp", "", 0
        self.target_cmd = np.zeros(3)
        self.perf = None

    # ------------------------------------------------------------------ requests
    def stand(self, ramp_s=3.0):
        """PD ramp from the current pose to the standing pose (robot hanging or held)."""
        self.fault, self._enter = "", ("stand", max(1, int(ramp_s / DT)))

    def walk(self):
        """The policy with a velocity command; from stand (ramp finished) or dance."""
        if self.mode == "stand" and self.t < self._ramp:
            return False
        if self.mode in ("stand", "dance"):
            self._enter = ("walk", None)
            return True
        return self.mode == "walk"

    def command(self, vx, vy, wz):
        self.target_cmd = np.clip([vx, vy, wz], -self.vmax, self.vmax)

    def dance(self, perf):
        """Start a performance (dict or npz path); only from walk at a zero command."""
        if self.mode != "walk" or np.abs(self.cmd).sum() > 1e-6:
            return False
        if not isinstance(perf, dict):
            with np.load(perf) as z:
                perf = {k: z[k] for k in z.files}
        self._enter = ("dance", perf)
        return True

    def damp(self, why="requested"):
        self.mode, self.fault = "damp", why
        self._enter = None

    _enter = None

    # ------------------------------------------------------------------ observation
    def _proprio(self, s, prev):
        g = quat_mat(s.quat).T @ np.array([0.0, 0.0, -1.0])
        return np.concatenate([s.q - self.q0, s.dq * SCALE_DQ, s.gyro * SCALE_W, g, prev])

    def _start(self, s, mode, arg):
        """Enter a mode. The policy modes start as a training episode does: action 0, the history one repeated row."""
        self.mode, self.t = mode, 0
        self.prev = np.zeros(self.nu)
        self.hist = np.tile(self._proprio(s, self.prev), (HIST, 1))
        self.cmd, self.phase, self.target_cmd = np.zeros(3), 0.0, np.zeros(3)
        if mode == "stand":
            self._ramp, self._from = arg, s.q.copy()
        if mode == "dance":
            self.perf = arg
            self._dyaw = yaw_quat(yaw_of(s.quat) - yaw_of(arg["root_quat"][0]))

    def _goal(self, s):
        g = np.zeros(self.pol.goal_dim, np.float32)
        if self.mode == "walk":
            on = float(np.abs(self.cmd).sum() > 1e-6)
            a = 2 * np.pi * self.phase
            t = gait_targets(self.cmd, self.gait)
            g[self.g_track:self.g_track + 3] = self.cmd * CMD_SCALE
            g[self.g_track + 3:self.g_track + 5] = on * np.sin(a), on * np.cos(a)
            g[self.g_track + 5:self.g_track + 8] = [on * (x - c) / k for x, (c, k) in zip(t, self.gait["norm"])]
            g[-1] = 1.0
            return g
        p, n = self.perf, len(self.perf["feat"])
        g[:self.g_track - 6] = p["feat"][np.minimum(self.t + np.arange(FUTURE), n - 1)].reshape(-1)
        half = 0.5 * s.q[[self.roll_i, self.yaw_i]]
        torso = quat_mul(quat_mul(s.quat, [np.cos(half[0]), np.sin(half[0]), 0, 0]), yaw_quat(2 * half[1]))
        R = quat_mat(torso).T @ quat_mat(quat_mul(self._dyaw, p["torso_quat"][min(self.t, n - 1)]))
        g[self.g_track - 6:self.g_track] = np.concatenate([R[:, 0], R[:, 1]])
        return g

    # ------------------------------------------------------------------ one control period
    def step(self, s):
        if not (np.isfinite(s.q).all() and np.isfinite(s.dq).all() and np.isfinite(s.quat).all()
                and abs(np.linalg.norm(s.quat) - 1) < 0.05):
            self.damp("bad sensor data")
        if self._enter is not None:
            (mode, arg), self._enter = self._enter, None
            self._start(s, mode, arg)
        gz = -quat_mat(s.quat)[2, 2]
        if self.mode in ("walk", "dance"):
            if self.t > 0:  # the row of the state the last action led to
                self.hist = np.concatenate([self.hist[1:], self._proprio(s, self.prev)[None]])
            if np.abs(s.dq).max() > self.MAX_DQ:
                self.damp(f"joint speed {np.abs(s.dq).max():.0f} rad/s")
        if self.mode == "walk" and gz + 1 > self.MAX_TILT:
            self.damp(f"tilt {np.degrees(np.arccos(-gz)):.0f} deg")
        if self.mode == "dance":
            ref = -quat_mat(self.perf["root_quat"][min(self.t, len(self.perf["feat"]) - 1)])[2, 2]
            if abs(gz - ref) > self.MAX_TILT_ERR:
                self.damp(f"tilt error {abs(gz - ref):.2f}")
        if self.mode == "damp":
            return Command(s.q.copy(), np.zeros(self.nu), np.full(self.nu, 3.0))
        if self.mode == "stand":
            a = min(self.t / self._ramp, 1.0)
            self.t += 1
            return self._limit(s, self._from + (3 * a * a - 2 * a ** 3) * (self.q0 - self._from))
        act = self.pol.act(self.hist.reshape(-1).astype(np.float32), self._goal(s)).astype(float)
        base = self.q0
        if self.mode == "dance":
            n = len(self.perf["feat"])
            base = self.perf["q"][min(self.t + 1, n - 1)]
        out = self._limit(s, np.clip(base + self.scale * act, self.lo, self.hi))
        self.prev = act
        self.t += 1
        if self.mode == "walk":
            step = self.ACC * DT
            self.cmd = self.cmd + np.clip(self.target_cmd - self.cmd, -step, step)
            self.cmd[np.abs(self.cmd) < 1e-3] = 0.0
            on = np.abs(self.cmd).sum() > 1e-6
            self.phase = (self.phase + DT * gait_targets(self.cmd, self.gait)[0] / 2.0) % 1.0 if on else 0.0
        elif self.t >= len(self.perf["feat"]) - 1:
            self._enter = ("walk", None)
        return out

    def _limit(self, s, q):
        """The setpoint pulled in to the torque limit at the measured state."""
        tau = np.clip(self.kp * (q - s.q) - self.kd * s.dq, -self.TAU_SHARE * self.effort, self.TAU_SHARE * self.effort)
        return Command(s.q + (tau + self.kd * s.dq) / self.kp, self.kp, self.kd)
