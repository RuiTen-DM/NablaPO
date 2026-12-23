"""The joystick task's gait clock and its tables.

The gait speed of a command c = (vx, vy, wz) is |c_xy| + 0.25 |wz|. Cadence (steps/s) and double-support share are
interpolated from step-level statistics of human walking against gait speed, the swing lift target (ankle height
above standing) from a low-lift table; a command segment may scale the three by gait multipliers. The clock's stride
period is T = 2 / cadence and the stance share beta = (1 + double support) / 2; the phase advances by dt / T while the
command is nonzero and is 0 otherwise; the left foot is in stance for phase p in [0, beta), the right foot half a
stride later. JoystickCommands.cadence and .lift replace the cadence and lift values of the tables (tables()).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

CAD_V = np.array([0.05, 0.25, 0.35, 0.72, 1.1], np.float32)
CAD = np.array([1.95, 1.95, 1.8, 1.75, 2.05], np.float32)        # steps / s
DBL_V = np.array([0.1, 0.3, 0.5, 0.8], np.float32)
DBL = np.array([0.22, 0.18, 0.12, 0.05], np.float32)             # double-support share
LIFT_V = np.array([0.05, 0.15, 0.25, 0.35, 0.5], np.float32)
LIFT = np.array([0.025, 0.03, 0.06, 0.085, 0.10], np.float32)    # swing ankle height target above standing (m)
CAD_LIM, LIFT_LIM, DBL_LIM = (1.3, 2.6), (0.025, 0.15), (0.02, 0.4)
YAW_V = 0.25            # a yaw rate of 1 rad/s counts as 0.25 m/s of gait speed
KAPPA = 0.03            # smoothing of the stance indicator (phase units)
NORM = ((1.9, 0.3), (0.07, 0.03), (0.15, 0.1))   # (centre, scale) of cadence, lift, double support in the goal



class Tables(NamedTuple):
    """The tables of one task: cadence and lift at the speeds CAD_V and LIFT_V, the cadence limits and NORM."""
    cad: np.ndarray = CAD
    lift: np.ndarray = LIFT
    cad_lim: tuple = CAD_LIM
    norm: tuple = NORM

    def spec(self):
        """The tables as plain lists, for the policy specification (the deployment controller reads them)."""
        f = lambda x: np.asarray(x, float).round(6).tolist()  # noqa: E731
        return {"yaw_v": YAW_V, "cadence": [f(CAD_V), f(self.cad), f(self.cad_lim)],
                "lift": [f(LIFT_V), f(self.lift), f(LIFT_LIM)], "double_support": [f(DBL_V), f(DBL), f(DBL_LIM)],
                "norm": [f(x) for x in self.norm]}


DEFAULT = Tables()


def tables(cadence=(), lift=()):
    """Tables with the given cadence and lift values (empty: the default table). A given cadence table is centred in
    the goal at its mean, and its limits are 0.7 x its smallest and 1.4 x its largest value (at least 1.3 steps/s)."""
    t = DEFAULT
    if cadence:
        c = np.asarray(cadence, np.float32)
        assert c.shape == CAD.shape, f"commands.cadence: {len(CAD)} values, at the gait speeds {CAD_V.tolist()}"
        t = t._replace(cad=c, cad_lim=(max(1.3, 0.7 * float(c.min())), 1.4 * float(c.max())),
                       norm=((float(c.mean()), NORM[0][1]),) + NORM[1:])
    if lift:
        x = np.asarray(lift, np.float32)
        assert x.shape == LIFT.shape, f"commands.lift: {len(LIFT)} values, at the gait speeds {LIFT_V.tolist()}"
        t = t._replace(lift=x)
    return t


def gait_speed(cmd):
    return jnp.linalg.norm(cmd[..., :2], axis=-1) + YAW_V * jnp.abs(cmd[..., 2])


def targets(cmd, mult, tab=DEFAULT):
    """(cadence [steps/s], lift target [m], double-support share) of a command and gait multipliers (3,)."""
    v = gait_speed(cmd)
    cad = jnp.clip(jnp.interp(v, CAD_V, tab.cad) * mult[0], *tab.cad_lim)
    lift = jnp.clip(jnp.interp(v, LIFT_V, tab.lift) * mult[1], *LIFT_LIM)
    dbl = jnp.clip(jnp.interp(v, DBL_V, DBL) * mult[2], *DBL_LIM)
    return cad, lift, dbl


def schedule(cmd, mult, tab=DEFAULT):
    """(stride period T [s], stance share beta)."""
    cad, _, dbl = targets(cmd, mult, tab)
    return 2.0 / cad, 0.5 * (1.0 + dbl)


def stance(phase, beta):
    """(2,) smoothed stance indicator of the left and right foot."""
    p = jnp.mod(phase + jnp.array([0.0, 0.5]), 1.0)
    c = 0.5 * beta
    d = jnp.abs(p - c)
    d = jnp.minimum(d, 1.0 - d)
    return jax.nn.sigmoid((c - d) / KAPPA)


def swing_progress(phase, beta):
    """(2,) progress through the swing in [0, 1] of the left and right foot (0 in stance)."""
    p = jnp.mod(phase + jnp.array([0.0, 0.5]), 1.0)
    return jnp.clip((p - beta) / (1.0 - beta), 0.0, 1.0)
