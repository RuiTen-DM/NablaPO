"""The joystick task (host side): the TaskEnv and its physics, the arm-term ramp, the evaluator and the policy
specification."""

import copy
import dataclasses

import jax.numpy as jnp
import numpy as np

from ... import __version__
from ..api import Built, SamplerSpace, Task, Term
from .. import robots
from ..g1 import dr as g1dr
from ..g1 import model as g1
from .config import JoystickConfig, JoystickReward
from .env import JoystickEnv

_RW = JoystickReward()


class JoystickTask(Task):
    name = "joystick"
    Config = JoystickConfig
    actor_family = "enc_dec"
    reward_terms = tuple(Term(f.name, weight=getattr(_RW, f.name), help=f.metadata["help"])
                         for f in dataclasses.fields(JoystickReward))
    termination_terms = (Term("height", help="|z_root - z_stand| > term_height"),
                         Term("tilt", help="|g_z + 1| > term_tilt"))
    dr_terms = g1dr.DR_TERMS

    def library(self):
        return None

    def make_env(self, lib=None, eval_mode=False, eval_cmds=None):
        """A JoystickEnv; eval_mode: every DR term off; eval_cmds: (n, 3) fixed commands."""
        cfg = self.cfg
        if eval_mode:
            cfg = dataclasses.replace(cfg, dr=g1dr.off(cfg.dr))
        return JoystickEnv(cfg, robots.scene_of(robots.get(cfg.robot)), eval_cmds)

    def eval_env(self, env):
        e = copy.copy(env)
        e.cfg = dataclasses.replace(env.cfg, dr=g1dr.off(env.cfg.dr))
        return e

    def attach_physics(self, env, sizes, train=True):
        cfg = self.cfg
        if cfg.physics == "engine":
            from ...physics import engine
            env.physics = engine.make(env.m, sizes, env.foot_pairs, env.torso_id, normal=cfg.engine_normal,
                                      clamp_kv=cfg.engine_clamp_kv, engine=cfg.engine)
            return {"backend": "engine", **engine.info(env.physics[sizes[0]])}
        from ...physics import warp_backend
        env.physics = warp_backend.make(env.m, sizes, env.foot_pairs, env.torso_id, train=train)
        return {"backend": "warp"}

    def build(self, ctx):
        env = self.make_env()
        sizes = tuple(sorted(set(ctx["batch_sizes"])))
        rec = self.attach_physics(env, sizes, train=True)
        space = SamplerSpace("library", 1, clip_starts=np.array([0]), clip_lengths=np.array([1]), bin_size=1,
                             valid=np.array([True]))
        remat = diag = None
        if self.cfg.physics == "engine":
            from ...physics import engine
            remat, diag = engine.remat_policy(), engine.diagnostics
        return Built(env=env, space=space, record={"physics": rec, "clips": 0, "frames": 1}, batch_sizes=sizes,
                     remat_policy=remat, diagnostics=diag)

    def ramp(self, it):
        """The arm-term scale at update `it` (terms.arm_ramp)."""
        a, b = self.cfg.terms.arm_ramp
        if b <= a:
            return 1.0
        return float(np.clip((it - a) / (b - a), 0.0, 1.0))

    def on_update(self, it, tables, outs):
        """The arm-term ramp scale as the table arm_ramp (updated when it changes)."""
        r = self.ramp(it)
        if getattr(self, "_ramp", None) == r:
            return {}, {}
        self._ramp = r
        return {"arm_ramp": jnp.float32(r)}, {"arm_ramp": r}

    def evaluator(self, protocol, ctx):
        from .evaluate import JoystickEvaluator
        return JoystickEvaluator(self, protocol, ctx["actor_spec"])

    def policy_spec(self, env):
        m = env.m
        c = self.cfg.commands
        return {
            "task": {"name": self.name, "version": 1},
            "robot": {"model": env.robot.model_id, "joint_names": g1.joint_names(m), "kp": np.asarray(env.kp).tolist(),
                      "kd": (-np.asarray(m.actuator_biasprm[:, 2])).tolist(), "effort_limit": env.effort.tolist(),
                      "default_pose": np.asarray(env.q0).tolist()},
            "control": {"dt": env.dt, "action_mode": "absolute", "action_origin": np.asarray(env.action_origin).tolist(),
                        "action_scale": np.asarray(env.action_scale).tolist(),
                        "control_range": [np.asarray(env.ctrl_lo).tolist(), np.asarray(env.ctrl_hi).tolist()]},
            "command": {"vx": list(c.vx), "vy": list(c.vy), "wz": list(c.wz), "scale": [1.0, 2.0, 1.0],
                        "clock": "phase += dt / T while the command is nonzero, 0 otherwise; T = 2 / cadence of "
                                 "nablapo.tasks.joystick.gait.targets with gait multipliers 1 and the tables of `gait`",
                        "gait": env.gait.spec()},
            "library_version": __version__,
        }
