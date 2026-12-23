"""The joint task (host side): a TrackingTask and a JoystickTask built from the [task] section, the JointEnv over their
TaskEnvs, both families' evaluators on the joint goal layout, and the per-update hooks of both."""

import copy
import dataclasses

from ..api import Built, SamplerSpace, Task, Term
from ..g1 import dr as g1dr
from ..g1 import model as g1
from ..joystick.task import JoystickTask
from ..tracking.task import TrackingTask
from .config import JointConfig, joystick_config, tracking_config
from .env import FamilyView, JointEnv


class JointTask(Task):
    name = "joint"
    Config = JointConfig
    actor_family = "enc_dec"
    reward_terms = tuple(dataclasses.replace(t, name=f"tracking/{t.name}") for t in TrackingTask.reward_terms) + \
        tuple(dataclasses.replace(t, name=f"joystick/{t.name}") for t in JoystickTask.reward_terms)
    termination_terms = (Term("height", help="tracking episodes: |z_root - z_ref| > term_height; joystick episodes: "
                                             "|z_root - z_stand| > term_height"),
                         Term("tilt", help="tracking episodes: |g_z - g_z,ref| > term_tilt; joystick episodes: "
                                           "|g_z + 1| > term_tilt"))
    dr_terms = g1dr.DR_TERMS

    def __init__(self, cfg):
        super().__init__(cfg)
        self.tracking = TrackingTask(tracking_config(cfg))
        self.joystick = JoystickTask(joystick_config(cfg))

    def bin_size(self):
        """Frames per reset-space bin (tracking.bin_seconds at the control rate)."""
        return max(1, int(round(self.cfg.tracking.bin_seconds / g1.DT)))

    def library(self):
        return self.tracking.library()

    def make_env(self, lib=None, eval_mode=False):
        """A JointEnv over the families' TaskEnvs; eval_mode: every DR term and noise off."""
        tr = self.tracking.make_env(lib if lib is not None else self.library(), eval_mode=eval_mode)
        js = self.joystick.make_env(eval_mode=eval_mode)
        t = self.cfg.tracking
        return JointEnv(tr, js, self.cfg.joystick_share, self.bin_size(), t.ctrl_dr, t.push_scale)

    def eval_env(self, env):
        """The training env with every DR term and noise off and tracking episodes only (probe rollouts start at clip
        frames)."""
        e = copy.copy(env)
        e.tr, e.js, e.share = self.tracking.eval_env(env.tr), self.joystick.eval_env(env.js), 0.0
        return e

    def attach_physics(self, env, sizes, train=True):
        rec = self.joystick.attach_physics(env.js, sizes, train)
        env.physics = env.js.physics
        return rec

    def build(self, ctx):
        lib = self.library()
        env = self.make_env(lib)
        sizes = tuple(sorted(set(ctx["batch_sizes"])))
        rec = self.attach_physics(env, sizes, train=True)
        tr = env.tr
        space = SamplerSpace("library", env.n_space, clip_starts=tr.starts, clip_lengths=tr.lengths,
                             bin_size=self.bin_size(), valid=env.valid)
        record = {"physics": rec, "clips": len(lib.names), "frames": tr.n_frames, "data_sha256": lib.source,
                  "joystick_share": self.cfg.joystick_share}
        remat = diag = None
        if self.cfg.physics == "engine":
            from ...physics import engine
            remat, diag = engine.remat_policy(), engine.diagnostics
        return Built(env=env, space=space, record=record, batch_sizes=sizes, remat_policy=remat, diagnostics=diag)

    def on_update(self, it, tables, outs):
        """Both families' Task.on_update (the joystick family's arm-term ramp)."""
        upd, rec = {}, {}
        for t in (self.tracking, self.joystick):
            u, r = t.on_update(it, tables, outs)
            upd.update(u or {})
            rec.update(r or {})
        return upd, rec

    def evaluator(self, protocol, ctx):
        """The evaluator of the protocol's family (tracking or joystick) on episodes of that type, the actor seeing the
        joint goal."""
        fam = protocol["family"]
        if fam == "tracking":
            from ..tracking.evaluate import TrackingEvaluator
            from ..joystick.env import GOAL_DIM
            return TrackingEvaluator(self.tracking, protocol, ctx["actor_spec"], ctx.get("lib"),
                                     wrap=lambda e: FamilyView(e, "tracking", GOAL_DIM))
        if fam == "joystick":
            from ..joystick.evaluate import JoystickEvaluator
            from ..tracking.env import FUTURE, GOAL_ANCHOR
            nu = {"g1": 29, "r1": 24}[self.cfg.robot]
            g_tracking = FUTURE * (2 * nu + 10) + (GOAL_ANCHOR.stop - GOAL_ANCHOR.start)
            return JoystickEvaluator(self.joystick, protocol, ctx["actor_spec"],
                                     wrap=lambda e: FamilyView(e, "joystick", g_tracking))
        raise ValueError(f"joint task: no evaluator for protocol family {fam!r} (tracking or joystick)")

    def policy_spec(self, env):
        s = self.joystick.policy_spec(env.js)
        s["task"] = {"name": self.name, "version": 1}
        s["control"]["action_mode"] = "absolute"
        s["control"]["tracking_action_mode"] = "residual" if self.cfg.tracking.residual_action else "absolute"
        return s
