"""JointConfig: the [task] section of the joint family (joystick and motion-tracking episodes for one policy)."""

import dataclasses
from dataclasses import dataclass

from ...config.schema import group, opt
from ..g1.dr import G1DR
from ..joystick.config import JoystickCommands, JoystickConfig, JoystickReward, JoystickTerms
from ..tracking.config import ROBOTS, RewardWeights, TrackingConfig, TrackingDR


@dataclass(frozen=True)
class JointTracking:
    """The tracking episodes: the tracking family's motion data, action convention and reward weights."""
    dataset: str = opt("lafan1", "motion dataset", choices=("lafan1",), bitwise=True)
    data_dir: str = opt("", "directory of the dataset's source files (empty: $LAFAN1_G1_DIR)")
    clips: tuple[str, ...] = opt(("all",), "clip names, or all (every clip of the directory, sorted)", bitwise=True)
    residual_action: bool = opt(False, "tracking episodes: joint setpoints = the next reference frame's joint angles + "
                                       "scale x action (instead of the default pose + scale x action); joystick "
                                       "episodes always use the default pose", bitwise=True)
    ref_vel_point: str = opt("com", "point of the reference bodies' linear velocity in the tracking reward: com or "
                                    "origin (see the tracking family)", choices=("com", "origin"), bitwise=True)
    bin_seconds: float = opt(1.0, "length of the reset-space bins of the reset sampler (s)", min=0.02, bitwise=True)
    ctrl_dr: bool = opt(False, "tracking episodes also apply the switched-on kp_scale and action_delay terms of "
                               "[task.dr] (the setpoint of the previous step in delayed episodes, then q + k (u - q)); "
                               "the critic sees the sample", bitwise=True)
    push_scale: float = opt(0.0, "> 0: tracking episodes are pushed as well (task.dr.push on), with push_vel and "
                                 "push_yaw times this", min=0.0, bitwise=True)
    reward: RewardWeights = group(RewardWeights, "tracking reward weights (the tracking family's terms)")


@dataclass(frozen=True)
class JointJoystick:
    """The joystick episodes: the joystick family's commands, reward-term parameters and reward weights."""
    qvel_limit: float = opt(0.0, "joystick episodes: > 0 also terminate when any generalized velocity exceeds this in "
                                 "magnitude (rad/s, m/s); 0: off", min=0.0, bitwise=True)
    commands: JoystickCommands = group(JoystickCommands, "velocity commands")
    terms: JoystickTerms = group(JoystickTerms, "reward-term parameters")
    reward: JoystickReward = group(JoystickReward, "joystick reward weights (the joystick family's terms)")


@dataclass(frozen=True)
class JointConfig:
    family: str = opt("joint", "task family", choices=("joint",))
    robot: str = opt("g1", "the robot: g1 (Unitree G1, 29 joints) or r1 (Unitree R1, 24 joints; motions from "
                           "scripts/retarget_r1.py)", choices=ROBOTS, bitwise=True)
    joystick_share: float = opt(0.5, "probability that a reset starts a joystick episode (standing start, sampled "
                                     "commands); otherwise a tracking episode starts at the reset sampler's clip "
                                     "frame", min=0.0, max=1.0, bitwise=True)
    physics: str = opt("engine", "simulator backend of training: engine = NablaEngine, warp = the patched MuJoCo Warp",
                       choices=("engine", "warp"), bitwise=True)
    solver_iterations: int = opt(10, "Newton iterations of the physics solver", min=1, bitwise=True)
    engine: str = opt("forest", "NablaEngine's engine for the G1: forest or tree", choices=("forest", "tree"),
                      bitwise=True)
    engine_normal: int = opt(3, "engine: derivative rule of the self-contact normal (see the tracking family)",
                             choices=(0, 1, 2, 3), bitwise=True)
    engine_clamp_kv: int = opt(0, "engine: actuator-damping rule of force-clamped actuators in the backward",
                               choices=(0, 1), bitwise=True)
    term_height: float = opt(0.25, "termination: root height error above this (m): against the reference frame in "
                                   "tracking episodes, the standing height in joystick episodes", min=0.0,
                             bitwise=True)
    term_tilt: float = opt(0.8, "termination: pelvis gravity-z error above this: against the reference frame in "
                                "tracking episodes, upright in joystick episodes", min=0.0, bitwise=True)
    tracking: JointTracking = group(JointTracking, "tracking episodes")
    joystick: JointJoystick = group(JointJoystick, "joystick episodes")
    dr: G1DR = group(G1DR, "domain randomisation (the generic G1 terms); tracking episodes apply the terms of the "
                           "tracking family's step (friction, encoder bias, CoM offset, observation and reset noise), "
                           "joystick episodes all of them")


def _shared(cfg):
    return {k: getattr(cfg, k) for k in ("robot", "physics", "solver_iterations", "engine", "engine_normal", "engine_clamp_kv",
                                         "term_height", "term_tilt")}


def tracking_config(cfg):
    """The TrackingConfig of the tracking episodes: the shared physics and termination settings, the [task.tracking]
    options and the tracking family's DR terms of [task.dr]."""
    t, d = cfg.tracking, cfg.dr
    dr = TrackingDR(**{f.name: getattr(d, f.name) for f in dataclasses.fields(TrackingDR)})
    return TrackingConfig(dataset=t.dataset, data_dir=t.data_dir, clips=t.clips, residual_action=t.residual_action,
                          ref_vel_point=t.ref_vel_point, bin_seconds=t.bin_seconds, reward=t.reward, dr=dr,
                          **_shared(cfg))


def joystick_config(cfg):
    """The JoystickConfig of the joystick episodes: the shared physics and termination settings, the [task.joystick]
    options and [task.dr]."""
    j = cfg.joystick
    return JoystickConfig(qvel_limit=j.qvel_limit, commands=j.commands, terms=j.terms, reward=j.reward, dr=cfg.dr,
                          **_shared(cfg))
