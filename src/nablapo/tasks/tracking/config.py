"""TrackingConfig: the [task] section of the tracking family."""

from dataclasses import dataclass

from ...config.schema import group, opt

ONOFF = ("on", "off")
ROBOTS = ("g1", "r1")


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the tracking reward terms (each term is multiplied by the control timestep 0.02 s). The defaults are
    the task's published definition (BeyondMimic's tracking terms over 14 bodies, anchor torso_link)."""
    body_pos: float = opt(1.0, "exp(-mean body position error^2 / 0.3^2), bodies re-anchored to the robot anchor in "
                               "xy and yaw", bitwise=True)
    body_ori: float = opt(1.0, "exp(-mean body orientation angle^2 / 0.4^2)", bitwise=True)
    body_lin_vel: float = opt(1.0, "exp(-mean body linear velocity error^2 / 1.0^2)", bitwise=True)
    body_ang_vel: float = opt(1.0, "exp(-mean body angular velocity error^2 / 3.14^2)", bitwise=True)
    root_pos: float = opt(0.5, "exp(-anchor position error^2 / 0.3^2)", bitwise=True)
    root_ori: float = opt(0.5, "exp(-anchor orientation angle^2 / 0.4^2)", bitwise=True)
    action_rate: float = opt(-0.1, "sum of squared action changes (see action_rate_space)", bitwise=True)
    joint_limit: float = opt(-2.0, "sum of joint-angle excursions beyond 90% of the joint range (rad)", bitwise=True)


@dataclass(frozen=True)
class TrackingDR:
    """Domain randomisation, per episode; every term is off unless a config turns it on."""
    friction: str = opt("off", "tangential friction of the foot-floor contact pairs drawn from friction_range (off: "
                               "1.0)", choices=ONOFF, bitwise=True)
    friction_range: tuple[float, ...] = opt((0.3, 1.2), "uniform range of the foot-floor friction", bitwise=True)
    enc_bias: str = opt("off", "constant joint-encoder bias added to the observed joint angles", choices=ONOFF,
                        bitwise=True)
    enc_bias_range: tuple[float, ...] = opt((-0.01, 0.01), "uniform range of the encoder bias (rad)", bitwise=True)
    com: str = opt("off", "offset of the torso centre of mass", choices=ONOFF, bitwise=True)
    com_range: tuple[float, ...] = opt((0.025, 0.05, 0.05), "half-widths of the uniform torso CoM offset in x, y, z "
                                                            "(m)", bitwise=True)
    obs_noise: str = opt("off", "uniform noise on the proprioception (joint angles 0.01 rad, joint velocities 0.5 "
                                "rad/s, angular velocity 0.2 rad/s, gravity 0.05) and the goal's anchor orientation "
                                "(0.05)", choices=ONOFF, bitwise=True)
    reset_noise: str = opt("off", "uniform perturbation of the reset state (root position 0.05/0.05/0.01 m, roll/"
                                  "pitch/yaw 0.1/0.1/0.2 rad, root velocity, joint angles 0.1 rad)", choices=ONOFF,
                           bitwise=True)


@dataclass(frozen=True)
class TrackingConfig:
    family: str = opt("tracking", "task family", choices=("tracking",))
    robot: str = opt("g1", "the robot: g1 (Unitree G1, 29 joints) or r1 (Unitree R1, 24 joints; motions from "
                           "scripts/retarget_r1.py)", choices=ROBOTS, bitwise=True)
    dataset: str = opt("lafan1", "motion dataset: lafan1 (the G1 retargets of LAFAN1, 40 clips) or bones_seed (the "
                                 "G1 retargets of BONES-SEED converted by scripts/download_bones_seed.sh: SuperMimic's "
                                 "filtered training set, 129,418 clips at raw root height; needs library = compact)",
                       choices=("lafan1", "bones_seed"), bitwise=True)
    data_dir: str = opt("", "directory of the dataset's files (empty: $LAFAN1_G1_DIR for lafan1, $BONES_SEED_DIR for "
                            "bones_seed)")
    clips: tuple[str, ...] = opt(("all",), "clip names, or all (every clip of the dataset: lafan1 sorted by name, "
                                           "bones_seed in the converted library's order)", bitwise=True)
    library: str = opt("full", "reference library on the device: full = per-frame tables of every quantity the env "
                               "reads (~1.3 KB per frame); compact = only qpos, qvel and the clip ends (288 B per "
                               "frame), the goal features and the anchor pose computed per env and the tracked bodies' "
                               "states per batch (the same MDP up to float32 rounding; required by bones_seed)",
                       choices=("full", "compact"), bitwise=True)
    ref_kinematics: str = opt("auto", "compact library: kinematics of the tracked bodies' reference states: engine = "
                                      "NablaEngine's batched kinematics (CUDA), mjx = MJX (slower), auto = engine where "
                                      "NablaEngine is installed and a GPU is present, else mjx",
                              choices=("auto", "engine", "mjx"))
    physics: str = opt("engine", "simulator backend of training: engine = NablaEngine, warp = the patched MuJoCo Warp",
                       choices=("engine", "warp"), bitwise=True)
    solver_iterations: int = opt(10, "Newton iterations of the physics solver", min=1, bitwise=True)
    engine: str = opt("forest", "NablaEngine's engine for the G1: forest (the default since NablaEngine 1.0) or tree "
                                "(the engine of the published runs)", choices=("forest", "tree"), bitwise=True)
    engine_normal: int = opt(3, "engine: derivative rule of the self-contact normal (3: held constant where the "
                                "distance is below 1 mm, and near-parallel capsules keep their segment parameters)",
                             choices=(0, 1, 2, 3), bitwise=True)
    engine_clamp_kv: int = opt(0, "engine: actuator-damping rule of force-clamped actuators in the backward",
                               choices=(0, 1), bitwise=True)
    warp_adj_normal: int = opt(0, "warp: derivative of the sphere / capsule self-contact normal in the backward: 0 "
                                  "exact, 1 constant, 2 regularised, 3 constant below 1 mm", choices=(0, 1, 2, 3),
                               bitwise=True)
    warp_adj_parallel: int = opt(0, "warp: near-parallel capsule pairs keep their segment parameters in the backward",
                                 choices=(0, 1), bitwise=True)
    warp_ift_solve: int = opt(0, "warp: IFT solve variant of patch 0004 (1: scaled right-hand side, 2: no augmented "
                                 "border)", choices=(0, 1, 2), bitwise=True)
    residual_action: bool = opt(False, "joint setpoints = the next reference frame's joint angles + scale x action "
                                       "(instead of the default pose + scale x action)", bitwise=True)
    action_rate_space: str = opt("setpoint", "the action-rate term on the commanded setpoints over the action scale "
                                             "(the same reward for absolute and residual actions) or on the raw policy "
                                             "outputs", choices=("setpoint", "raw"), bitwise=True)
    anchor_to_decoder: bool = opt(False, "the 6-d anchor orientation at the end of the goal goes to the decoder; the "
                                         "goal encoder sees only the future reference frames", bitwise=True)
    obs_applied_action: bool = opt(False, "the previous-action observation (actor history and critic) is the action as "
                                          "applied (clipped to the setpoint range, in action units) instead of the raw "
                                          "policy output; the reward's action-rate term is unchanged", bitwise=True)
    ref_vel_point: str = opt("com", "point of the reference bodies' linear velocity in the reward: com = each body's "
                                    "centre of mass (the library's tables) against the robot's body-origin velocity; "
                                    "origin = the body origin on both sides (computed from the reference states on the "
                                    "robot model)", choices=("com", "origin"), bitwise=True)
    term_height: float = opt(0.25, "termination: |z_root - z_ref| above this (m)", min=0.0, bitwise=True)
    term_tilt: float = opt(0.8, "termination: |g_z - g_z,ref| of the pelvis above this", min=0.0, bitwise=True)
    bin_seconds: float = opt(1.0, "length of the reset-space bins of the reset sampler (s)", min=0.02, bitwise=True)
    reward: RewardWeights = group(RewardWeights, "reward weights")
    dr: TrackingDR = group(TrackingDR, "domain randomisation")
