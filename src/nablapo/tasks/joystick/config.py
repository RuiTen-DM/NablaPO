"""JoystickConfig: the [task] section of the joystick family."""

from dataclasses import dataclass

from ...config.schema import group, opt
from ..g1.dr import G1DR
from ..tracking.config import ROBOTS


@dataclass(frozen=True)
class JoystickReward:
    """Weights of the joystick reward terms (each term is multiplied by the control timestep 0.02 s). Every weight
    defaults to 0 (term off); a config sets the weights it uses. Kernel widths and thresholds are the fields of
    JoystickTerms."""
    v_lin: float = opt(0.0, "exp(-|c_xy - v_xy|^2 / 0.25^2): planar pelvis velocity (heading frame) against the command",
                       bitwise=True)
    v_lin_fine: float = opt(0.0, "exp(-|c_xy - v|^2 / s_v^2), s_v = min(0.03 + 0.25 |c_xy|, 0.08); v = the velocity averaged over "
                                 "the last stride period on steady rows (JoystickTerms.steady_strides), else the instantaneous one",
                            bitwise=True)
    v_yaw: float = opt(0.0, "exp(-(c_wz - w_z)^2 / s^2): yaw rate (world z) against the command, s = yaw_sigma walking, 0.3 at "
                             "zero command", bitwise=True)
    v_yaw_fine: float = opt(0.0, "exp(-(c_wz - w_z)^2 / s_w^2), s_w = min(a + b |c_wz|, c) walking, (a, b, c) = yaw_fine_sigma; "
                                  "0.05 at zero command", bitwise=True)
    v_upright: float = opt(0.0, "exp(-|g_xy|^2 / 0.15^2), g = gravity in the torso frame", bitwise=True)
    v_height: float = opt(0.0, "exp(-(z - z_stand)^2 / 0.08^2): pelvis height against the standing pose", bitwise=True)
    v_pose_upper: float = opt(0.0, "exp(-mean_upper (q - q0)^2 / 0.25^2) over the waist and arm joints (rows given by "
                                   "JoystickTerms.pose_upper_rows)", bitwise=True)
    v_pose_leg: float = opt(0.0, "exp(-mean_leg (q - q0)^2 / s^2) over the leg joints, s = 0.15 at zero command, 0.5 "
                                 "walking", bitwise=True)
    v_pose_walk: float = opt(0.0, "walking rows: exp(-mean_j ((q_j - q0_j) / s_j)^2) over every joint, s = pose_walk_std",
                             bitwise=True)
    v_upright_pelvis: float = opt(0.0, "walking rows: exp(-|g_xy|^2 / upright_pelvis_sigma^2), g = gravity in the pelvis "
                                       "frame (v_upright reads the torso, which the waist can keep upright over a rocking "
                                       "pelvis)", bitwise=True)
    v_slip: float = opt(0.0, "sum_feet contact x |v_foot,xy|^2 (contact: the sole within swing_low of the floor)",
                        bitwise=True)
    v_clear: float = opt(0.0, "walking rows: m sum_feet relu(h* - z_foot)^2 |v_foot,xy|, h* = the gait's lift target, "
                              "m = clip(|c_xy| / 0.3 + |c_wz| / 0.6, 0, 1)", bitwise=True)
    v_flight: float = opt(0.0, "prod_feet (1 - contact): both feet off the floor", bitwise=True)
    v_impact: float = opt(0.0, "sum_feet sigmoid((0.04 - z_foot) / 0.01) relu(-v_foot,z)^2: downward foot speed near the "
                               "floor", bitwise=True)
    v_gait: float = opt(0.0, "walking rows: mean_feet (s c + (1 - s)(1 - c)), s the gait clock's stance indicator, c the "
                             "contact", bitwise=True)
    v_swing_h: float = opt(0.0, "walking rows: mean_feet (1 - s) exp(-(z_foot - h* sin(pi p))^2 / 0.02^2), p the swing "
                                "progress", bitwise=True)
    v_sep: float = opt(0.0, "relu(sep_min - d_y)^2, d_y the lateral spacing of the ankles (heading frame, left - right)",
                       bitwise=True)
    v_arm_body: float = opt(0.0, "sum_pairs clip((m - d) / m, 0, 2)^2, d the surface distance of arm capsules (elbow, "
                                  "wrist, hand) to pelvis, hip and thigh capsules, m = arm_body_margin", bitwise=True)
    v_arm_env: float = opt(0.0, "sum_hands (relu(y_out - arm_env_ymax) / arm_env_scale)^2, y_out the outward lateral "
                                "hand offset from the pelvis (heading frame)", bitwise=True)
    v_arm_latcm: float = opt(0.0, "walking rows: (mean of the two hands' lateral velocity relative to the pelvis)^2",
                             bitwise=True)
    v_arm_swing: float = opt(0.0, "walking rows: 1 - exp(-((d_sh - d*) / arm_swing_sigma)^2), d_sh = left - right "
                                  "shoulder pitch, d* = sg(-arm_swing_gain (left - right hip pitch))", bitwise=True)
    v_arm_elbow: float = opt(0.0, "walking rows: (1 - exp(-((d_el - d*) / s_d)^2) + 1 - exp(-((e - e0) / s_m)^2)) / 2, "
                                  "d_el = left - right elbow, d* = sg(k d_sh + c d_sh'), e the mean elbow angle "
                                  "(arm_elbow = (e0, k, c, s_d, s_m))", bitwise=True)
    v_arm_pose: float = opt(0.0, "walking rows: 1 - exp(-mean_j (q_j - q_ref,j)^2 / arm_pose_sigma^2) over shoulder roll, "
                                 "shoulder yaw and the three wrist joints of both arms, q_ref = ARM_POSE_REF of the "
                                 "joystick env", bitwise=True)
    sat: float = opt(0.0, "sum_joints relu(|tau| / tau_max - sat_frac)^2, tau the PD torque of the applied setpoint",
                     bitwise=True)
    action_rate: float = opt(0.0, "sum of squared action changes a_t - a_{t-1}", bitwise=True)
    joint_limit: float = opt(0.0, "sum of joint-angle excursions beyond 90% of the joint range (rad)", bitwise=True)


@dataclass(frozen=True)
class JoystickTerms:
    """Parameters of the reward terms and of the gait clock."""
    swing_low: float = opt(0.01, "contact test: a foot is in contact while the lowest point of its sole capsules is "
                                 "below this height (m), smoothed over 3 mm", min=0.0, bitwise=True)
    steady_strides: float = opt(1.0, "v_lin_fine reads the velocity averaged over the last stride period once the command "
                                     "has been held this many stride periods (the displacement over one stride period / its time)",
                                min=0.0, bitwise=True)
    pose_upper_rows: str = opt("all", "rows of v_pose_upper: all, or standing (zero command) only",
                               choices=("all", "standing"), bitwise=True)
    pose_walk_std: tuple[float, ...] = opt((0.5, 0.15, 0.15, 0.5, 0.15, 0.1, 0.15, 0.1, 0.15, 0.1, 0.1, 0.1, 0.1),
                                           "v_pose_walk: widths s (rad) for hip pitch, roll, yaw, knee, ankle pitch, roll, "
                                           "waist yaw, waist roll / pitch, shoulder pitch, roll, yaw, elbow, wrist (default: "
                                           "the walking widths of Unitree's R1 velocity task, unitree_rl_mjlab)",
                                           min=1e-3, bitwise=True)
    upright_pelvis_sigma: float = opt(0.1, "v_upright_pelvis: kernel width (0.1: 5.7 degrees)", min=1e-3, bitwise=True)
    yaw_sigma: float = opt(0.3, "v_yaw: kernel width on walking rows (rad/s)", min=1e-3, bitwise=True)
    yaw_fine_sigma: tuple[float, ...] = opt((0.05, 0.25, 0.1), "v_yaw_fine: (a rad/s, b, c rad/s) of the kernel width on "
                                                               "walking rows; a small a rewards a pelvis that does not "
                                                               "yaw within a stride", min=0.0, bitwise=True)
    sep_min: float = opt(0.13, "v_sep: smallest lateral ankle spacing without penalty (m)", min=0.0, bitwise=True)
    arm_body_margin: float = opt(0.04, "v_arm_body: margin m (m)", min=1e-3, bitwise=True)
    arm_env_ymax: float = opt(0.26, "v_arm_env: outward hand offset without penalty (m)", bitwise=True)
    arm_env_scale: float = opt(0.10, "v_arm_env: scale of the excess (m)", min=1e-3, bitwise=True)
    arm_swing_gain: float = opt(0.7, "v_arm_swing: shoulder-pitch swing target per unit hip-pitch difference",
                                bitwise=True)
    arm_swing_sigma: float = opt(0.5, "v_arm_swing: kernel width (rad)", min=1e-3, bitwise=True)
    arm_elbow: tuple[float, ...] = opt((0.68, 0.5, -0.03, 0.5, 0.3), "v_arm_elbow: (e0 rad, k, c s, s_d rad, s_m rad)",
                                       bitwise=True)
    arm_pose_sigma: float = opt(0.25, "v_arm_pose: kernel width (rad)", min=1e-3, bitwise=True)
    arm_ramp: tuple[int, ...] = opt((0, 0), "(start, end) updates: v_arm_env, v_arm_latcm, v_arm_swing and v_arm_elbow "
                                            "scaled by a linear ramp from 0 at start to 1 at end (end <= start: no "
                                            "ramp)", min=0, bitwise=True)
    sat_frac: float = opt(0.8, "sat: share of the effort limit without penalty", min=0.0, bitwise=True)


@dataclass(frozen=True)
class JoystickCommands:
    """Velocity commands (vx, vy in the heading frame, yaw rate), resampled every U[hold_steps) control steps."""
    vx: tuple[float, ...] = opt((-0.8, 1.2), "forward velocity range (m/s)", bitwise=True)
    vy: tuple[float, ...] = opt((-0.5, 0.5), "lateral velocity range (m/s)", bitwise=True)
    wz: tuple[float, ...] = opt((-1.2, 1.2), "yaw-rate range (rad/s)", bitwise=True)
    fine: tuple[float, ...] = opt((0.3, 0.2, 0.4), "half-widths of the slow band (vx, vy, wz)", min=0.0, bitwise=True)
    p_zero: float = opt(0.2, "share of zero commands", min=0.0, max=1.0, bitwise=True)
    p_fine: float = opt(0.4, "share of commands from the slow band", min=0.0, max=1.0, bitwise=True)
    p_axis_zero: float = opt(0.3, "probability that each axis of a nonzero command is zero", min=0.0, max=1.0,
                             bitwise=True)
    p_tiny: float = opt(0.0, "share of tiny one-axis commands (0.03-0.1 m/s or 0.05-0.2 rad/s)", min=0.0, max=1.0,
                        bitwise=True)
    hold_steps: tuple[int, ...] = opt((100, 300), "control steps a command is held, uniform in [lo, hi)", min=1,
                                      bitwise=True)
    cadence: tuple[float, ...] = opt((), "cadence (steps/s) at the gait speeds 0.05, 0.25, 0.35, 0.72 and 1.1 m/s in place of "
                                         "the human table of joystick.gait (empty: the table)", min=0.0, bitwise=True)
    lift: tuple[float, ...] = opt((), "swing lift target (m) at the gait speeds 0.05, 0.15, 0.25, 0.35 and 0.5 m/s in place "
                                      "of the table of joystick.gait (empty: the table)", min=0.0, bitwise=True)
    p_gait_default: float = opt(1.0, "share of command segments with the table gait; the others scale cadence, lift "
                                     "and double support by log-uniform multipliers (gait_mult)", min=0.0, max=1.0,
                                bitwise=True)
    gait_mult: tuple[float, ...] = opt((0.75, 1.3, 0.6, 1.6, 0.3, 2.0), "ranges of the cadence, lift and double-support "
                                                                        "multipliers (lo, hi pairs)", min=0.0,
                                       bitwise=True)


@dataclass(frozen=True)
class JoystickConfig:
    family: str = opt("joystick", "task family", choices=("joystick",))
    robot: str = opt("g1", "the robot: g1 (Unitree G1, 29 joints) or r1 (Unitree R1, 24 joints; motions from "
                           "scripts/retarget_r1.py)", choices=ROBOTS, bitwise=True)
    physics: str = opt("engine", "simulator backend of training: engine = NablaEngine, warp = the patched MuJoCo Warp",
                       choices=("engine", "warp"), bitwise=True)
    solver_iterations: int = opt(10, "Newton iterations of the physics solver", min=1, bitwise=True)
    engine: str = opt("forest", "NablaEngine's engine for the G1: forest or tree", choices=("forest", "tree"),
                      bitwise=True)
    engine_normal: int = opt(3, "engine: derivative rule of the self-contact normal (see the tracking task)",
                             choices=(0, 1, 2, 3), bitwise=True)
    engine_clamp_kv: int = opt(0, "engine: actuator-damping rule of force-clamped actuators in the backward",
                               choices=(0, 1), bitwise=True)
    term_height: float = opt(0.25, "termination: |z_root - z_stand| above this (m)", min=0.0, bitwise=True)
    term_tilt: float = opt(0.8, "termination: |g_z + 1| of the pelvis above this", min=0.0, bitwise=True)
    qvel_limit: float = opt(0.0, "> 0: termination also when any generalized velocity exceeds this in magnitude (rad/s, "
                                 "m/s); 0: off", min=0.0, bitwise=True)
    commands: JoystickCommands = group(JoystickCommands, "velocity commands")
    terms: JoystickTerms = group(JoystickTerms, "reward-term parameters")
    reward: JoystickReward = group(JoystickReward, "reward weights")
    dr: G1DR = group(G1DR, "domain randomisation")
