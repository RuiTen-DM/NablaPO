"""The Unitree R1 as a NablaEngine-style scene: one free tree with explicit contact pairs, the counterpart of
nablapo.tasks.g1.robot.

assets/r1.xml is Unitree's R1 (unitreerobotics/unitree_mujoco unitree_robots/r1/R1_C++.xml @ 1eb6642, BSD-3-Clause)
without its five dummy SDK joints. Bodies, masses, inertias, joint axes and joint ranges are the vendor's. Built here:
  - contacts: capsules and spheres fitted to the vendor meshes, five thin capsules per sole; every pair of geoms on
    different bodies as an explicit pair, except bodies that are neighbours in the tree and the pairs of EXCLUDE;
  - actuators: position servos in joint order with Unitree's own R1 parameters (unitree_rl_mjlab @ 9a8e131,
    src/assets/robots/unitree_r1/r1_constants.py): Kp, Kd, effort limit and armature (MOTORS). The same Kp and Kd are in
    its real-robot config (deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml);
  - joints: no frictionloss and default limit solref / solimp, as in the G1 task.
"""

import itertools
from pathlib import Path

import mujoco

XML = Path(__file__).resolve().parent / "assets" / "r1.xml"

# joint name substring -> (Kp N m / rad, Kd N m s / rad, effort limit N m)
MOTORS = {"hip": (100.0, 2.0, 60.0), "knee": (100.0, 2.0, 60.0), "ankle": (40.0, 2.0, 50.0),
          "waist": (100.0, 2.0, 60.0), "shoulder_pitch": (40.0, 2.0, 60.0), "shoulder_roll": (40.0, 2.0, 60.0),
          "shoulder_yaw": (20.0, 1.0, 33.0), "elbow": (20.0, 1.0, 33.0), "wrist": (20.0, 1.0, 33.0)}
ARMATURE = 0.01  # kg m^2, every joint (a nominal value: R1's rotor inertias are not published)

# sole capsules along x (radius 0.01, bottom at z = -0.053, the lowest sole vertices): (x0, x1, y); 1-3 are the two
# edges and the centre line, which the reference's floor alignment reads
SOLE_R, SOLE_Z = 0.01, -0.043
SOLE = [(-0.030, 0.112, 0.024), (-0.030, 0.112, -0.024), (-0.038, 0.121, 0.0), (-0.036, 0.119, 0.012),
        (-0.036, 0.119, -0.012)]
FOOT_FRICTION = 0.6
SOLREF, SOLIMP = (0.02, 1.0), (0.9, 0.95, 0.001, 0.5, 2.0)

# body -> [(name, radius, end point, end point)] in the body frame; `s` is +1 on the left, -1 on the right
def _limbs(side, s):
    return {
        f"{side}_hip_yaw_link": [(f"{side}_thigh", 0.050, (-0.010, 0.0, -0.040), (-0.012, 0.0, -0.150))],
        f"{side}_knee_link": [(f"{side}_shin", 0.045, (0.0, -0.018 * s, -0.010), (-0.005, -0.018 * s, -0.260))],
        f"{side}_shoulder_yaw_link": [(f"{side}_upper_arm", 0.040, (0.005, -0.004 * s, -0.030),
                                       (0.010, -0.004 * s, -0.080))],
        f"{side}_elbow_link": [(f"{side}_forearm", 0.036, (0.0, -0.028 * s, -0.008), (0.075, -0.028 * s, -0.008))],
        f"{side}_wrist_roll_link": [(f"{side}_hand", 0.036, (0.034, 0.0, 0.0), (0.107, 0.0, 0.0))],
    }


CAPSULES = {
    "pelvis": [("pelvis", 0.060, (0.022, -0.025, -0.062), (0.022, 0.025, -0.062))],
    "torso_link": [("torso1", 0.072, (-0.015, -0.020, 0.080), (-0.015, 0.020, 0.080)),
                   ("torso2", 0.072, (-0.015, -0.026, 0.190), (-0.015, 0.026, 0.190)),
                   ("head", 0.072, (0.010, 0.0, 0.330), (0.010, 0.0, 0.368))],
    **_limbs("left", 1.0), **_limbs("right", -1.0)}
# not neighbours in the tree, but touching by construction at the hip and shoulder
EXCLUDE = {frozenset(("pelvis", f"{s}_hip_yaw_link")) for s in ("left", "right")} | \
          {frozenset(("pelvis", "torso_link"))} | \
          {frozenset(("torso_link", f"{s}_shoulder_yaw_link")) for s in ("left", "right")} | \
          {frozenset((f"{s}_shoulder_yaw_link", f"{s}_wrist_roll_link")) for s in ("left", "right")}


def motor(joint):
    """(Kp, Kd, effort limit) of a joint."""
    return next(v for k, v in MOTORS.items() if k in joint)


def build(visuals=False):
    """Compiled R1 scene (pairs named <geom1>__<geom2>, foot-floor ones <side>_foot<k>_floor)."""
    return finish(build_spec(visuals).compile())


def finish(m):
    m.dof_frictionloss[:] = 0.0
    m.jnt_solref[:] = SOLREF
    m.jnt_solimp[:] = SOLIMP
    return m


def build_spec(visuals=False):
    """MjSpec of the scene; visuals keeps the vendor meshes (group 2) for rendering."""
    spec = mujoco.MjSpec.from_file(str(XML))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    for g in list(spec.geoms):
        if (g.name or "").rstrip("0123456789").endswith("_collision") or not visuals:
            spec.delete(g)
    if not visuals:
        for mesh in list(spec.meshes):
            spec.delete(mesh)
    off = dict(contype=0, conaffinity=0, group=3, mass=0.0)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], contype=0,
                            conaffinity=0)
    cap = mujoco.mjtGeom.mjGEOM_CAPSULE
    for body, geoms in CAPSULES.items():
        for name, r, p0, p1 in geoms:
            spec.body(body).add_geom(name=f"{name}_collision", type=cap, size=[r, 0, 0], fromto=[*p0, *p1], **off)
    for side in ("left", "right"):
        for k, (x0, x1, y) in enumerate(SOLE, 1):
            spec.body(f"{side}_ankle_roll_link").add_geom(
                name=f"{side}_foot{k}_collision", type=cap, size=[SOLE_R, 0, 0],
                fromto=[x0, y, SOLE_Z, x1, y, SOLE_Z], **off)
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        tau = motor(j.name)[2]
        j.armature = ARMATURE
        j.actfrclimited, j.actfrcrange = mujoco.mjtLimited.mjLIMITED_TRUE, [-tau, tau]
        a = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=1.0)
        a.ctrllimited, a.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, list(j.range)
    _add_pairs(spec)
    return spec


def _add_pairs(spec):
    m0 = spec.compile()
    geoms = [g for g in range(m0.ngeom) if m0.geom(g).name.endswith("_collision")]
    name = lambda g: m0.geom(g).name  # noqa: E731
    body = lambda g: int(m0.geom_bodyid[g])  # noqa: E731

    def add(g1, g2, pair, mu, condim):
        spec.add_pair(name=pair, geomname1=g1, geomname2=g2, condim=condim, friction=[mu, mu, 0.005, 0.0001, 0.0001],
                      solref=list(SOLREF), solimp=list(SOLIMP))

    for g in geoms:  # floor pairs first, as in the G1 scene
        n = name(g)
        add(n, "floor", n.replace("_collision", "_floor") if "_foot" in n else f"{n}__floor", 1.0, 3)
    for g1, g2 in itertools.combinations(geoms, 2):
        b1, b2 = body(g1), body(g2)
        if b1 == b2 or m0.body_parentid[b1] == b2 or m0.body_parentid[b2] == b1:
            continue
        if frozenset((m0.body(b1).name, m0.body(b2).name)) in EXCLUDE:
            continue
        feet = "_foot" in name(g1), "_foot" in name(g2)
        add(name(g1), name(g2), f"{name(g1)}__{name(g2)}", FOOT_FRICTION if all(feet) else 1.0, 3 if any(feet) else 1)


def widen_ctrlrange(m, kp):
    """The setpoint range: the joint range extended by tau_max / kp on each side (as in the G1 scene)."""
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        ext = m.jnt_actfrcrange[j, 1] / kp[i]
        m.actuator_ctrlrange[i] = (m.jnt_range[j, 0] - ext, m.jnt_range[j, 1] + ext)
    return m


