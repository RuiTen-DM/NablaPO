"""The robots of the tracking, joystick and joint tasks (`task.robot`): the control model and the body, geom and joint
names those tasks read. Everything else follows from the model (joint count, observation widths, limits, mirror)."""

from dataclasses import dataclass, field
from typing import Callable

import mujoco

from .g1 import model as g1
from .r1 import model as r1

_TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
            "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
            "left_{hand}", "right_shoulder_roll_link", "right_elbow_link", "right_{hand}")


@dataclass(frozen=True)
class Robot:
    name: str
    model_id: str
    build: Callable            # (scene, solver iterations) -> (MjModel, kp)
    reference_model: Callable  # (scene) -> the MjModel the motion CSVs are processed with
    default_pose: Callable     # (m) -> (nu,)
    data_env: str              # environment variable of the LAFAN1 directory
    hand: str                  # last arm link, without the side
    arm_caps: tuple            # arm capsules of the arm-body clearance term, without the side
    body_caps: tuple
    arm_pose_ref: dict = field(default_factory=dict)  # v_arm_pose

    @property
    def bodies(self):
        """The 14 tracked bodies; the anchor is torso_link."""
        return tuple(b.format(hand=self.hand) for b in _TRACKED)


G1 = Robot(
    "g1", g1.MODEL_ID, g1.build_model, lambda scene: mujoco.MjModel.from_xml_path(str(scene)), g1.default_pose,
    "LAFAN1_G1_DIR", "wrist_yaw_link", ("elbow_yaw", "wrist", "hand"),
    ("pelvis", "left_hip", "right_hip", "left_thigh", "right_thigh"),
    {"left_shoulder_roll_joint": 0.2645, "left_shoulder_yaw_joint": 0.0469, "left_wrist_roll_joint": -0.0127,
     "left_wrist_pitch_joint": -0.0941, "left_wrist_yaw_joint": -0.0583, "right_shoulder_roll_joint": -0.2645,
     "right_shoulder_yaw_joint": -0.0469, "right_wrist_roll_joint": 0.0127, "right_wrist_pitch_joint": -0.0941,
     "right_wrist_yaw_joint": 0.0583})
R1 = Robot(
    "r1", r1.MODEL_ID, lambda scene, iters: r1.build_model(iters), lambda scene: r1.build_model()[0], r1.default_pose,
    "LAFAN1_R1_DIR", "wrist_roll_link", ("forearm", "hand"), ("pelvis", "left_thigh", "right_thigh"),
    {"left_shoulder_roll_joint": 0.18, "left_shoulder_yaw_joint": 0.0, "left_wrist_roll_joint": 0.0,
     "right_shoulder_roll_joint": -0.18, "right_shoulder_yaw_joint": 0.0, "right_wrist_roll_joint": 0.0})
ROBOTS = {r.name: r for r in (G1, R1)}
NAMES = tuple(ROBOTS)


def get(name):
    return ROBOTS[name]


def scene_of(robot):
    """The scene file a robot is built from: the Menagerie G1's, or None (the R1 model ships with nablapo)."""
    from .tracking.task import scene_path
    return scene_path() if robot.name == "g1" else None
