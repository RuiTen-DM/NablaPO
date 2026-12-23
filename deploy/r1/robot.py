"""The controller on a real R1 through unitree_sdk2 (Python: unitree_sdk2py, unitree_hg messages, as the G1).

    python deploy/r1/robot.py POLICY_DIR --net eth0                       # read only: prints state and timing, sends nothing
    python deploy/r1/robot.py POLICY_DIR --net eth0 --enable --dance A.npz [B.npz ...]

Remote (same bindings as Unitree's R1 controller for damp / stand / walk):
    L2 + B or Select   damping (at any time)          L2 + Up   ramp to the standing pose (robot hanging)
    R2 + A             walk (standing at zero stick)  sticks    vx, vy (left), yaw rate (right)
    R2 + X / Y / Left  start dance 1 / 2 / 3 (only while standing in walk mode); R2 + A stops a dance early

The motors run tau = kp (q_cmd - q) + kd (0 - dq) themselves; this process sends new setpoints at 50 Hz and repeats the
last command at 500 Hz. Before starting: robot on the gantry, debug mode (L2 + R2 in zero-torque mode), see README.md.
NOT YET RUN ON A ROBOT: the message layout and motor order are Unitree's (unitree_rl_mjlab deploy/robots/r1).
"""

import argparse
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DT, Command, Controller, RobotState  # noqa: E402

# policy joint -> motor index (deploy.yaml joint_ids_map: 14, 20, 21, 27 and 28 are the R1's empty slots)
MOTORS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26])
JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch",
                                                               "ankle_roll")] + ["waist_roll_joint", "waist_yaw_joint"] + \
         [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                                               "wrist_roll")]
MODE_MACHINE = 1        # the R1's robot type in LowState / LowCmd
STATE_TIMEOUT = 0.05    # s without a new LowState -> damping
BITS = dict(R1=0, L1=1, start=2, select=3, R2=4, L2=5, F1=6, F2=7, A=8, B=9, X=10, Y=11, up=12, right=13, down=14, left=15)


def parse_remote(raw):
    """(set of pressed buttons, lx, ly, rx, ry) of LowState.wireless_remote (40 bytes)."""
    raw = bytes(bytearray(raw))
    keys = struct.unpack_from("<H", raw, 2)[0]
    lx, rx, ry, _, ly = struct.unpack_from("<5f", raw, 4)
    return {k for k, b in BITS.items() if keys >> b & 1}, lx, ly, rx, ry


def dead(x, w=0.08):
    return 0.0 if abs(x) < w else float(np.sign(x) * (abs(x) - w) / (1 - w))


class Robot:
    def __init__(self, net, enable):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(0, net)
        self.msg, self.stamp, self.lock = None, 0.0, threading.Lock()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)
        self.enable, self.command, self.stop = enable, None, False
        if enable:
            self.out, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()
            self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self.pub.Init()

    def _on_state(self, msg):
        with self.lock:
            self.msg, self.stamp = msg, time.monotonic()

    def read(self):
        """(RobotState, remote, age in s) of the newest LowState, or None."""
        with self.lock:
            msg, stamp = self.msg, self.stamp
        if msg is None:
            return None
        st = [msg.motor_state[i] for i in MOTORS]
        s = RobotState(np.array([x.q for x in st], float), np.array([x.dq for x in st], float),
                       np.array(msg.imu_state.quaternion, float), np.array(msg.imu_state.gyroscope, float))
        return s, parse_remote(msg.wireless_remote), time.monotonic() - stamp, msg

    def start(self, mode_machine):
        self.mode_machine = mode_machine
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self):
        nxt = time.monotonic()
        while not self.stop:
            c = self.command
            if c is not None:
                self.out.mode_pr, self.out.mode_machine = 0, self.mode_machine
                if time.monotonic() - self.stamp > STATE_TIMEOUT:  # lost the robot's state: damping
                    c = Command(c.q, 0 * c.kp, np.full(len(c.q), 3.0))
                for i, mi in enumerate(MOTORS):
                    x = self.out.motor_cmd[mi]
                    x.mode, x.q, x.dq, x.tau, x.kp, x.kd = 1, float(c.q[i]), 0.0, 0.0, float(c.kp[i]), float(c.kd[i])
                self.out.crc = self.crc.Crc(self.out)
                self.pub.Write(self.out)
            nxt += 0.002
            time.sleep(max(0.0, nxt - time.monotonic()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--net", required=True, help="network interface to the robot (192.168.123.x)")
    ap.add_argument("--dance", nargs="*", default=[])
    ap.add_argument("--enable", action="store_true", help="send motor commands (default: read only)")
    ap.add_argument("--vmax", nargs=3, type=float, default=[0.4, 0.2, 0.6])
    ap.add_argument("--log", default="r1_log.npz")
    a = ap.parse_args()
    ctl = Controller(a.policy, a.vmax)
    assert ctl.joints == JOINTS, "joint order of the policy"
    perfs = [{k: v for k, v in np.load(p).items()} for p in a.dance]
    rob = Robot(a.net, a.enable)
    print("waiting for LowState ...")
    while rob.read() is None:
        time.sleep(0.1)
    s, _, _, msg = rob.read()
    print(f"connected: mode_machine {msg.mode_machine}, quaternion {np.round(s.quat, 3)}")
    print("joint angles:", {j.replace('_joint', ''): round(float(q), 2) for j, q in zip(ctl.joints, s.q)})
    if msg.mode_machine != MODE_MACHINE:
        raise SystemExit(f"mode_machine {msg.mode_machine} is not the R1's {MODE_MACHINE}: wrong robot or firmware")
    if a.enable:
        rob.start(msg.mode_machine)
    log, last, late, nxt = [], ("", ""), 0, time.monotonic()
    try:
        while True:
            s, (keys, lx, ly, rx, _), age, _ = rob.read()
            if "select" in keys or {"L2", "B"} <= keys:
                ctl.damp("remote")
            elif age > STATE_TIMEOUT:
                ctl.damp(f"no LowState for {1000 * age:.0f} ms")
            elif {"L2", "up"} <= keys and ctl.mode == "damp":
                ctl.stand()
            elif {"R2", "A"} <= keys:
                ctl.walk()
            else:
                for k, p in zip(("X", "Y", "left"), perfs):
                    if {"R2", k} <= keys and ctl.mode == "walk":
                        ctl.dance(p)
            if ctl.mode == "walk":
                ctl.command(dead(ly) * a.vmax[0], -dead(lx) * a.vmax[1], -dead(rx) * a.vmax[2])
            t = time.monotonic()
            c = ctl.step(s)
            calc = time.monotonic() - t
            rob.command = c if a.enable else None
            log.append(np.concatenate([[time.time(), age, calc, ("damp", "stand", "walk", "dance").index(ctl.mode), ctl.t],
                                       s.q, s.dq, s.quat, s.gyro, c.q]))
            if (ctl.mode, ctl.fault) != last:
                last = (ctl.mode, ctl.fault)
                print(f"mode {ctl.mode} {ctl.fault}")
            if not a.enable and len(log) % 50 == 0:
                L = np.array(log[-50:])
                print(f"read only: state age {1000 * L[:, 1].max():.1f} ms, policy {1000 * L[:, 2].max():.2f} ms, buttons {keys}")
            nxt += DT
            wait = nxt - time.monotonic()
            late += wait < 0
            time.sleep(max(0.0, wait))
    except KeyboardInterrupt:
        pass
    finally:
        if a.enable:  # damping for a second, then stop sending
            rob.command = Command(s.q, np.zeros(ctl.nu), np.full(ctl.nu, 3.0))
            time.sleep(1.0)
            rob.stop = True
        np.savez(a.log, log=np.array(log), joints=ctl.joints)
        print(f"{len(log)} steps, {late} late; log in {a.log}")


if __name__ == "__main__":
    main()
