"""A simulated R1 behind the real DDS interface, to rehearse robot.py: rt/lowstate with the remote's frame, rt/lowcmd
with its checksum, the battery, and the services motion_switcher and sport with a stand-in for Unitree's controller.

    python deploy/r1/mock_robot.py full --domain 7                                     # one terminal
    python deploy/r1/robot.py POLICY --net lo --domain 7 --enable --dance A.npz B.npz  # another one

The remote is scripted (SCENARIOS). Prints a line per second and writes --out (JSON).
Needs mujoco, cyclonedds and unitree_sdk2py. Never run it on the robot's network: use --net lo.
"""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_io as io  # noqa: E402
import sim2sim  # noqa: E402

DAMP, TAKE, STAND, WALK = ("L2", "B"), ("L1", "R1"), ("L2", "up"), ("R2", "A")
LEAD = 6.0  # s of the simulation before the scripts start: robot.py needs some seconds to start
# (from, to, buttons, forward stick); rope: the time spans in which the rope carries the robot
START = [(4, 4.3, DAMP, 0), (6, 7.6, TAKE, 0), (10, 10.3, STAND, 0), (14, 14.3, WALK, 0)]
SCENARIOS = {
    "full": dict(remote=[*START, (18, 22, (), 0.8), (25, 25.3, ("R2", "X"), 0), (33, 33.3, WALK, 0),
                         (36, 36.3, ("R2", "Y"), 0), (42, 42.3, WALK, 0), (45, 45.3, DAMP, 0), (48, 49.6, TAKE, 0)],
                 rope=[(-9, 16), (44.5, 99)], end=54),
    "walk": dict(remote=[*START, (17, 60, (), 0.8)], rope=[(-9, 16)], end=30),   # the caller kills or stalls robot.py
    "lost": dict(remote=[*START, (17, 17.3, ("R2", "X"), 0)], rope=[(-9, 16)], off=[(22, 99)], end=35),
    "rival": dict(remote=[*START, (17, 24, (), 0.5)], rope=[(-9, 16)], rival=20, end=32),
    "gaps": dict(remote=[*START, (17, 30, (), 0.5)], rope=[(-9, 16)], gaps=[(19, 0.1), (21, 0.1), (24, 0.4)], end=33),
    "refuse": dict(remote=[(4, 5.6, TAKE, 0), (7, 7.3, DAMP, 0), (9, 10.6, TAKE, 0)], fsm=811, rope=[(-9, 99)], end=16),
}


def frame(keys, ly, on):
    if not on:
        return [0] * 40
    return list(struct.pack("<2sH5f", b"\x55\x51", sum(1 << io.BITS[k] for k in keys), 0, 0, 0, 0, ly).ljust(40, b"\0"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", choices=SCENARIOS)
    ap.add_argument("--domain", type=int, required=True)
    ap.add_argument("--net", default="lo")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.net != "lo":
        raise SystemExit("the mock robot runs on lo only")
    sc = SCENARIOS[a.scenario]
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.rpc.server import Server
    from unitree_sdk2py.utils.crc import CRC
    ChannelFactoryInitialize(a.domain, a.net)
    w, crc = dict(ai=True, fsm=sc.get("fsm", 0), cmd=None, last=0.0, ours=0, bad=0), CRC()

    def on_cmd(m):  # Unitree's stand-in marks its commands with motor 34
        if m.crc != crc.Crc(m):
            w["bad"] += 1
        elif m.motor_cmd[34].mode != 9:
            w["ours"], w["last"] = w["ours"] + 1, time.monotonic()
            c = [m.motor_cmd[i] for i in io.MOTORS]
            w["cmd"], w["head"] = np.array([[x.q for x in c], [x.kp for x in c], [x.kd for x in c]]), m.motor_cmd[io.HEAD].kp

    class Service(Server):
        def __init__(self, name, version, calls):
            super().__init__(name)
            self._SetApiVersion(version)
            for api, f in calls.items():
                self._RegistHandler(api, f, False)
            self.Start()

    def switch(on):
        time.sleep(1.0)
        w["ai"], w["fsm"] = on, 0
        return 0, ""
    Service("motion_switcher", "1.0.0.1", {1001: lambda p: (0, json.dumps(dict(form="0", name="ai" if w["ai"] else ""))),
                                           1002: lambda p: switch(True), 1003: lambda p: switch(False)})
    Service("sport", "1.0.0.0", {7001: lambda p: (0, json.dumps(dict(data=w["fsm"])))})
    # polled, not a listener: a listener on a topic this process also writes to can deadlock in cyclonedds
    dp = DomainParticipant(a.domain)
    sub = DataReader(dp, Topic(dp, "rt/lowcmd", LowCmd_), qos=Qos(Policy.History.KeepLast(16)))
    pub, theirs, zero = ChannelPublisher("rt/lowstate", LowState_), ChannelPublisher("rt/lowcmd", LowCmd_), \
        unitree_hg_msg_dds__LowCmd_()
    pub.Init()
    theirs.Init()
    zero.motor_cmd[34].mode = 9
    zero.crc = crc.Crc(zero)

    plant, ms = sim2sim.Plant(0.8, 0, 1.0, 0), unitree_hg_msg_dds__LowState_()
    d, m, H, lines, i, t0 = plant.d, plant.m, 0.002, [], 0, time.monotonic()
    pelvis, gap_end = m.body("pelvis").id, 0.0
    ms.mode_machine = 1
    while i * H - LEAD < sc["end"]:
        t = i * H - LEAD
        on = any(x <= t < y for x, y in sc["rope"])
        plant.share = min(1.0, plant.share + H) if on else max(0.0, plant.share - H)
        if w["ai"] and i % 2 == 0:
            theirs.Write(zero)
        for x in sub.take(16):
            on_cmd(x)
        c = w["cmd"] if time.monotonic() - w["last"] < 0.1 else None
        for _ in range(int(H / sim2sim.H)):
            tau = np.zeros(m.nu) if c is None else c[1] * (c[0] - d.qpos[7:]) - c[2] * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, -plant.tau_max, plant.tau_max)
            plant._hold()
            d.xfrc_applied[pelvis, 2] = plant.share * (3000 * (0.74 - d.qpos[2]) - 200 * d.qvel[2])
            sim2sim.mujoco.mj_step(m, d)
        if t >= sc.get("rival", 1e9) and not w["ai"]:
            w["ai"] = True
        for x, n in sc.get("gaps", ()):
            if x <= t < x + n:
                gap_end = x + n
        if t >= gap_end:
            s = plant.state()
            keys, ly = next(((k, y) for x, z, k, y in sc["remote"] if x <= t < z), ((), 0.0))
            for k, mi in enumerate(io.MOTORS):
                x = ms.motor_state[mi]
                x.mode, x.q, x.dq, x.tau_est, x.temperature = 1, float(s.q[k]), float(s.dq[k]), float(tau[k]), [30, 30]
            ms.imu_state.quaternion, ms.imu_state.gyroscope = [float(v) for v in s.quat], [float(v) for v in s.gyro]
            ms.tick = i * int(1000 * H) + 1
            ms.wireless_remote = frame(keys, ly, not any(x <= t < y for x, y in sc.get("off", ())))
            pub.Write(ms)
        if i % 250 == 0:
            r = dict(t=round(t, 1), unitree=w["ai"], ours=w["ours"], kp=float(c[1][0]) if c is not None else None,
                     kd=float(c[2][0]) if c is not None else None, head_kp=w.get("head"), pelvis=round(float(d.qpos[2]), 2),
                     x=round(float(d.qpos[0]), 2), rope=round(plant.share, 1), bad_crc=w["bad"])
            lines.append(r)
            if i % 500 == 0:
                print(r, flush=True)
        i += 1
        wait = t0 + i * H - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    lag = time.monotonic() - t0 - i * H
    print(f"end: {lag:.2f} s behind real time")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(lines=lines, lag=lag)))
    os._exit(0)


if __name__ == "__main__":
    main()
