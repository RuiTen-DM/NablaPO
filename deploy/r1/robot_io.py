"""The robot side of robot.py: DDS topics, the remote, the process that sends the motor commands, and the hand-over
between Unitree's controller and ours.

Facts this file relies on (read from an R1, 2026-12-23): the service `basic_service` publishes rt/lowstate, including the
remote's raw frame, and takes rt/lowcmd. Unitree's controller is a separate service, `ai_sport`; `motion_switcher` stops
it (ReleaseMode) and starts it (SelectMode "ai"). A started `ai_sport` is in FSM 0, zero torque: it does not hold the
robot up, so the robot has to hang or lie whenever the controller is switched.
"""

import json
import multiprocessing
import os
import queue
import signal
import struct
import threading
import time

import numpy as np

# policy joint -> motor index (Unitree's deploy.yaml joint_ids_map: 14, 20, 21, 27 and 28 are the R1's empty slots)
MOTORS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26]
HEAD, HEAD_KP, HEAD_KD = 29, 50.0, 2.0  # the head is no policy joint; the gains are those of Unitree's controller
N = len(MOTORS) + 1                     # the joints and the head
DAMP_KD = 3.0
STALE = 0.15      # s without a new command from the control loop -> damping (sim: 0.2 s stalls every 2 s are survived)
ORPHAN = 5.0      # s of damping after the control process has died
BITS = dict(R1=0, L1=1, start=2, select=3, R2=4, L2=5, F1=6, F2=7, A=8, B=9, X=10, Y=11, up=12, right=13, down=14, left=15)


def realtime(priority):
    """Real-time scheduling if the system allows it, a higher priority if not; the name of what was reached."""
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))
        return "real-time"
    except (PermissionError, OSError):
        try:
            os.nice(-10)
            return "nice -10"
        except (PermissionError, OSError):
            return "normal priority"


# ---------------------------------------------------------------------------------------------- the command process
class CommandBox:
    """Shared memory between the control loop and the command process. No locks: either side may be killed at any time."""

    def __init__(self, ctx):
        self.slots = ctx.RawArray("d", 2 * 3 * N)
        self.seq, self.stamp = ctx.RawValue("q", 0), ctx.RawValue("d", 0.0)
        self.active, self.quit, self.tripped = (ctx.RawValue("b", 0) for _ in range(3))
        self.mode_machine, self.sent = ctx.RawValue("i", 0), ctx.RawValue("q", 0)
        self.crcs, self.ready = ctx.RawArray("Q", 32), ctx.RawValue("b", 0)  # checksums of our last commands

    def put(self, q, kp, kd):
        i = (self.seq.value + 1) % 2
        self.slots[i * 3 * N:(i + 1) * 3 * N] = np.concatenate([q, kp, kd]).tolist()
        self.seq.value += 1
        self.stamp.value = time.monotonic()

    def get(self):
        n = self.seq.value
        i = n % 2
        return n, self.slots[i * 3 * N:(i + 1) * 3 * N]


def command_process(net, domain, box, parent):
    """Sends the newest command at 500 Hz while box.active; damping when the control loop is late or gone."""
    for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(s, signal.SIG_IGN)
    os.setsid()  # a signal to the control loop's process group does not reach this process
    realtime(30)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    ChannelFactoryInitialize(domain, net)
    pub, crc, msg = ChannelPublisher("rt/lowcmd", LowCmd_), CRC(), unitree_hg_msg_dds__LowCmd_()
    pub.Init()
    encode, last, orphan, nxt, k = msg.serialize, None, None, time.monotonic(), 0
    box.ready.value = 1
    while not box.quit.value:
        now = time.monotonic()
        if orphan is None and os.getppid() != parent:
            orphan = now
        if orphan is not None and (not box.active.value or now - orphan > ORPHAN):
            break
        if not box.active.value:
            last, nxt = None, now + 0.002
            time.sleep(0.002)
            continue
        if orphan is not None or now - box.stamp.value > STALE:
            box.tripped.value = 1  # cleared by the control loop once it is damping itself
        n, c = box.get()
        key = "damp" if box.tripped.value else n
        if key != last:  # encode a command once; the repeats send the same bytes
            last = key
            if key == "damp":
                c = c[:N] + [0.0] * N + [DAMP_KD] * N
            msg.mode_pr, msg.mode_machine = 0, box.mode_machine.value
            for i, m in enumerate((*MOTORS, HEAD)):
                x = msg.motor_cmd[m]
                x.mode, x.q, x.dq, x.tau, x.kp, x.kd = 1, c[i], 0.0, 0.0, c[N + i], c[2 * N + i]
            msg.crc = crc.Crc(msg)
            data = encode()
            msg.serialize = lambda *a, _d=data, **kw: _d
            k += 1
            box.crcs[k % len(box.crcs)] = msg.crc
        pub.Write(msg)
        box.sent.value += 1
        nxt = max(nxt + 0.002, now - 0.01)
        time.sleep(max(0.0, nxt - time.monotonic()))


# ---------------------------------------------------------------------------------------------------- reading topics
class Bus:
    """The newest message of each topic. Decoding one LowState takes 0.7 ms on the Orin, so they are not all decoded."""

    def __init__(self, net, domain, box):
        from cyclonedds._clayer import ddspy_take
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_, LowCmd_, LowState_
        ChannelFactoryInitialize(domain, net)
        self.dp, self._raw = DomainParticipant(domain), ddspy_take
        self.readers = {name: DataReader(self.dp, Topic(self.dp, name, cls), qos=Qos(Policy.History.KeepLast(n)))
                        for name, cls, n in (("rt/lowstate", LowState_, 1), ("rt/lowcmd", LowCmd_, 64),
                                             ("rt/wirelesscontroller", WirelessController_, 1),
                                             ("rt/lf/bmsstate", BmsState_, 1))}
        self.box, self.msg, self.tick, self.stamp = box, None, None, 0.0
        self.foreign, self.soc, self.t0 = 0.0, float("nan"), time.monotonic()

    def take(self, name):
        try:
            x = self.readers[name].take(1)
        except Exception:  # noqa: BLE001  (a sample that cannot be decoded is a lost sample; its age shows it)
            return None
        return x[0] if x and hasattr(x[0], "serialize") else None

    def state(self):
        """The newest LowState (None before the first); self.stamp: when the robot's tick last moved."""
        m = self.take("rt/lowstate")
        if m is not None:
            if m.tick != self.tick:
                self.tick, self.stamp = m.tick, time.monotonic()
            self.msg = m
        return self.msg

    def poll(self):
        """Commands that are not ours, and the battery; the joystick message if a new one is there."""
        self._commands()
        b = self.take("rt/lf/bmsstate")
        if b is not None:
            self.soc = float(b.soc)
        return self.take("rt/wirelesscontroller")

    def _commands(self):
        """Every command on the wire, not only the newest: two senders at fixed rates can hide behind each other. Read
        undecoded; the checksum is the last field."""
        x = self._raw(self.readers["rt/lowcmd"]._ref, 64)
        ours = set(self.box.crcs)
        if not isinstance(x, int) and any(i.valid_data and struct.unpack("<I", d[-4:])[0] not in ours for d, i in x):
            self.foreign = time.monotonic()

    def silent(self, seconds):
        """Nobody else has commanded the motors for this long."""
        self._commands()
        return time.monotonic() - max(self.foreign, self.t0) > seconds


# -------------------------------------------------------------------------------------------------------- the remote
def parse_remote(raw):
    """(set of pressed buttons, lx, ly, rx, ry) of LowState.wireless_remote (40 bytes)."""
    raw = bytes(bytearray(raw))
    keys = struct.unpack_from("<H", raw, 2)[0]
    lx, rx, ry, _, ly = struct.unpack_from("<5f", raw, 4)
    return buttons(keys), lx, ly, rx, ry


def buttons(keys):
    return {k for k, b in BITS.items() if int(keys) >> b & 1}


class Remote:
    """Buttons and sticks from the raw frame in LowState or, when that is empty, from rt/wirelesscontroller."""
    LOST = 0.5  # s

    def __init__(self):
        self.keys, self.sticks, self.source = set(), (0.0, 0.0, 0.0), ""
        self.seen = {"lowstate": -1e9, "wirelesscontroller": -1e9}
        self.idle_frame = False    # frames arrive with no button pressed, so a lost remote can be noticed
        self.estop_seen = False
        self._since, self._done, self._topic = {}, set(), (set(), 0.0, 0.0, 0.0, 0.0)

    def update(self, raw, topic, now):
        """One control step; raw: LowState.wireless_remote if it is new, else None; topic: a new message or None."""
        frame = None
        if raw is not None and any(raw):
            frame, self.seen["lowstate"] = parse_remote(raw), now
            if not frame[0] and max(map(abs, frame[1:])) < 0.05:
                self.idle_frame = True
        if topic is not None:
            self._topic, self.seen["wirelesscontroller"] = (buttons(topic.keys), topic.lx, topic.ly, topic.rx, topic.ry), now
        fresh = [k for k, t in self.seen.items() if now - t < self.LOST]
        self.source = fresh[0] if fresh else ""
        if self.source == "lowstate" and frame is not None:
            x = frame
        elif self.source == "wirelesscontroller":
            x = self._topic
        elif self.source == "lowstate":
            x = (self.keys, self.sticks[1], self.sticks[0], self.sticks[2], 0.0)
        else:
            x = (set(), 0.0, 0.0, 0.0, 0.0)
        self.keys, self.sticks = set(x[0]), (x[2], x[1], x[3])  # ly, lx, rx
        if not all(np.isfinite(self.sticks)) or max(map(abs, self.sticks)) > 1.5:
            self.sticks = (0.0, 0.0, 0.0)
        extra = self._topic[0] if "wirelesscontroller" in fresh else set()  # damping works from either source
        self.estop = any("select" in k or {"L2", "B"} <= k for k in (self.keys, extra))
        self.estop_seen |= self.estop
        self._now = now
        for c in [c for c in self._since if not set(c) <= self.keys]:
            del self._since[c]
            self._done.discard(c)

    @property
    def alive(self):
        return bool(self.source)

    def combo(self, *names, hold=0.0):
        """True once per press, after the buttons have been down together for `hold` seconds."""
        if not set(names) <= self.keys:
            return False
        self._since.setdefault(names, self._now)
        if names in self._done or self._now - self._since[names] < hold:
            return False
        self._done.add(names)
        return True


# ------------------------------------------------------------------------------------------------------ the hand-over
class Owner:
    """Who commands the motors: "unitree", "ours", "none", or "switching". The service calls run in their own thread, so
    the control loop goes on reading the remote and the state."""
    RESTING = (0, 1)  # Unitree's FSM: zero torque, damping. The other states may be carrying the robot

    def __init__(self, bus, box, say):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.r1.loco.r1_loco_client import LocoClient
        self.switcher, self.sport = MotionSwitcherClient(), LocoClient()
        for c, t in ((self.switcher, 5.0), (self.sport, 1.0)):
            c.SetTimeout(t)
            c.Init()
        self.bus, self.box, self.say = bus, box, say
        self.state, self.name, self.fsm, self.jobs = "unknown", None, None, queue.Queue()
        self.lock = threading.Lock()
        self.released = False  # we stopped Unitree's controller and have not started it again
        threading.Thread(target=self._loop, daemon=True).start()

    def request(self, what):
        """what: "take" or "give"; ignored while a switch is running."""
        with self.lock:
            if self.state != "switching":
                back, self.state = self.state, "switching"
                self.jobs.put((what, back))

    def _loop(self):
        while True:
            try:
                what, back = self.jobs.get(timeout=1.0)
            except queue.Empty:
                if self.state != "ours":
                    self._poll()
                    now = "unitree" if self.name or not self.bus.silent(0.5) else "none"
                    with self.lock:
                        if self.state != "switching":
                            self.state = now
                continue
            try:
                error = self._take() if what == "take" else self._give()
            except Exception as e:  # noqa: BLE001
                error = repr(e)
            if error:
                self.say(f"SWITCH REFUSED: {error}")
                self.state = back if what == "take" else "none"
            else:
                self.state = "ours" if what == "take" else "unitree"

    def _poll(self):
        """self.name: the running controller, "" for none, None for no answer; self.fsm: its state."""
        code, d = self.switcher.CheckMode()
        self.name = d.get("name", "") if code == 0 and d is not None else None
        fsm = None
        if self.name:
            code, d = self.sport._Call(7001, "{}")
            fsm = json.loads(d).get("data") if code == 0 and d else None
        self.fsm = fsm

    def _until(self, cond, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.1)
        return False

    def _named(self, name):
        self._poll()
        return self.name == name

    def _take(self):
        self._poll()
        if self.name is None:
            return "motion_switcher does not answer"
        if self.name:
            if self.fsm not in self.RESTING and not (self.fsm is None and self.bus.silent(0.5)):
                return f"Unitree's controller is in FSM {self.fsm}; put it into damping (L2 + B) first, robot on the rope"
            self.say("stopping Unitree's controller ...")
            self.released = True
            self.switcher.ReleaseMode()
            if not self._until(lambda: self._named(""), 10):
                return f"Unitree's controller is still running ({self.name!r})"
        if not self._until(lambda: self.bus.silent(0.5), 5):
            return "another program is still sending motor commands"

    def _give(self):
        self.box.active.value = 0
        time.sleep(0.2)
        self.say("starting Unitree's controller ...")
        self.switcher.SelectMode("ai")
        if not self._until(lambda: self._named("ai") and not self.bus.silent(0.3), 20):
            return "Unitree's controller did not start; run.sh restore tries again, or restart the robot"
        self.released = False


def start_unitree(net, domain):
    """Starts Unitree's controller if it does not run; an error text or 0."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(domain, net)
    c = MotionSwitcherClient()
    c.SetTimeout(5.0)
    c.Init()
    for i in range(20):
        code, d = c.CheckMode()
        if code == 0 and d is not None and d.get("name"):
            print(f"Unitree's controller runs ({d['name']!r})")
            return 0
        if i == 0:
            c.SelectMode("ai")
        time.sleep(0.5)
    return "Unitree's controller did not start: restart the robot"


def start_command_process(net, domain):
    ctx = multiprocessing.get_context("spawn")
    box = CommandBox(ctx)
    p = ctx.Process(target=command_process, args=(net, domain, box, os.getpid()), name="r1-commands")
    p.start()
    return box, p
