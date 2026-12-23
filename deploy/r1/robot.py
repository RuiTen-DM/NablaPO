"""The controller on a real R1, switched and operated with the robot's own remote (unitree_sdk2py, unitree_hg messages).

    python deploy/r1/robot.py POLICY_DIR --net eth0                          # read only: sends nothing to the motors
    python deploy/r1/robot.py POLICY_DIR --net eth0 --enable --dance A.npz [B.npz ...]

Remote:
    L1 + R1, held 1 s    (--switch) Unitree's controller <-> ours. Robot on the rope or lying: neither side holds it meanwhile
    L2 + B or Select     damping, at any time (press it once after the start: it unlocks the switch)
  while ours is running:
    L2 + Up              ramp to the standing pose (robot hanging)
    R2 + A               walk (it stands while the sticks are centred); during a dance: stop the dance
    sticks               vx, vy (left), yaw rate (right)
    R2 + X, Y, Left, Right, Down    start dance 1 ... 5 (from standing in walk mode)
Under Unitree's controller this program only listens, and Unitree's own button combinations apply.

The control loop runs at 50 Hz; a second process repeats the last command at 500 Hz and falls back to damping when the
loop stops (robot_io.py). Ctrl-C, a closed terminal or `kill` damp the robot and start Unitree's controller again.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # on the Orin one thread is the fastest and has the shortest tail

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_io as io  # noqa: E402
from controller import DT, Controller, RobotState, quat_mat  # noqa: E402

JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch",
                                                               "ankle_roll")] + ["waist_roll_joint", "waist_yaw_joint"] + \
         [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                                               "wrist_roll")]
SHORT = [j.replace("_joint", "") for j in JOINTS]
MODE_MACHINE = 1        # the R1's robot type in LowState / LowCmd
STATE_LOST = 0.15       # s without a new LowState -> damping
STAND_TILT = 25.0       # deg: standing up is refused beyond this pelvis tilt
MAX_POLICY_MS = 12.0    # 99th percentile of the policy's time that still allows taking over
DANCE_KEYS = ("X", "Y", "left", "right", "down")
MODES = ("damp", "stand", "walk", "dance")
OWNERS = ("unknown", "unitree", "switching", "ours", "none")
COLUMNS = ["t", "state_age", "calc", "owner", "mode", "step", "dance", "cmd_vx", "cmd_vy", "cmd_wz", "keys", "soc", "head", "stick_ly",
           "stick_lx", "stick_rx"] + \
          [f"{k}/{j}" for k in ("q", "dq", "tau", "q_cmd", "kp", "temp") for j in SHORT] + \
          [f"quat/{i}" for i in "wxyz"] + [f"gyro/{i}" for i in "xyz"]


# what a positive / negative change of the angle looks like (from the model; left and right are the robot's)
MOVES = dict(hip_pitch=("leg backward", "leg forward"), hip_roll=("leg to the left", "leg to the right"),
             hip_yaw=("toes to the left", "toes to the right"), knee=("knee bends", "knee straightens"),
             ankle_pitch=("toes down", "toes up"), ankle_roll=("left edge of the foot up", "right edge of the foot up"),
             waist_roll=("upper body leans right", "upper body leans left"),
             waist_yaw=("upper body turns left", "upper body turns right"),
             shoulder_pitch=("arm backward", "arm forward"), shoulder_roll=("arm to the left", "arm to the right"),
             shoulder_yaw=("forearm to the left", "forearm to the right"), elbow=("forearm down", "forearm up"),
             wrist_roll=("hand rolls clockwise seen from behind", "hand rolls counterclockwise seen from behind"))


# ly, lx, rx beyond half travel, and what they ask for in walk mode
STICKS = (("left stick up: walk forward", "left stick down: walk backward"),
          ("left stick right: step right", "left stick left: step left"),
          ("right stick right: turn right", "right stick left: turn left"))


def dead(x, w=0.08):
    return 0.0 if abs(x) < w else float(np.sign(x) * (abs(x) - w) / (1 - w))


class Log:
    """One directory per run: events.txt, log.json (columns) and log.f32 (rows, written every second)."""

    def __init__(self, root, meta):
        self.dir = Path(root) / time.strftime("r1_%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        (self.dir / "log.json").write_text(json.dumps(dict(meta, columns=COLUMNS, epoch=self.t0, dt=DT), indent=1))
        self.rows, self.text, self.n = open(self.dir / "log.f32", "wb"), open(self.dir / "events.txt", "w"), 0
        self.recent = deque(maxlen=12)  # for status.py

    def say(self, s):
        s = f"{time.time() - self.t0:8.2f}  {s}"
        if "state age" not in s:
            self.recent.append(s)
        for f in (self.text, sys.stdout):
            try:
                print(s, file=f, flush=True)
            except OSError:  # the terminal is gone
                pass

    def row(self, x):
        self.rows.write(np.asarray(x, np.float32).tobytes())
        self.n += 1
        if self.n % 50 == 0:
            self.rows.flush()

    def close(self):
        self.rows.close()


def write_status(path, a, ctl, owner, remote, names, dance, log, **values):
    """Everything status.py shows, replaced in one step."""
    n = len(ctl.perf["feat"]) if ctl.mode == "dance" else 1
    ramp = getattr(ctl, "_ramp", 1)
    x = dict(time_now=time.time(), enable=a.enable, switch=a.switch, min_soc=a.min_soc, dances=names,
             dance_keys=DANCE_KEYS[:len(names)], owner=owner.state, fsm=owner.fsm, mode=ctl.mode, fault=ctl.fault,
             ready=ctl.mode == "stand" and ctl.t >= ramp, progress=min(ctl.t / ramp, 1.0), dance=dance, time=ctl.t * DT,
             length=n * DT, cmd=[round(float(v), 2) for v in getattr(ctl, "cmd", (0, 0, 0))], remote=remote.source,
             keys=sorted(remote.keys, key=list(io.BITS).index), sticks=[round(float(v), 2) for v in remote.sticks],
             estop_seen=remote.estop_seen, joints=SHORT, events=list(log.recent))
    x.update({k: [round(float(y), 2) for y in v] if np.ndim(v) else round(float(v), 4) for k, v in values.items()})
    try:
        with open(f"{path}.new", "w") as f:
            json.dump(x, f)
        os.replace(f"{path}.new", path)
    except OSError:  # the screen shows that its data are old; the control loop goes on
        pass


def policy_ms(ctl, n=200):
    """99th percentile of the policy's time in ms, at the control loop's pace."""
    h, g, t = np.zeros(ctl.pol.hist_dim, np.float32), np.zeros(ctl.pol.goal_dim, np.float32), []
    for _ in range(n):
        a = time.perf_counter()
        ctl.pol.act(h, g)
        t.append(time.perf_counter() - a)
        time.sleep(0.005)
    return 1000 * float(np.percentile(t, 99))


def selftest(policy):
    import platform
    import cyclonedds  # noqa: F401
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    ctl, m = Controller(policy), unitree_hg_msg_dds__LowCmd_()
    assert ctl.joints == JOINTS, "joint order of the policy"
    m.motor_cmd[3].q, m.crc = 0.5, 0
    m.crc = CRC().Crc(m)
    assert m.serialize()[-4:] == int(m.crc).to_bytes(4, "little"), "the checksum is not the last field of LowCmd"
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SDK and checksum library ({platform.machine()}): ok")
    print(f"command process: {io.realtime(30)}")
    ms = policy_ms(ctl)
    print(f"policy: {ms:.1f} ms (99th percentile): {'ok' if ms < MAX_POLICY_MS else 'TOO SLOW'}")


def tilt(quat):
    """(total, forward, left) lean of the pelvis in degrees."""
    z = quat_mat(quat)[2]  # the world's up axis in the pelvis frame
    return tuple(float(np.degrees(x)) for x in (np.arccos(np.clip(z[2], -1, 1)), np.arctan2(-z[0], z[2]),
                                               np.arctan2(-z[1], z[2])))


class Watch:
    """Read-only checks: names the stick pushed, the joint moved by hand with its sign, and the lean of the pelvis."""

    def __init__(self, say):
        self.say, self.q, self.lean, self.sticks = say, None, (0.0, 0.0), (0, 0, 0)

    def step(self, s, sticks):
        now = tuple(int(np.sign(x)) if abs(x) > 0.5 else 0 for x in sticks)
        for x, old, names in zip(now, self.sticks, STICKS):
            if x and x != old:
                self.say(f"stick: {names[int(x < 0)]}")
        self.sticks = now
        if self.q is None:
            self.q = s.q.copy()
        d = s.q - self.q
        i = int(np.abs(d).argmax())
        if abs(d[i]) > 0.15:
            what = next(v for k, v in MOVES.items() if SHORT[i].endswith(k))[int(d[i] < 0)]
            self.say(f"moved: {SHORT[i]} (motor {io.MOTORS[i]}) {d[i]:+.2f} rad: {what}")
            self.q[i] = s.q[i]
        _, f, l = tilt(s.quat)  # noqa: E741
        if max(abs(f - self.lean[0]), abs(l - self.lean[1])) > 8:
            self.lean = (f, l)
            self.say(f"pelvis leans {abs(f):.0f} deg {'forward' if f > 0 else 'backward'}, "
                     f"{abs(l):.0f} deg {'left' if l > 0 else 'right'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--net", help="network interface to the robot (192.168.123.x)")
    ap.add_argument("--dance", nargs="*", default=[])
    ap.add_argument("--enable", action="store_true", help="allow taking the motors over (default: read only)")
    ap.add_argument("--vmax", nargs=3, type=float, default=[0.4, 0.2, 0.6])
    ap.add_argument("--max-temp", type=float, default=75.0, help="motor temperature (deg C) above which no dance starts")
    ap.add_argument("--min-soc", type=float, default=20.0, help="battery charge (%%) below which no dance starts")
    ap.add_argument("--no-restore", action="store_true", help="leave Unitree's controller stopped at the end")
    ap.add_argument("--switch", default="L1+R1", help="the buttons that switch the controller, held for 1 s")
    ap.add_argument("--restore", action="store_true", help="only start Unitree's controller, then end")
    ap.add_argument("--selftest", action="store_true", help="only check this computer; needs no robot")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--status", help="file for status.py, written ten times per second; keep it on a RAM disk")
    ap.add_argument("--domain", type=int, default=0, help="DDS domain (0 on the robot)")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.policy)
    if not a.net:
        ap.error("--net is missing")
    if a.restore:
        raise SystemExit(io.start_unitree(a.net, a.domain))
    a.switch = a.switch.split("+")
    assert len(a.switch) > 1 and set(a.switch) <= set(io.BITS), f"--switch: two or more of {', '.join(io.BITS)}"
    ctl = Controller(a.policy, a.vmax)
    assert ctl.joints == JOINTS, "joint order of the policy"
    assert len(a.dance) <= len(DANCE_KEYS), f"at most {len(DANCE_KEYS)} dances"
    perfs = [{k: v for k, v in np.load(p).items()} for p in a.dance]
    names = [Path(p).stem for p in a.dance]
    log = Log(a.logs, dict(policy=ctl.pol.spec.get("provenance"), dances=names, joints=SHORT, args=vars(a)))
    say, stop = log.say, []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda n, _: stop.append(signal.Signals(n).name))

    say(f"log in {log.dir}; control loop: {io.realtime(20)}")
    box, proc = io.start_command_process(a.net, a.domain)
    owner = None
    try:
        bus, remote = io.Bus(a.net, a.domain, box), io.Remote()
        t0 = time.monotonic()
        while bus.state() is None and not stop:
            if time.monotonic() - t0 > 10:
                raise SystemExit("no rt/lowstate: wrong --net, or the robot is off")
            time.sleep(0.05)
        if stop:
            return
        if bus.msg.mode_machine != MODE_MACHINE:
            raise SystemExit(f"mode_machine {bus.msg.mode_machine} is not the R1's {MODE_MACHINE}: wrong robot or firmware")
        box.mode_machine.value = MODE_MACHINE
        slow = policy_ms(ctl)
        say(f"connected; policy {slow:.1f} ms (99th percentile)")
        owner = io.Owner(bus, box, say)
        say("READ ONLY" if not a.enable else "press L2 + B once (damping check), then hold "
            f"{' + '.join(a.switch)} for 1 s to switch")
        for k, n in zip(DANCE_KEYS, names):
            say(f"  R2 + {k}: {n}")
        loop(a, ctl, perfs, names, log, stop, box, bus, remote, owner, slow)
    finally:
        # still ours after an error: the command process damps by itself as soon as the loop stops feeding it
        if box.active.value:
            time.sleep(3.0)
            box.active.value = 0
        if owner is not None and owner.released and not a.no_restore:
            err = owner._give()
            say(err or "Unitree's controller runs again (zero torque)")
        box.quit.value = 1
        proc.join(3)
        log.close()
        say(f"{log.n} steps logged in {log.dir}")


def loop(a, ctl, perfs, names, log, stop, box, bus, remote, owner, slow):
    say, watch = log.say, Watch(log.say)
    head0, head_t, dance_i = 0.0, 0, -1
    shown, tick, foreign, late, t_damp, end = None, None, deque(maxlen=25), deque(maxlen=50), 0.0, None
    nxt = time.monotonic()
    while True:
        msg = bus.state()
        now = time.monotonic()
        topic = bus.poll()
        new = msg.tick != tick
        tick = msg.tick
        remote.update(msg.wireless_remote if new else None, topic, now)
        st = [msg.motor_state[i] for i in io.MOTORS]
        s = RobotState(np.array([x.q for x in st], float), np.array([x.dq for x in st], float),
                       np.array(msg.imu_state.quaternion, float), np.array(msg.imu_state.gyroscope, float))
        head, temp = float(msg.motor_state[io.HEAD].q), np.array([max(x.temperature) for x in st], float)
        age, ours = now - bus.stamp, owner.state == "ours"

        # ---- the end: damp, wait until the robot is down, leave
        if stop and end is None:
            say(f"{stop[0]}: ending")
            end = now + (3.0 if ours else 0.0)
            ctl.damp("program ends")
        if end is not None and now >= end:
            box.active.value = 0
            return

        # ---- damping: button, lost state, somebody else on the motors
        if ours:
            foreign.append(bus.foreign >= now)  # one sample per step: a slower sender shows up in a share of them
            why = ("remote" if remote.estop else f"no LowState for {1000 * age:.0f} ms" if age > STATE_LOST else
                   "another program is commanding the motors" if sum(foreign) >= 5 else
                   f"the control loop stopped for more than {1000 * io.STALE:.0f} ms" if box.tripped.value else "")
            if why and (ctl.mode != "damp" or ctl._enter):
                ctl.damp(why)

        # ---- requests from the remote
        if end is None and not remote.estop:
            if remote.combo(*a.switch, hold=1.0):
                refuse = ("read only (--enable is missing)" if not a.enable else
                          "press L2 + B once first: the damping button has not been seen yet" if not remote.estop_seen else
                          f"the policy is too slow here ({slow:.0f} ms)" if slow > MAX_POLICY_MS else
                          "put the robot into damping first (L2 + B)" if ours and (ctl.mode != "damp" or now - t_damp < 1)
                          else "")
                if refuse:
                    say(f"SWITCH REFUSED: {refuse}")
                else:
                    owner.request("give" if ours else "take")
                    ours = False
            if ours:
                lean = tilt(s.quat)[0]
                if remote.combo("L2", "up") and ctl.mode == "damp":
                    if lean > STAND_TILT or np.abs(s.dq).max() > 2:
                        say(f"STAND REFUSED: the pelvis leans {lean:.0f} deg or the joints are moving")
                    else:
                        ctl.stand()
                elif remote.combo("R2", "A"):
                    if ctl.mode == "dance":
                        say("dance stopped")
                    if not ctl.walk() and ctl.mode != "walk":
                        say("WALK REFUSED: stand first (L2 + Up) and wait until the ramp has ended")
                for i, k in enumerate(DANCE_KEYS[:len(perfs)]):
                    if remote.combo("R2", k):
                        no = ("not standing in walk mode" if ctl.mode != "walk" else
                              f"motor at {temp.max():.0f} C ({SHORT[int(temp.argmax())]})" if temp.max() > a.max_temp else
                              f"battery at {bus.soc:.0f} %" if bus.soc < a.min_soc else
                              "" if ctl.dance(perfs[i]) else "still walking: centre the sticks")
                        dance_i = dance_i if no else i
                        say(f"DANCE REFUSED: {no}" if no else f"dance {names[i]}")
        if ctl.mode == "walk":
            ly, lx, rx = remote.sticks
            ctl.command(dead(ly) * a.vmax[0], -dead(lx) * a.vmax[1], -dead(rx) * a.vmax[2])
        if ours and end is None and ((remote.idle_frame and not remote.alive) or sum(late) > 25):
            if ctl.mode == "dance":  # nobody can stop it, or the loop cannot keep up: stand still
                say("dance stopped: " + ("the remote is lost" if not remote.alive else "the control loop is too slow"))
                ctl.walk()
            ctl.command(0, 0, 0)

        # ---- one step
        t = time.perf_counter()
        if ours:
            if not box.active.value:
                ctl.damp("just taken over")
            c = ctl.step(s)
            if ctl.mode == "stand" and ctl.t <= 1:
                head0, head_t = head, 0
            head_t += 1
            r = min(head_t * DT / 3.0, 1.0)
            hold = ctl.mode != "damp"
            box.put(np.append(c.q, head0 * (1 - r)), np.append(c.kp, io.HEAD_KP * hold),
                    np.append(c.kd, io.HEAD_KD if hold else io.DAMP_KD))
            if ctl.mode == "damp":
                box.tripped.value = 0
                if shown and shown[1] != "damp":
                    t_damp = now
            box.active.value = 1
        else:
            if not a.enable:
                ctl.pol.act(np.zeros(ctl.pol.hist_dim, np.float32), np.zeros(ctl.pol.goal_dim, np.float32))  # timing
                watch.step(s, remote.sticks)
            c = None
        calc = time.perf_counter() - t

        # ---- log and messages
        qc, kp = (c.q, c.kp) if c is not None else (s.q * 0, s.q * 0)
        keys = sum(1 << io.BITS[k] for k in remote.keys)
        log.row(np.concatenate([[time.time() - log.t0, age, calc, OWNERS.index(owner.state), MODES.index(ctl.mode), ctl.t,
                                 dance_i if ctl.mode == "dance" else -1, *getattr(ctl, "cmd", (0, 0, 0)), keys, bus.soc, head,
                                 *remote.sticks], s.q, s.dq, [x.tau_est for x in st], qc, kp, temp, s.quat, s.gyro]))
        if a.status and log.n % 5 == 0:
            write_status(a.status, a, ctl, owner, remote, names, names[dance_i] if dance_i >= 0 else "", log,
                         soc=bus.soc, lean=tilt(s.quat)[1:], state_age=age, calc=calc, late=sum(late), temp=temp,
                         tau=[x.tau_est for x in st], q=np.degrees(s.q), err=np.degrees((qc - s.q) * (c is not None)))
        if ours and ctl.mode == "stand" and ctl.t == ctl._ramp + 25:  # half a second after the ramp
            e = np.degrees(np.abs(c.q - s.q))
            say("standing pose reached; largest errors: " + ", ".join(f"{SHORT[i]} {e[i]:.0f} deg" for i in np.argsort(-e)[:3]))
        state = (owner.state, ctl.mode if ours else f"FSM {owner.fsm}", ctl.fault if ours else "", remote.source)
        if state != shown:
            shown = state
            who = {"ours": "OURS", "unitree": "UNITREE'S CONTROLLER", "none": "NO CONTROLLER"}.get(state[0], state[0])
            say(f"[{who}] {state[1]}{f' ({state[2]})' if state[2] else ''} | remote: {state[3] or 'nothing received'}")
        if log.n % (50 if not a.enable else 500) == 0:
            say(f"state age {1000 * age:.0f} ms, step {1000 * calc:.1f} ms, late {sum(late)}/50, battery {bus.soc:.0f} %, "
                f"motors up to {temp.max():.0f} C ({SHORT[int(temp.argmax())]}), buttons {sorted(remote.keys) or '-'}")
        nxt += DT
        wait = nxt - time.monotonic()
        late.append(wait < -0.005)
        if wait < -DT:  # after a stall go on at the normal pace instead of catching up
            nxt = time.monotonic()
        time.sleep(max(0.0, wait))


if __name__ == "__main__":
    main()
