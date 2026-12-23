"""A log of robot.py against the simulator: the same requests (stand, walk with the logged velocity commands, the same
dances) run in sim2sim's plant, then every joint is compared. Tells which joint of the real robot follows its commands
worse, later or with another torque than the simulated one. Needs mujoco: run it on the workstation.

    python deploy/r1/compare_log.py LOG_DIR POLICY_DIR PERFORMANCE_DIR [--mu 0.8] [--latency 5] [--json out.json]

Per mode and joint (real / sim):
    err     rms of setpoint - measured angle, deg
    lag     how far the measured angle runs behind the setpoint, ms (nan if the joint hardly moves)
    tau     rms torque, Nm
    gain    slope of the reported torque on Kp (setpoint - q) - Kd dq; speed noise pulls it below 1 at small torques, so
            compare it with the simulated one
The remarks at the end of a line are hints where to look, not verdicts.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DT, Controller  # noqa: E402

DAMP, STAND, WALK, DANCE = range(4)
OURS = 3


def read(path):
    meta = json.loads((Path(path) / "log.json").read_text())
    x = np.fromfile(Path(path) / "log.f32", np.float32).reshape(-1, len(meta["columns"])).astype(float)
    x = dict(zip(meta["columns"], x.T))
    n = meta["joints"]
    log = {k: np.stack([x[f"{k}/{j}"] for j in n], 1) for k in ("q", "dq", "tau", "q_cmd", "kp", "temp")}
    log.update({k: x[k] for k in ("t", "state_age", "calc", "owner", "mode", "step", "dance", "soc")})
    log["cmd"] = np.stack([x[f"cmd_{k}"] for k in ("vx", "vy", "wz")], 1)
    return meta, log


def takes(log):
    """[(first, last)] of the stretches from a stand-up to the next damping."""
    on = (log["owner"] == OURS) & (log["mode"] != DAMP)
    e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return [(a, b) for a, b in e.reshape(-1, 2) if b - a > 200 and (log["mode"][a:b] >= WALK).any()]


def simulate(log, a, b, policy, perfs, mu, latency, plant=None):
    """The same requests in simulation: the log rows a ... b with q, dq, tau and q_cmd of the simulated robot."""
    from sim2sim import Plant
    p, c = plant or Plant(mu, latency), Controller(policy, (2, 2, 2))
    out, walked, was = {k: np.full((b - a, c.nu), np.nan) for k in ("q", "dq", "tau", "q_cmd")}, 0, DAMP
    p.share = 1.0
    for i in range(a, b):
        mode = int(log["mode"][i])
        if mode != was:
            if mode == STAND:
                c.stand()
            elif mode == WALK:
                if c.mode == "stand":
                    c.t = c._ramp
                c.walk()
            else:
                c.cmd[:] = 0
                c.dance(perfs[int(log["dance"][i])])
            was = mode
        if mode == WALK:
            c.command(*log["cmd"][i])
        walked += mode >= WALK
        p.share = float(np.clip(1 - walked * DT, 0, 1))  # the rope lets go within the first second of walking
        s = p.state()
        k = c.step(s)
        if c.mode == "damp":
            print(f"the simulated robot goes into damping after {(i - a) * DT:.1f} s ({c.fault}); compared up to there")
            break
        out["q"][i - a], out["dq"][i - a], out["q_cmd"][i - a] = s.q, s.dq, k.q
        out["tau"][i - a] = np.clip(p.d.actuator_force, -p.tau_max, p.tau_max)
        p.run(k)
    return out


def lag_ms(cmd, q):
    """Delay of q behind cmd with the best correlation, to a fraction of a step; nan if there is no clear one."""
    x, y = cmd - cmd.mean(), q - q.mean()
    if min(x.std(), y.std()) < 0.03:
        return np.nan
    r = np.array([np.corrcoef(x[:len(x) - k], y[k:])[0, 1] for k in range(11)])
    k = int(r.argmax())
    if r[k] < 0.8 or k in (0, 10):
        return np.nan
    a, b, c = r[k - 1:k + 2]
    k += 0.5 * (a - c) / (a - 2 * b + c)
    return 1000 * DT * float(k)


def stats(x, rows, kp, kd):
    q, dq, tau, cmd = (x[k][rows] for k in ("q", "dq", "tau", "q_cmd"))
    # the state of a row was measured while the setpoint of the row before was active
    told, got = kp * (cmd[:-1] - q[1:]) - kd * dq[1:], tau[1:]
    return dict(err=np.degrees(np.sqrt(np.mean((cmd - q) ** 2, 0))), tau=np.sqrt(np.mean(tau ** 2, 0)),
                lag=np.array([lag_ms(cmd[:, j], q[:, j]) for j in range(q.shape[1])]),
                gain=(told * got).sum(0) / np.maximum((told ** 2).sum(0), 1e-9))


def flags(r, s):
    f = []
    if r["err"] > 1.5 * s["err"] and r["err"] - s["err"] > 1.5:
        f.append("follows worse")
    if np.isfinite(r["lag"] + s["lag"]) and r["lag"] - s["lag"] > 25:
        f.append("later")
    if r["tau"] > 1.5 * s["tau"] and r["tau"] - s["tau"] > 2:
        f.append("more torque")
    if min(r["tau"], s["tau"]) > 5 and s["gain"] > 0.7 and not 0.85 < r["gain"] / s["gain"] < 1.18:
        f.append("torque not as told")
    return f


def compare(log, sim_rows, a, policy_spec, joints):
    kp, kd = (np.asarray(policy_spec["robot"][k], float) for k in ("kp", "kd"))
    res = {}
    for mode, name in ((WALK, "walk"), (DANCE, "dance")):
        rows = np.flatnonzero((log["mode"][a:a + len(sim_rows["q"])] == mode) & np.isfinite(sim_rows["q"][:, 0]))
        if len(rows) < 150:
            continue
        r, s = stats({k: log[k][a:] for k in ("q", "dq", "tau", "q_cmd")}, rows, kp, kd), stats(sim_rows, rows, kp, kd)
        one = [dict(joint=j, real={k: float(r[k][i]) for k in r}, sim={k: float(s[k][i]) for k in s},
                    temp=float(log["temp"][a:][rows, i].max())) for i, j in enumerate(joints)]
        for x in one:
            x["flags"] = flags(x["real"], x["sim"])
        res[name] = dict(seconds=len(rows) * DT, joints=one)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("policy")
    ap.add_argument("performances")
    ap.add_argument("--mu", type=float, default=0.8)
    ap.add_argument("--latency", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    meta, log = read(a.log)
    spec = json.loads((Path(a.policy) / "policy_spec.json").read_text())
    if meta["policy"] != spec.get("provenance"):
        print("WARNING: the log was made with another policy")
    ours = log["owner"] == OURS
    print(f"{a.log}: {len(ours) * DT:.0f} s, {ours.sum() * DT:.0f} s ours; step time p99 "
          f"{1000 * np.percentile(log['calc'][ours], 99) if ours.any() else 0:.1f} ms, oldest state "
          f"{1000 * log['state_age'][ours].max() if ours.any() else 0:.0f} ms, hottest motor {log['temp'].max():.0f} C")
    perfs = {i: dict(np.load(Path(a.performances) / f"{n}.npz")) for i, n in enumerate(meta["dances"])}
    out = []
    for first, last in takes(log):
        print(f"\ntake at {log['t'][first]:.0f} ... {log['t'][last - 1]:.0f} s")
        res = compare(log, simulate(log, first, last, a.policy, perfs, a.mu, a.latency), first, spec, meta["joints"])
        out.append(res)
        for name, r in res.items():
            print(f"  {name}, {r['seconds']:.0f} s, real/sim{'':8s} err deg       lag ms       tau Nm         gain      C")
            lags = np.array([[x[k]["lag"] for k in ("real", "sim")] for x in r["joints"]])
            both = np.isfinite(lags).all(1)
            if both.sum() > 4:
                print(f"    median difference in lag, all joints: {np.median(lags[both, 0] - lags[both, 1]):+.0f} ms")
            for x in r["joints"]:
                v = "  ".join(f"{x['real'][k]:5.{d}f}/{x['sim'][k]:5.{d}f}" for k, d in (("err", 1), ("lag", 0), ("tau", 1), ("gain", 2)))
                print(f"    {x['joint']:20s} {v}   {x['temp']:4.0f}   {', '.join(x['flags'])}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
