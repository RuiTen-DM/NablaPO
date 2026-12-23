#!/bin/bash
# The sim2sim gate of one exported policy, on the workstation (about 3 min; the training server's container has only 24
# CPUs, which the training needs): gate.sh EXPORT_DIR PERFORMANCE_DIR [SEEDS]   -> EXPORT_DIR/gate_*.{txt,json}
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=$1; O=$2; S=${3:-1}; G="--mu 0.3 0.6 1.0 --latency 0 10 20 --kp 0.8 1.0 1.2 --workers 12 --seeds $S"
.venv/bin/python deploy/r1/sim2sim.py $P --dance $O/*.npz $G --json $P/gate_dance.json > $P/gate_dance.txt 2>&1
.venv/bin/python deploy/r1/sim2sim.py $P --walk $G --json $P/gate_walk.json > $P/gate_walk.txt 2>&1
.venv/bin/python - $P <<'P'
import json,sys,collections
p=sys.argv[1]; D=json.load(open(p+"/gate_dance.json")); W=json.load(open(p+"/gate_walk.json"))
def rate(R,f): x=[r["ok"] for r in R if f(r)]; return f"{sum(x)}/{len(x)}"
for n in sorted({r["perf"] for r in D}):
    R=[r for r in D if r["perf"]==n]
    print(f"{n:12s} all {rate(R,lambda r:1)}", *(f"| {k} "+" ".join(f"{v}:{rate(R,lambda r:r[k]==v)}" for v in sorted({r[k] for r in R})) for k in("mu","lat","kp")),
          f"| at limit max {max([r['sat'] for r in R if r['ok']] or [0]):.1%}")
lim=[r for r in W if abs(r["cmd"][0])<=0.61]
print("walk (|vx| <= 0.6) no fall",rate(lim,lambda r:1),"lin err mean %.3f max %.3f, yaw err mean %.3f max %.3f"%(lambda o:(sum(r["lin"] for r in o)/len(o),max(r["lin"] for r in o),sum(r["yaw"] for r in o)/len(o),max(r["yaw"] for r in o)))([r for r in lim if r["ok"]]))
for k in("mu","lat","kp"): print("  by",k,{v:round(max(r["lin"] for r in lim if r["ok"] and r[k]==v),3) for v in sorted({r[k] for r in lim})})
P
