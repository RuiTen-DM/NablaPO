#!/bin/bash
# Server: trains the given configs one after another (each: out dir under runs/, log next to it).
#   setsid nohup bash scripts/r1/server_train.sh joint:0 joint_robust:0 > runs/chain.log 2>&1 < /dev/null &
# An existing run directory with a full checkpoint is resumed.
cd "$(dirname "$0")/../.."
[ -f env.sh ] && source ./env.sh   # machine-local: activates the environment, sets the cache directories
unset LD_LIBRARY_PATH   # the system's older cuDNN would shadow the wheel's
mkdir -p runs
for job in "$@"; do
  c=${job%%:*}; s=${job##*:}; out=runs/r1_${c}_s$s
  echo "[$(date '+%F %T')] start $out"
  args=(configs/r1/$c.toml --out "$out" --set run.seed=$s)
  ls "$out"/ckpt/* >/dev/null 2>&1 && args=(--out "$out" --resume latest)
  nablapo-train "${args[@]}" > "$out.log" 2>&1
  echo "[$(date '+%F %T')] $out exit $?"
done
