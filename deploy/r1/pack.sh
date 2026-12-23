#!/usr/bin/env bash
# Fills a deployment package: pack.sh PACKAGE_DIR SDK_DIR. PACKAGE_DIR already holds policy/ (nablapo-export-policy) and
# performances/ (make_performance.py); SDK_DIR is a clone of unitree_sdk2_python with its checksum libraries.
set -eu
out=$(readlink -f "$1") sdk=$(readlink -f "$2")
root=$(dirname "$(readlink -f "$0")")/../..
test -f "$out/policy/actor.npz" && ls "$out"/performances/*.npz >/dev/null
test -f "$sdk/unitree_sdk2py/utils/lib/crc_aarch64.so"
mkdir -p "$out/deploy/r1" "$out/src/nablapo/policy" "$out/sdk"
cp "$root"/deploy/r1/{controller,robot,robot_io,status}.py "$out/deploy/r1/"
cp "$root/src/nablapo/__init__.py" "$out/src/nablapo/"
cp "$root"/src/nablapo/policy/*.py "$out/src/nablapo/policy/"
cp "$root"/deploy/r1/{run.sh,README.md} "$out/"
tar -C "$sdk" --exclude __pycache__ -cf - unitree_sdk2py LICENSE | tar -C "$out/sdk" -xf -
cd "$out"
find . -type f ! -path './logs/*' ! -name SHA256SUMS ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
echo "$out: $(wc -l < SHA256SUMS) files, $(du -sh --exclude logs . | cut -f1)"
