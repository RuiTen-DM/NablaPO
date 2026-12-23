#!/usr/bin/env bash
# The R1 controller in a container on the robot's development computer (Jetson). The package folder can be anywhere.
#
#   ./run.sh selftest         needs no robot: files, SDK, checksum library, the policy's time on this computer
#   ./run.sh check            read only: state, remote, joints moved by hand. Sends nothing to the motors
#   ./run.sh start [args]     from now on the remote decides who controls the robot (robot.py --enable [args])
#   ./run.sh status           the live screen again: who controls the robot, what can be pressed; space = emergency stop
#   ./run.sh log              the program's messages instead
#   ./run.sh stop             damping for 3 s, then Unitree's controller again (zero torque: robot on the rope)
#   ./run.sh restore          only start Unitree's controller, e.g. after a crash
#
# The program runs in the background: closing the terminal does not stop it.
# Environment: DANCES="d2s3_calm d2s2_calm" (R2 + X, Y, Left, Right, Down), NET, DOCKER_ARGS, and per robot, best kept in
# a file site.env next to this script: IMAGE (docker image with Python 3.10, NumPy and cyclonedds), OTHERS (containers on
# this computer that can also command the robot; start warns about them)
set -eu
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
[ ! -f site.env ] || . ./site.env
NAME=${NAME:-r1_dance} NET=${NET:-enP8p1s0} IMAGE=${IMAGE:-} OTHERS=${OTHERS:-} DANCES=${DANCES:-d2s3_calm d2s2_calm}

if [ "${1:-}" = _inside ]; then  # process 1 of the container: outlives robot.py, so that its command process can damp
    shift
    python3 deploy/r1/robot.py "$@" &
    pid=$! code=0
    trap 'kill -TERM $pid 2>/dev/null' TERM INT HUP
    while kill -0 $pid 2>/dev/null; do code=0; wait $pid || code=$?; done
    [ $code = 0 ] || { echo "robot.py ended with code $code"; sleep 6; }
    [ ! -d logs ] || chown -R "$(stat -c %u:%g .)" logs
    exit $code
fi

opts=(--network host --cap-add SYS_NICE --ulimit rtprio=99 -e CYCLONEDDS_URI= -e PYTHONPATH=/r1/sdk -e PYTHONUNBUFFERED=1
      -e PYTHONDONTWRITEBYTECODE=1 -v /etc/localtime:/etc/localtime:ro -v "$PWD:/r1" -w /r1 ${DOCKER_ARGS:-})
running() { [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = true ]; }
SHM=/dev/shm/$NAME  # the status file, in memory
follow() {
    trap 'echo; echo "the program is still running; ./run.sh stop ends it"; exit 0' INT
    docker logs -f $NAME
}
status() { if [ -t 0 ] && [ -t 1 ]; then python3 deploy/r1/status.py $SHM/status.json $NAME; else follow; fi; }
launch() {
    if running; then echo "already running: ./run.sh log, or ./run.sh stop first"; exit 1; fi
    docker rm $NAME >/dev/null 2>&1 || true
    dances=()
    for d in $DANCES; do dances+=("performances/$d.npz"); done
    ls "${dances[@]}" >/dev/null
    echo "load of this computer: $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc) cores"
    others=
    for o in $OTHERS; do if docker ps --format '{{.Names}}' | grep -qxF "$o"; then others+="$o "; fi; done
    [ -z "$others" ] || echo "these containers can also send commands to the robot: $others"
    mkdir -p $SHM && rm -f $SHM/status.json
    docker run -d --name $NAME --stop-timeout 60 "${opts[@]}" -v $SHM:/status --entrypoint bash "$IMAGE" run.sh _inside \
        policy --net "$NET" --logs logs --status /status/status.json --dance "${dances[@]}" "$@" >/dev/null
    status
}

case "${1:-}" in selftest | check | start | restore) : "${IMAGE:?set it in site.env, see the top of run.sh}" ;; esac
case "${1:-}" in
    selftest) sha256sum --quiet -c SHA256SUMS && echo "files: ok"
              docker run --rm "${opts[@]}" --entrypoint python3 "$IMAGE" deploy/r1/robot.py policy --selftest ;;
    check) shift; launch "$@" ;;
    start) shift; launch --enable "$@" ;;
    status) running || { echo "not running"; exit 0; }; status ;;
    log) follow ;;
    stop) running || { echo "not running"; exit 0; }
          docker stop -t 60 $NAME >/dev/null; docker logs --tail 5 $NAME ;;
    restore) if running; then echo "./run.sh stop first"; exit 1; fi
             docker run --rm "${opts[@]}" --entrypoint python3 "$IMAGE" deploy/r1/robot.py policy --net "$NET" --restore ;;
    *) sed -n '2,/^set/{/^set/d;s/^# \{0,1\}//p}' run.sh ;;
esac
