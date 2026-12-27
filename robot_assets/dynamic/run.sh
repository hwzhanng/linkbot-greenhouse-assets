#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
crop=${LINKBOT_CROP:-/home/descfly/linkagent/physics}
if [[ -z ${LINKBOT_CROP:-} && -f ../../physics/scenes/greenhouse_hand.usda ]]; then
    crop=$(realpath ../../physics)
fi
export LINKBOT_CROP="$crop" OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
isaac_python=${LINKBOT_ISAAC_PYTHON:-"$crop/.tools/isaac/bin/python"}
usd_python=${LINKBOT_USD_PYTHON:-"$crop/.tools/usd/bin/python"}
export PYTHONPATH="$crop${PYTHONPATH:+:$PYTHONPATH}"
mode=${1:-bench}
if (( $# )); then shift; fi
case "$mode" in
 build) exec "$usd_python" build.py "$@" ;;
 fruit)
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    cp "$crop/check_hand_contact.py" "$tmp/"
    ln -s "$crop/scenes" "$crop/build" "$tmp/"
    mkdir "$tmp/results"
    out=$(realpath -m -- "${LINKBOT_RESULTS:-$PWD/results}")
    mkdir -p -- "$out"
    ln -s "$out" "$tmp/results/hand_contact"
    "$isaac_python" "$tmp/check_hand_contact.py" --headless "$@" ;;
 *) exec "$isaac_python" verify.py --headless --mode "$mode" "$@" ;;
esac
