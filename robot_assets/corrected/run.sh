#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
mode=${1:-crop}
if (( $# )); then shift; fi
export LINKBOT_CROP="$PWD/physics"
export LINKBOT_RESULTS="${LINKBOT_RESULTS:-$PWD/runs/$mode}"
mkdir -p -- "$LINKBOT_RESULTS"
export LINKBOT_ASSET="${LINKBOT_ASSET:-$PWD/robot/LinkBot_Tomato.usdc}"
export LINKBOT_APPROACH="${LINKBOT_APPROACH:-cradle}" LINKBOT_TACTILE_CENTER="${LINKBOT_TACTILE_CENTER:-1}"
export OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/physics:$PWD/robot${PYTHONPATH:+:$PYTHONPATH}"
interpreter="${LINKBOT_ISAAC_PYTHON:-}"
if [[ -z "$interpreter" ]]; then
    if [[ -x "$PWD/.venv/bin/python" ]]; then
        interpreter="$PWD/.venv/bin/python"
    elif [[ -x /home/descfly/linkagent/physics/.tools/isaac/bin/python ]]; then
        interpreter=/home/descfly/linkagent/physics/.tools/isaac/bin/python
    else
        interpreter=python3
    fi
fi
case "$mode" in
    check) exec "$interpreter" verify_results.py "$@" ;;
    plates) exec "$interpreter" physics/check_hand_contact.py --headless "$@" ;;
    stem|ground) exec "$interpreter" "physics/check_$mode.py" --headless "$@" ;;
    regression|stop_load|whole_reset|recontact|drop_fruit|mast|stem_direction|control_rate|spin|sliding|tissue|support|backdrive)
        exec "$interpreter" "test_$mode.py" "$@" ;;
    bench) export LINKBOT_FREE_FIXTURE="${LINKBOT_FREE_FIXTURE:-1}" ;;
esac
exec "$interpreter" robot/verify.py --headless --mode "$mode" "$@"
