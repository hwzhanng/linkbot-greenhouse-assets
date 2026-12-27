#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export OMNI_KIT_ACCEPT_EULA=YES
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
scene=greenhouse
for ((i=1;i<=$#;i++)); do
    case ${!i} in
        --scene) j=$((i+1)); scene=${!j} ;;
        --scene=*) scene=${!i#--scene=} ;;
    esac
done
entry=run.py
case "$scene" in
    greenhouse) entry=canopy_run.py ;;
    greenhouse_hand) entry=check_hand_scene.py ;;
esac
exec .tools/isaac/bin/python "$entry" --headless "$@"
