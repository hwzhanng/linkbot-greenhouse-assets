#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
crop=${LINKBOT_CROP:-/home/descfly/linkagent/physics}
if [[ -z ${LINKBOT_CROP:-} && -f ../../physics/scenes/greenhouse_hand.usda ]]; then crop=$(realpath ../../physics); fi
trials=${1:-results/finite}
dest=${2:-results/finite/greenhouse_robot.mp4}
mkdir -p "$(dirname -- "$dest")"
tmp="${dest%.mp4}.partial.mp4"
inputs=(-i "$crop/results/greenhouse_isaac_sim_tour.mp4")
labels=("")
if [[ -n ${3:-} ]]; then
    inputs+=(-i "$3")
    labels+=("Tactile tracking - detachment and drop")
fi
inputs+=(-i "$trials/crop480_rtx.mp4" -i "$trials/crop960_rtx.mp4")
labels+=("Two-finger approach - 480 Hz" "Two-finger approach - 960 Hz")
filters=()
refs=""
for i in "${!labels[@]}"; do
    edit="[${i}:v]scale=1280:720,setsar=1,setpts=PTS-STARTPTS"
    if [[ -n ${labels[i]} ]]; then
        edit+=",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='${labels[i]}':x=w-tw-16:y=16:fontcolor=white:fontsize=19:box=1:boxcolor=black@0.55"
    fi
    filters+=("$edit[v$i]")
    refs+="[v$i]"
done
filters+=("${refs}concat=n=${#labels[@]}:v=1:a=0[v]")
graph=$(IFS=';'; echo "${filters[*]}")
ffmpeg -nostdin -hide_banner -loglevel error -y "${inputs[@]}" -filter_complex_threads 2 -filter_complex "$graph" \
   -map '[v]' -map_chapters -1 -an -c:v libx264 -threads 5 -preset fast -crf 20 -pix_fmt yuv420p -movflags +faststart "$tmp"
mv -- "$tmp" "$dest"
