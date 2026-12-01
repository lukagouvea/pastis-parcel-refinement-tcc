#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pastis_host="${PASTIS_ROOT:-$HOME/pastis}"
pastis_container=/mnt/ssd1tb/pastis
campaign_container="$pastis_container/experiments/parcel_refinement_median_20261031/${here##*/}"
image=pytorch-tensorflow-gpu:latest
mode="${1:-}"
case "$mode" in
  prepare|verify) gpu=() ;;
  run) gpu=(--gpus all) ;;
  *) echo "Uso: bash $0 {prepare|verify|run}" >&2; exit 2 ;;
esac

mkdir -p "$here/logs"
stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec 9>"$here/controller.lock"
flock -n 9
if [[ "$mode" == run ]]; then
  [[ -f "$here/prepared.json" ]]
  maize="$pastis_host/experiments/milho_final_20261124/campaign.lock"
  exec 8<"$maize"
  if ! flock -sn 8; then
    printf 'Aguardando a campanha de milho liberar a GPU.\n'
    flock -s 8
  fi
fi
docker run --rm --pull=never --network none --shm-size=2g "${gpu[@]}" \
  --user "$(id -u):$(id -g)" --env HOME=/tmp --env PYTHONUNBUFFERED=1 \
  --mount "type=bind,src=$pastis_host,dst=$pastis_container,readonly" \
  --mount "type=bind,src=$here,dst=$campaign_container" \
  --mount "type=bind,src=$pastis_host/checkpoints/segrefiner/segrefiner_lr_latest.pth,dst=/workspace/pastis-parcel-refinement/checkpoints/refiners/segrefiner_lr_initial.pth,readonly" \
  --workdir "$campaign_container" --entrypoint /opt/venv/bin/python "$image" \
  -B "$campaign_container/code/scripts/run_segrefiner_cv.py" "$mode" 2>&1 | tee "$here/logs/$mode-$stamp.log"
